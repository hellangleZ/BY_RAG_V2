//! Cross-request query-embedding coalescer.
//!
//! The upstream Jina service serializes embedding calls behind one lock and runs
//! GPU batches over `input` arrays in chunks of 16. Sending N concurrent
//! single-text HTTP requests queues N times behind that lock (~8 x 200ms), whereas
//! merging concurrent misses into ONE batched request computes all N texts in a
//! single lock acquisition and GPU batch (~300ms for 8 texts).
//!
//! Design:
//! * Construction is runtime-free (safe from synchronous code / unit tests). The
//!   background worker task is spawned lazily on the first query via `OnceCell`.
//! * One job = one query text + one `oneshot` reply channel. Identical texts from
//!   concurrent callers are already deduplicated upstream by `QueryVectorCache`
//!   single-flight.
//! * The worker gathers up to `coalesce_max_batch` texts within `coalesce_window`
//!   (default 8 ms, `EMBEDDING_COALESCE_WINDOW_MS`; `0` disables batching).
//! * Batch and fallback single-text calls acquire permits from the shared
//!   `Semaphore` (`max_concurrency` permits, default 4, `EMBEDDING_MAX_WORKERS` /
//!   `EMBEDDING_MAX_CONCURRENCY`) shared with bulk write embeddings.
//! * If a batched call fails or returns an unexpected vector count, the worker
//!   retries each text individually so one invalid text cannot fail the batch.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{mpsc, oneshot, Semaphore};

use crate::error::VectorError;

type Reply = oneshot::Sender<Result<Vec<f32>, VectorError>>;
type Job = (String, Reply);
pub(crate) type BatchFn = Arc<
    dyn Fn(Vec<String>) -> Pin<Box<dyn Future<Output = Result<Vec<Vec<f32>>, VectorError>> + Send>>
        + Send
        + Sync,
>;

struct Params {
    window: Duration,
    max_batch: usize,
    semaphore: Arc<Semaphore>,
    embed: BatchFn,
}

pub(crate) struct QueryBatcher {
    params: Params,
    tx: tokio::sync::OnceCell<mpsc::UnboundedSender<Job>>,
}

impl std::fmt::Debug for QueryBatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryBatcher").finish_non_exhaustive()
    }
}

impl QueryBatcher {
    pub(crate) fn new(
        window: Duration,
        max_batch: usize,
        semaphore: Arc<Semaphore>,
        embed: BatchFn,
    ) -> Arc<Self> {
        Arc::new(Self {
            params: Params {
                window,
                max_batch: max_batch.max(1),
                semaphore,
                embed,
            },
            tx: tokio::sync::OnceCell::new(),
        })
    }

    pub(crate) async fn embed_one(&self, text: String) -> Result<Vec<f32>, VectorError> {
        let tx = self
            .tx
            .get_or_init(|| {
                let (tx, rx) = mpsc::unbounded_channel::<Job>();
                let Params {
                    window,
                    max_batch,
                    semaphore,
                    embed,
                } = self.params.clone_parts();
                if window.is_zero() {
                    tokio::spawn(run_unbatched(rx, semaphore, embed));
                } else {
                    tokio::spawn(run_batched(rx, window, max_batch, semaphore, embed));
                }
                async move { tx }
            })
            .await;

        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send((text, reply_tx))
            .map_err(|_| VectorError::Response {
                service: "embedding",
                reason: "query batcher worker is not running".into(),
            })?;
        reply_rx.await.unwrap_or_else(|_| {
            Err(VectorError::Response {
                service: "embedding",
                reason: "query batcher dropped response".into(),
            })
        })
    }
}

impl Params {
    fn clone_parts(&self) -> Self {
        Self {
            window: self.window,
            max_batch: self.max_batch,
            semaphore: Arc::clone(&self.semaphore),
            embed: Arc::clone(&self.embed),
        }
    }
}

async fn embed_single(
    embed: &BatchFn,
    sem: &Arc<Semaphore>,
    text: String,
) -> Result<Vec<f32>, VectorError> {
    let _permit = sem
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| VectorError::Response {
            service: "embedding",
            reason: "embedding concurrency semaphore closed".into(),
        })?;
    embed(vec![text]).await.and_then(|mut v| {
        v.pop().ok_or_else(|| VectorError::Response {
            service: "embedding",
            reason: "no vector returned".into(),
        })
    })
}

async fn run_unbatched(mut rx: mpsc::UnboundedReceiver<Job>, sem: Arc<Semaphore>, embed: BatchFn) {
    while let Some((text, reply)) = rx.recv().await {
        let res = embed_single(&embed, &sem, text).await;
        let _ = reply.send(res);
    }
}

async fn run_batched(
    mut rx: mpsc::UnboundedReceiver<Job>,
    window: Duration,
    max_batch: usize,
    sem: Arc<Semaphore>,
    embed: BatchFn,
) {
    while let Some((first_text, first_reply)) = rx.recv().await {
        let mut texts = vec![first_text];
        let mut replies = vec![first_reply];
        let deadline = tokio::time::Instant::now() + window;

        while texts.len() < max_batch {
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                break;
            }
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Some((t, r))) => {
                    texts.push(t);
                    replies.push(r);
                }
                Ok(None) | Err(_) => break,
            }
        }

        if texts.len() == 1 {
            let reply = replies.pop().unwrap();
            let res = embed_single(&embed, &sem, texts.pop().unwrap()).await;
            let _ = reply.send(res);
            continue;
        }

        // One permit for the whole batch, one HTTP request for N texts.
        let batch_res = {
            let _permit = sem.clone().acquire_owned().await.ok();
            embed(texts.clone()).await
        };
        match batch_res {
            Ok(vectors) if vectors.len() == texts.len() => {
                for (reply, vec) in replies.into_iter().zip(vectors) {
                    let _ = reply.send(Ok(vec));
                }
            }
            Ok(_) | Err(_) => {
                for (t, reply) in texts.into_iter().zip(replies) {
                    let res = embed_single(&embed, &sem, t).await;
                    let _ = reply.send(res);
                }
            }
        }
    }
}
