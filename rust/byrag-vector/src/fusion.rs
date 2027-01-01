//! Reciprocal-rank fusion of vector and lexical recall.

use std::collections::HashMap;

use crate::types::{FusedHit, LexicalHit, VectorHit};

/// Default rank constant of the reciprocal-rank fusion formula.
pub const RRF_DEFAULT_K: f64 = 60.0;

const VECTOR_SOURCE: &str = "vector";
const LEXICAL_SOURCE: &str = "lexical";

/// Copy the first non-empty value of each field from `$incoming` into `$merged`.
macro_rules! fill_text_fields {
    ($merged:ident, $incoming:ident, $($field:ident),+ $(,)?) => {
        $(
            if $merged.$field.is_empty() && !$incoming.$field.is_empty() {
                $merged.$field = $incoming.$field.clone();
            }
        )+
    };
}

/// Merge vector and lexical hits with reciprocal-rank fusion.
///
/// Each source contributes `1 / (k + rank)` to an entry's score, where `rank`
/// is the 1-based position in that source's list; the upstream scores
/// themselves are not used. An entry listed twice by one source keeps its best
/// rank and is counted once. Hits are merged by `entry_id`. A hit without an entry id falls
/// back to its `path` + `line`: it merges into the entry already known at that
/// location, and an entry id arriving later for such an entry is filled in.
/// Two entries that carry different entry ids stay separate even at the same
/// location. The result is sorted by descending score, with ties in first-seen
/// order.
///
/// Non-finite or negative `k` values fall back to [`RRF_DEFAULT_K`].
pub fn rrf_fuse(
    vector_hits: Vec<VectorHit>,
    lexical_hits: Vec<LexicalHit>,
    k: f64,
) -> Vec<FusedHit> {
    let k = if k.is_finite() && k >= 0.0 {
        k
    } else {
        RRF_DEFAULT_K
    };
    let mut fusion = Fusion::default();
    for (rank, hit) in vector_hits.into_iter().enumerate() {
        fusion.add(VECTOR_SOURCE, rank + 1, k, hit.into());
    }
    for (rank, hit) in lexical_hits.into_iter().enumerate() {
        fusion.add(LEXICAL_SOURCE, rank + 1, k, hit.into());
    }
    let mut hits = fusion.hits;
    hits.sort_by(|a, b| b.score.total_cmp(&a.score));
    hits
}

/// [`rrf_fuse`] with [`RRF_DEFAULT_K`].
pub fn rrf_fuse_default(
    vector_hits: Vec<VectorHit>,
    lexical_hits: Vec<LexicalHit>,
) -> Vec<FusedHit> {
    rrf_fuse(vector_hits, lexical_hits, RRF_DEFAULT_K)
}

impl From<VectorHit> for FusedHit {
    fn from(hit: VectorHit) -> Self {
        Self {
            entry_id: hit.entry_id,
            path: hit.path,
            line: hit.line,
            score: 0.0,
            tier: hit.tier,
            scope: hit.scope,
            memory_kind: hit.memory_kind,
            owner_user_id: hit.owner_user_id,
            created_at: hit.created_at,
            text: hit.text,
            content_hash: hit.content_hash,
            sources: Vec::new(),
        }
    }
}

impl From<LexicalHit> for FusedHit {
    fn from(hit: LexicalHit) -> Self {
        Self {
            entry_id: hit.entry_id,
            path: hit.path,
            line: hit.line,
            score: 0.0,
            tier: hit.tier,
            scope: hit.scope,
            memory_kind: hit.memory_kind,
            owner_user_id: hit.owner_user_id,
            created_at: hit.created_at,
            text: hit.text,
            content_hash: hit.content_hash,
            sources: Vec::new(),
        }
    }
}

/// How a hit identifies the entry it belongs to.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Identity {
    Entry(String),
    Location(String, i64),
}

/// Accumulator of per-entry scores and payload fields.
#[derive(Default)]
struct Fusion {
    hits: Vec<FusedHit>,
    positions: HashMap<Identity, usize>,
}

impl Fusion {
    fn add(&mut self, source: &'static str, rank: usize, k: f64, incoming: FusedHit) {
        let position = match self.resolve(&incoming) {
            Some(position) => position,
            None => {
                let mut hit = incoming;
                hit.score = 1.0 / (k + rank as f64);
                hit.sources = vec![source];
                self.hits.push(hit);
                self.register(self.hits.len() - 1);
                return;
            }
        };
        let merged = &mut self.hits[position];
        // A source may list the same entry twice; count its best rank only.
        if merged.sources.contains(&source) {
            return;
        }
        merged.score += 1.0 / (k + rank as f64);
        fill_text_fields!(
            merged,
            incoming,
            entry_id,
            path,
            tier,
            scope,
            memory_kind,
            owner_user_id,
            created_at,
            text,
            content_hash
        );
        merged.sources.push(source);
        // The merge may have supplied the entry id or the location the entry
        // was first seen without; index them so later hits find this entry.
        self.register(position);
    }

    /// Position of the entry `incoming` belongs to, if it is already known.
    fn resolve(&self, incoming: &FusedHit) -> Option<usize> {
        if incoming.entry_id.is_empty() {
            return self.location(&incoming.path, incoming.line);
        }
        let by_id = self
            .positions
            .get(&Identity::Entry(incoming.entry_id.clone()))
            .copied();
        by_id.or_else(|| {
            self.location(&incoming.path, incoming.line)
                .filter(|position| self.hits[*position].entry_id.is_empty())
        })
    }

    fn location(&self, path: &str, line: i64) -> Option<usize> {
        if path.is_empty() && line == 0 {
            return None;
        }
        self.positions
            .get(&Identity::Location(path.to_string(), line))
            .copied()
    }

    /// Make `position` findable by its entry id and by its location.
    ///
    /// The first entry to claim an id or a location keeps it, so two entries
    /// with different ids at one location stay separate.
    fn register(&mut self, position: usize) {
        let hit = &self.hits[position];
        if !hit.entry_id.is_empty() {
            self.positions
                .entry(Identity::Entry(hit.entry_id.clone()))
                .or_insert(position);
        }
        if !hit.path.is_empty() || hit.line != 0 {
            self.positions
                .entry(Identity::Location(hit.path.clone(), hit.line))
                .or_insert(position);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vector(id: &str, path: &str, line: i64) -> VectorHit {
        VectorHit {
            entry_id: id.to_string(),
            path: path.to_string(),
            line,
            ..VectorHit::default()
        }
    }

    fn lexical(id: &str, path: &str, line: i64) -> LexicalHit {
        LexicalHit {
            entry_id: id.to_string(),
            path: path.to_string(),
            line,
            ..LexicalHit::default()
        }
    }

    fn ids(hits: &[FusedHit]) -> Vec<&str> {
        hits.iter().map(|hit| hit.entry_id.as_str()).collect()
    }

    fn sources(hits: &[FusedHit]) -> Vec<Vec<&'static str>> {
        hits.iter().map(|hit| hit.sources.clone()).collect()
    }

    #[test]
    fn both_sources_are_merged_by_entry_id_and_ranked() {
        let fused = rrf_fuse(
            vec![vector("a", "p", 1), vector("b", "p", 2)],
            vec![lexical("b", "p", 2), lexical("c", "p", 3)],
            RRF_DEFAULT_K,
        );
        // b: 1/62 + 1/61, a: 1/61, c: 1/62
        assert_eq!(ids(&fused), vec!["b", "a", "c"]);
        assert_eq!(
            sources(&fused),
            vec![vec!["vector", "lexical"], vec!["vector"], vec!["lexical"]]
        );
        let expected = 1.0 / 62.0 + 1.0 / 61.0;
        assert!((fused[0].score - expected).abs() < 1e-12);
        assert!((fused[1].score - 1.0 / 61.0).abs() < 1e-12);
        assert!((fused[2].score - 1.0 / 62.0).abs() < 1e-12);
    }

    #[test]
    fn ordering_follows_rank_in_both_sources() {
        let fused = rrf_fuse(
            vec![
                vector("a", "p", 1),
                vector("b", "p", 2),
                vector("c", "p", 3),
            ],
            vec![
                lexical("d", "p", 4),
                lexical("c", "p", 3),
                lexical("a", "p", 1),
            ],
            RRF_DEFAULT_K,
        );
        // a: 1/61 + 1/63, c: 1/63 + 1/62, d: 1/61, b: 1/62
        assert_eq!(ids(&fused), vec!["a", "c", "d", "b"]);
        let expected = [
            1.0 / 61.0 + 1.0 / 63.0,
            1.0 / 63.0 + 1.0 / 62.0,
            1.0 / 61.0,
            1.0 / 62.0,
        ];
        for (hit, expected) in fused.iter().zip(expected) {
            assert!(
                (hit.score - expected).abs() < 1e-12,
                "{} != {expected}",
                hit.score
            );
        }
    }

    #[test]
    fn hits_without_entry_id_merge_by_path_and_line() {
        let fused = rrf_fuse(
            vec![vector("a", "memory/x.md", 7)],
            vec![lexical("", "memory/x.md", 7), lexical("", "memory/y.md", 1)],
            RRF_DEFAULT_K,
        );
        assert_eq!(fused.len(), 2);
        assert_eq!(ids(&fused), vec!["a", ""]);
        assert_eq!(fused[0].sources, vec!["vector", "lexical"]);
        assert_eq!(fused[0].path, "memory/x.md");
        assert_eq!(fused[0].line, 7);
        assert_eq!(fused[1].sources, vec!["lexical"]);
        assert_eq!(fused[1].path, "memory/y.md");
    }

    #[test]
    fn distinct_entries_at_one_location_stay_separate() {
        let fused = rrf_fuse(
            vec![vector("a", "p", 1), vector("b", "p", 1)],
            vec![lexical("b", "p", 1)],
            RRF_DEFAULT_K,
        );
        assert_eq!(ids(&fused), vec!["b", "a"]);
        assert_eq!(
            sources(&fused),
            vec![vec!["vector", "lexical"], vec!["vector"]]
        );
    }

    #[test]
    fn duplicates_within_a_source_count_once() {
        let fused = rrf_fuse(
            vec![
                vector("a", "p", 1),
                vector("a", "p", 1),
                vector("b", "p", 2),
            ],
            vec![],
            RRF_DEFAULT_K,
        );
        assert_eq!(ids(&fused), vec!["a", "b"]);
        assert_eq!(fused[0].sources, vec!["vector"]);
        // Ranks are positions in the source list, so `b` keeps rank 3.
        assert!((fused[0].score - 1.0 / 61.0).abs() < 1e-12);
        assert!((fused[1].score - 1.0 / 63.0).abs() < 1e-12);
    }

    #[test]
    fn payload_fields_keep_the_first_non_empty_value() {
        let mut v = vector("", "p", 3);
        v.text = "vector text".into();
        v.content_hash = "hash".into();
        v.tier = "semantic".into();
        let mut l = lexical("e1", "p", 3);
        l.text = "lexical text".into();
        l.scope = "workspace".into();
        l.memory_kind = "note".into();
        l.owner_user_id = "u1".into();
        l.created_at = "2026".into();

        let fused = rrf_fuse(vec![v], vec![l], RRF_DEFAULT_K);
        assert_eq!(fused.len(), 1);
        let hit = &fused[0];
        assert_eq!(hit.entry_id, "e1");
        assert_eq!(hit.path, "p");
        assert_eq!(hit.line, 3);
        assert_eq!(hit.text, "vector text");
        assert_eq!(hit.content_hash, "hash");
        assert_eq!(hit.tier, "semantic");
        assert_eq!(hit.scope, "workspace");
        assert_eq!(hit.memory_kind, "note");
        assert_eq!(hit.owner_user_id, "u1");
        assert_eq!(hit.created_at, "2026");
    }

    #[test]
    fn an_entry_id_arriving_later_is_filled_in() {
        let mut l = lexical("", "memory/x.md", 7);
        l.text = "lexical text".into();
        let fused = rrf_fuse(vec![vector("a", "memory/x.md", 7)], vec![l], RRF_DEFAULT_K);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].entry_id, "a");
        assert_eq!(fused[0].text, "lexical text");
        assert_eq!(fused[0].sources, vec!["vector", "lexical"]);

        let reversed = rrf_fuse(
            vec![VectorHit {
                text: "vector text".into(),
                ..vector("a", "memory/x.md", 7)
            }],
            vec![lexical("", "memory/x.md", 7)],
            RRF_DEFAULT_K,
        );
        assert_eq!(reversed.len(), 1);
        assert_eq!(reversed[0].entry_id, "a");
        assert_eq!(reversed[0].text, "vector text");
    }

    #[test]
    fn an_entry_id_filled_in_later_is_findable_by_that_id() {
        let fused = rrf_fuse(
            vec![vector("", "memory/x.md", 7)],
            vec![
                lexical("a", "memory/x.md", 7),
                // Same entry, reported at another location by the same source.
                lexical("a", "memory/other.md", 9),
            ],
            RRF_DEFAULT_K,
        );
        assert_eq!(ids(&fused), vec!["a"], "one entry, not two");
        assert_eq!(fused[0].sources, vec!["vector", "lexical"]);
        assert_eq!(fused[0].path, "memory/x.md");
    }

    #[test]
    fn upstream_scores_do_not_affect_fusion() {
        let mut v = vector("a", "p", 1);
        v.score = 0.01;
        let mut l = lexical("b", "p", 2);
        l.score = 99.0;
        let fused = rrf_fuse(vec![v], vec![l], RRF_DEFAULT_K);
        assert_eq!(fused[0].score, fused[1].score);
    }

    #[test]
    fn ties_keep_first_seen_order() {
        let fused = rrf_fuse(
            vec![vector("a", "p", 1)],
            vec![lexical("b", "p", 2)],
            RRF_DEFAULT_K,
        );
        assert_eq!(ids(&fused), vec!["a", "b"]);
        assert_eq!(fused[0].score, fused[1].score);
    }

    #[test]
    fn empty_inputs_and_invalid_k() {
        assert!(rrf_fuse(Vec::new(), Vec::new(), RRF_DEFAULT_K).is_empty());
        let fused = rrf_fuse(vec![vector("a", "p", 1)], vec![], 0.0);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].score, 1.0);
        let fused = rrf_fuse(vec![vector("a", "p", 1)], vec![], f64::NAN);
        assert!((fused[0].score - 1.0 / 61.0).abs() < 1e-12);
        let fused = rrf_fuse_default(vec![vector("a", "p", 1)], vec![]);
        assert!((fused[0].score - 1.0 / 61.0).abs() < 1e-12);
    }
}
