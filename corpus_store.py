"""Published corpus metadata on the shared tenant volume.

Only Qdrant holds vectors. A signed, atomically replaced snapshot names the
visible Qdrant batches and carries the local BM25 index and source metadata.
The writer lock uses Linux flock on the same volume as the snapshot.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import shutil
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path

from runtime_cache import runtime_cache
from secure_pickle import secure_pickle_dump, secure_pickle_load
from vector_store import LEGACY_BATCH, get_qdrant_store

logger = logging.getLogger(__name__)

_LEGACY_FILES = ("questions.pkl", "documents.pkl", "question_to_doc_mapping.pkl",
                 "previous_questions.pkl", "bm25_model.pkl")
RESERVED_FILES = {"processed_files.txt", "processed_hashes.txt"}
_cache = OrderedDict()
_cache_lock = threading.Lock()


class CorpusError(ValueError):
    """A recoverable, user-facing corpus configuration or consistency error."""


class CorpusCancelled(Exception):
    """The user cleared the corpus after this upload was submitted."""


class TenantPaths:
    def __init__(self, tenant_id, root):
        self.tenant_id = tenant_id
        self.tenant_dir = os.path.join(root, tenant_id)
        self.documents_dir = os.path.join(self.tenant_dir, "documents")
        self.snapshot = Path(self.tenant_dir, "corpus.pkl")
        self.segments = Path(self.tenant_dir, ".corpus-segments")
        self.retirement = Path(self.tenant_dir, ".corpus-retired.pkl")

    def segment(self, part_id):
        if not re.fullmatch("[a-f0-9]{32}", part_id):
            raise CorpusError("Invalid corpus segment ID.")
        return self.segments / (part_id + ".pkl")

    @contextmanager
    def writer(self):
        # An API process, a local job and a remote worker must serialize writes.
        import fcntl

        os.makedirs(self.tenant_dir, exist_ok=True)
        with open(os.path.join(self.tenant_dir, ".corpus.lock"), "a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def epoch(self):
        try:
            return Path(self.tenant_dir, ".corpus.epoch").read_text(encoding="ascii")
        except FileNotFoundError:
            return "initial"

    def advance_epoch(self):
        temp = Path(self.tenant_dir, ".epoch-" + uuid.uuid4().hex)
        temp.write_text(uuid.uuid4().hex, encoding="ascii")
        os.replace(temp, Path(self.tenant_dir, ".corpus.epoch"))

    def source_names(self):
        folder = Path(self.documents_dir)
        return sorted(p.name for p in folder.iterdir() if p.is_file() and p.name not in RESERVED_FILES
                      and not p.is_symlink()) if folder.is_dir() else []

    def signature(self):
        def sig(path):
            try:
                st = path.stat()
                return (st.st_ino, st.st_mtime_ns, st.st_size)
            except FileNotFoundError:
                return None

        active = sig(self.snapshot)
        if active:
            return ("snapshot", active)
        legacy = tuple(sig(Path(self.tenant_dir, name)) for name in _LEGACY_FILES)
        return ("legacy", legacy) if any(legacy) else None


def embedding_id(params):
    """Identify the embedding space, not the credentials used to reach it."""
    tag = [params.get(k) or "" for k in ("model_type", "embedding_model", "model_name", "api_base")]
    tag += [params.get("query_prefix", os.getenv("EMBEDDING_QUERY_PREFIX", "")),
            os.getenv("QDRANT_COLLECTION_PREFIX") or "byrag"]
    return hashlib.sha256(json.dumps(tag, ensure_ascii=False).encode()).hexdigest()


def _load_legacy(paths):
    base = Path(paths.tenant_dir)
    uploads = Path(paths.documents_dir)

    def lines(name):
        f = uploads / name
        return f.read_text(encoding="utf-8").splitlines() if f.exists() else []

    return {
        "documents": secure_pickle_load(base / "documents.pkl"),
        "questions": secure_pickle_load(base / "questions.pkl"),
        "mapping": secure_pickle_load(base / "question_to_doc_mapping.pkl"),
        "bm25_model": secure_pickle_load(base / "bm25_model.pkl") if (base / "bm25_model.pkl").exists() else None,
        "files": lines("processed_files.txt") or paths.source_names(),
        "hashes": lines("processed_hashes.txt"),
        "batches": [LEGACY_BATCH],
    }


def merge_mappings(target, incoming):
    """Copy only touched lists so entries shared with an active reader stay immutable."""
    for question, ids in incoming.items():
        if question not in target:
            target[question] = ids
            continue
        old = target[question]
        combined = list(dict.fromkeys(
            ([old] if isinstance(old, str) else list(old)) + ([ids] if isinstance(ids, str) else list(ids))
        ))
        target[question] = combined[0] if len(combined) == 1 else combined
    return target


def _expand(paths, manifest):
    if "segments" not in manifest:
        return manifest
    if manifest.get("tenant_id") != paths.tenant_id or not manifest["segments"]:
        raise CorpusError("Invalid corpus manifest.")
    docs, questions, mapping, indices = [], [], {}, []
    for part_id in manifest["segments"]:
        part = secure_pickle_load(paths.segment(part_id))
        if part.get("part_id") != part_id or part.get("tenant_id") != paths.tenant_id:
            raise CorpusError("Corpus segment does not match the manifest.")
        docs.extend(part["documents"])
        questions.extend(part["questions"])
        merge_mappings(mapping, part["mapping"])
        if manifest["bm25_enabled"]:
            indices.append(part["bm25_model"])
    model = None
    if indices:
        from retriever import merge_bm25_models
        model = merge_bm25_models(indices)
    return dict(manifest, documents=docs, questions=questions, mapping=mapping, bm25_model=model)


def _save_snapshot(paths, snapshot, delta=None, started=None):
    """Write an immutable signed segment and publish its signed manifest last."""
    manifest = {k: snapshot[k] for k in ("embedding_id", "files", "hashes", "batches", "source_by_hash") if k in snapshot}
    part_id = uuid.uuid4().hex
    segments = snapshot.get("segments") or []
    if not segments or not delta or len(segments) >= max(2, int(os.getenv("CORPUS_COMPACT_AFTER", "32"))):
        segments, delta = [], snapshot
    segment = {k: delta[k] for k in ("documents", "questions", "mapping", "bm25_model")}
    segment.update(tenant_id=paths.tenant_id, part_id=part_id)
    path = paths.segment(part_id)
    try:
        secure_pickle_dump(segment, path)
        manifest.update(segments=[*segments, part_id], tenant_id=paths.tenant_id,
                        bm25_enabled=snapshot.get("bm25_model") is not None,
                        build_ms=round((time.monotonic() - started) * 1000, 2) if started is not None else None)
        secure_pickle_dump(manifest, paths.snapshot)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    snapshot.update(manifest)


def snapshot_bytes(paths, snapshot):
    files = ([paths.snapshot, *(paths.segment(part) for part in snapshot.get("segments", []))]
             if paths.snapshot.exists() else [Path(paths.tenant_dir, name) for name in _LEGACY_FILES])
    return sum(path.stat().st_size for path in files if path.is_file())


def _validate(snapshot):
    docs = snapshot["documents"]
    by_id = {d["id"]: d for d in docs}
    if not docs or not snapshot["questions"] or not snapshot["batches"]:
        raise CorpusError("Incomplete corpus snapshot. Rebuild from the source documents.")
    if len(by_id) != len(docs):
        raise CorpusError("Duplicate chunk IDs detected. Rebuild from source documents.")
    mapping = snapshot["mapping"]
    for q in set(snapshot["questions"]):
        ids = mapping.get(q)
        if not ids or any(key not in by_id for key in ([ids] if isinstance(ids, str) else ids)):
            raise CorpusError("Question mapping does not match the corpus. Rebuild from source documents.")
    bm25 = snapshot.get("bm25_model")
    if bm25 is not None and bm25.corpus_size != len(docs):
        raise CorpusError("BM25 size does not match the corpus. Rebuild the index.")
    return by_id


def load_snapshot(paths, *, fresh=False):
    sig = paths.signature()
    if not sig:
        return None
    with _cache_lock:
        entry = _cache.get(paths.tenant_dir)
        if not fresh and entry and entry[0] == sig:
            _cache.move_to_end(paths.tenant_dir)
            return entry[1]

    try:
        snap = _expand(paths, secure_pickle_load(paths.snapshot)) if sig[0] == "snapshot" else _load_legacy(paths)
        snap["doc_by_id"] = _validate(snap)
    except CorpusError:
        raise
    except Exception as exc:
        logger.warning("Corpus metadata unreadable for tenant %s (%s)", paths.tenant_id, type(exc).__name__)
        raise CorpusError("Corpus metadata failed validation. Check shared signing configuration or rebuild from source.") from exc

    with _cache_lock:
        _cache[paths.tenant_dir] = (sig, snap)
        _cache.move_to_end(paths.tenant_dir)
        while len(_cache) > max(1, int(os.getenv("TENANT_CACHE_MAX_SIZE", "16"))):
            _cache.popitem(last=False)
    return snap


def invalidate(paths):
    with _cache_lock:
        _cache.pop(paths.tenant_dir, None)
    runtime_cache.bump_corpus_version(paths.tenant_id)


def check_embedding(snapshot, params):
    if snapshot.get("embedding_id") and snapshot["embedding_id"] != embedding_id(params):
        raise CorpusError("Embedding configuration changed. Reindex the corpus with the server configuration.")


def check_counts(paths, snapshot):
    counts = get_qdrant_store().counts(paths.tenant_id, snapshot["batches"])
    for kind in ("documents", "questions"):
        expected = len(snapshot[kind])
        if counts[kind] != expected:
            raise CorpusError(
                f"Qdrant {kind} count {counts[kind]} differs from metadata count {expected}. "
                "Run reindex_qdrant.py to rebuild."
            )
    return counts


def publish(paths, snapshot, previous_batches, question_vectors, document_vectors, sources=(), *,
            delta=None, started=None, before_publish=None):
    """Upload only the delta. Publish the snapshot last or discard the failed batch."""
    batch = uuid.uuid4().hex
    snapshot["batches"] = [*previous_batches, batch]
    _validate(snapshot)
    qstore = get_qdrant_store()
    tenant = paths.tenant_id
    copied = []
    try:
        qstore.upsert_questions(
            tenant, snapshot["questions"][-len(question_vectors):],
            snapshot["mapping"], question_vectors, batch_id=batch,
        )
        qstore.upsert_documents(
            tenant, snapshot["documents"][-len(document_vectors):],
            document_vectors, batch_id=batch,
        )
        counts = check_counts(paths, snapshot)
        if before_publish:
            before_publish()
        for stage_path in sources:
            target = Path(paths.documents_dir, stage_path.name)
            if not target.exists():
                os.replace(stage_path, target)
                copied.append(target)
        _save_snapshot(paths, snapshot, delta, started)
    except Exception:
        try:
            qstore.delete_tenant(tenant, batches=[batch])
        except Exception:
            logger.warning("Unpublished Qdrant batch %s needs cleanup", batch)
        for path in copied:
            path.unlink(missing_ok=True)
        raise

    invalidate(paths)
    return counts


def compact(paths, snapshot):
    """Caller holds the writer lock. Keep the previous batches for readers until retention expires."""
    started = time.monotonic()
    updated = dict(snapshot)
    if len(snapshot["batches"]) == 1:
        _save_snapshot(paths, updated, started=started)
    else:
        batch = uuid.uuid4().hex
        qstore = get_qdrant_store()
        try:
            qstore.copy_batches(paths.tenant_id, snapshot["batches"], batch)
            updated["batches"] = [batch]
            check_counts(paths, updated)
            _save_snapshot(paths, updated, started=started)
        except Exception:
            try:
                qstore.delete_tenant(paths.tenant_id, batches=[batch])
            except Exception:
                logger.warning("Unpublished compaction batch requires cleanup")
            raise
    invalidate(paths)
    return updated


def clear(paths):
    """Only remove corpus artifacts. Ontology and queued job inputs are separate."""
    with paths.writer():
        exists = bool(paths.signature() or paths.source_names())
        if not exists:
            paths.advance_epoch()
            return False
        try:
            get_qdrant_store().delete_tenant(paths.tenant_id)
        finally:
            # A partial remote failure must not leave successful cached answers.
            invalidate(paths)
        paths.advance_epoch()
        paths.snapshot.unlink(missing_ok=True)
        paths.retirement.unlink(missing_ok=True)
        if paths.segments.is_dir():
            shutil.rmtree(paths.segments)
        for name in _LEGACY_FILES:
            Path(paths.tenant_dir, name).unlink(missing_ok=True)
        if os.path.isdir(paths.documents_dir):
            shutil.rmtree(paths.documents_dir)
        return True
