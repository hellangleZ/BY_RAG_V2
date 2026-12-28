"""Preview or compact one tenant and prune inactive batches after a retention period."""

import argparse
import hashlib
import json
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from core_logic import get_tenant_paths
from corpus_store import CorpusError, check_counts, check_embedding, compact, load_snapshot
from model_config import embedding_params
from secure_pickle import secure_pickle_dump, secure_pickle_load
from vector_store import LEGACY_BATCH, get_qdrant_store


def _inactive(paths, snapshot, store):
    live = set(snapshot["batches"])
    inventory = store.batch_counts(paths.tenant_id)
    if not live.issubset(inventory):
        raise CorpusError("At least one published batch is missing.")
    result = {}
    for batch, counts in inventory.items():
        if batch not in live and (batch == LEGACY_BATCH or re.fullmatch("[0-9a-f]{32}", batch)):
            result["batch/" + batch] = counts
    for path in paths.segments.glob("*.pkl"):
        if (path.is_file() and not path.is_symlink() and re.fullmatch("[0-9a-f]{32}", path.stem)
                and path.stem not in snapshot.get("segments", [])):
            result["segment/" + path.stem] = {"bytes": path.stat().st_size}
    return result


def maintain(tenant, *, apply=False, consolidate=False, retention_hours=24):
    if type(retention_hours) is not int or retention_hours < 1:
        raise ValueError("Retention must be at least one hour.")
    paths = get_tenant_paths(tenant)
    folder = Path(paths.tenant_dir)
    if not folder.is_dir() or folder.is_symlink() or paths.segments.is_symlink():
        raise CorpusError("Expected a local tenant corpus directory.")
    with paths.writer() if apply else nullcontext():
        signature = paths.signature()
        snapshot = load_snapshot(paths, fresh=True)
        if not snapshot:
            raise CorpusError("No signed corpus to maintain.")
        check_embedding(snapshot, embedding_params())
        check_counts(paths, snapshot)
        store = get_qdrant_store()
        scope = hashlib.sha256(json.dumps([tenant, store.url, store.prefix, paths.epoch()]).encode()).hexdigest()
        ledger = secure_pickle_load(paths.retirement) if paths.retirement.exists() else {}
        first_seen = ledger.get("first_seen", {}) if ledger.get("scope") == scope else {}
        needs_compaction = len(snapshot["batches"]) > 1 or len(snapshot.get("segments", [])) > 1
        if apply and consolidate and needs_compaction:
            snapshot = compact(paths, snapshot)
            signature = paths.signature()
        candidates = _inactive(paths, snapshot, store)
        if signature != paths.signature():
            raise CorpusError("Corpus changed during inspection. Run maintenance again.")
        now = time.time()
        keep, expired = {}, {}
        for key, info in candidates.items():
            since = first_seen.get(key, now)
            if now - since >= retention_hours * 3600:
                expired[key] = info
            else:
                keep[key] = since
        if apply:
            if expired:
                # Re-read signed state while holding the shared writer lock before any deletion.
                current = load_snapshot(paths, fresh=True)
                check_counts(paths, current)
                if signature != paths.signature():
                    raise CorpusError("Publication changed before cleanup.")
                for key in expired:
                    kind, item = key.split("/", 1)
                    if kind == "batch" and item not in current["batches"]:
                        store.delete_tenant(tenant, batches=[item])
                    elif kind == "segment" and item not in current.get("segments", []):
                        paths.segment(item).unlink(missing_ok=True)
                check_counts(paths, current)
            secure_pickle_dump({"scope": scope, "first_seen": keep}, paths.retirement)
        return {
            "applied": apply, "retention_hours": retention_hours,
            "compact_requested": consolidate, "compaction_needed_before_run": needs_compaction,
            "active_batches": len(snapshot["batches"]), "active_segments": len(snapshot.get("segments", [])),
            "retained": {key: candidates[key] for key in keep},
            "deleted" if apply else "eligible": expired,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--apply", action="store_true", help="Record observations and delete expired inactive data.")
    parser.add_argument("--compact", action="store_true", help="Consolidate active batches without calling any model.")
    parser.add_argument("--retention-hours", type=int, default=24, help="Minimum hours since first observation, at least 1.")
    args = parser.parse_args(argv)
    try:
        report = maintain(args.tenant, apply=args.apply, consolidate=args.compact, retention_hours=args.retention_hours)
    except Exception as exc:
        print(f"Maintenance stopped ({type(exc).__name__}). Verify signed metadata and Qdrant counts.", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
