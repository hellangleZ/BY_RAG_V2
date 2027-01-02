"""Push a trusted directory to one BY_RAG corpus. No delete or ACL replication."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "connectors" / "python"))
from byrag_connector import request, submit_batch


def sources(root, namespace):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a real directory")
    for base, dirs, files in os.walk(root, onerror=raise_error):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (Path(base) / d).is_symlink())
        for name in sorted(files):
            path = Path(base) / name
            ext = path.suffix.lower()
            if name.startswith(".") or path.is_symlink() or not path.is_file():
                continue
            if ext not in {".md", ".pdf", ".txt", ".csv", ".docx"}:
                print("unsupported", path.relative_to(root))
                continue
            rel = path.relative_to(root).as_posix()
            key = hashlib.sha256(rel.encode()).hexdigest()[:24]
            label = re.sub(r'[^A-Za-z0-9_-]', '_', path.stem)[:50]
            yield path, f"{namespace}-{label}-{key}{ext}"


def raise_error(err):
    raise err


def stage(batch, q2q, current):
    submissions = {}
    for name, _, _ in batch:
        item = {"note": "Reviewed directory import: " + name}
        if name in current:
            item.update(document_id=current[name]["document_id"], base_revision=current[name]["revision_id"])
        else:
            item.update(client_key=name)
        submissions[name] = item
    submit_batch(batch, submissions, q2q)
    print("staged", len(batch), "candidates. Publish separately after review.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--source", required=True, help="Stable unique folder identifier")
    parser.add_argument("--apply", action="store_true", help="Upload changes (default is preview)")
    parser.add_argument("--q2q", action="store_true", help="Require generated questions")
    parser.add_argument("--plan", type=Path, help="Create a JSON review file for changed sources")
    parser.add_argument("--approve", type=Path, help="Apply reviewed changes matching both revisions and hashes")
    args = parser.parse_args()
    if args.approve and not args.apply:
        parser.error("--approve requires --apply")
    if args.plan and args.apply:
        parser.error("Generate a review plan separately")
    approved = json.loads(args.approve.read_text(encoding="utf8")) if args.approve else {}
    changes = {}
    if not re.fullmatch("[A-Za-z0-9_-]{1,32}", args.source):
        parser.error("Invalid source name")
    current = {}
    for v in request("/api/documents")["revisions"]:
        if v.get("client_key"):
            current.setdefault(v["client_key"], v)
    batch = []
    size = 0
    for path, name in sources(args.folder, args.source):
        if path.stat().st_size > 30 * 1024**2:
            raise ValueError(f"Over 30 MiB: {path}")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if current.get(name, {}).get("sha256") == digest:
            print("unchanged", path.relative_to(args.folder))
            continue
        print("update" if name in current else "add", path.relative_to(args.folder), "=>", name)
        if name in current:
            item = {"path": path.relative_to(args.folder).as_posix(),
                    "expected_revision": current[name]["revision_id"],
                    "current_sha256": current[name]["sha256"], "incoming_sha256": digest}
            if approved.get(name) != item:
                changes[name] = item
                print("requires review", name)
                continue
        if not args.apply:
            continue
        if batch and (len(batch) >= 10 or size + len(data) > 30 * 1024**2):
            stage(batch, args.q2q, current)
            batch, size = [], 0
        batch.append((name, data, path.name))
        size += len(data)
    if batch:
        stage(batch, args.q2q, current)
    if args.plan:
        with args.plan.open("x", encoding="utf8") as out:
            json.dump(changes, out, ensure_ascii=False, indent=2)
    if args.apply and changes:
        raise RuntimeError("Unapproved or changed updates withheld. Review a fresh plan.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        sys.exit(f"Import stopped. Check completed batches before retrying. {exc}")
