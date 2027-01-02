"""Reference adapters for delegated Graph drives and a user's SMB mount."""
import argparse
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import urllib.error
import urllib.request
from urllib.parse import quote, urlsplit

from byrag_connector import Connector, FORMATS, Item, LIMIT, NoRedirect


def read_limited(response):
    data = response.read(LIMIT + 1)
    if not data or len(data) > LIMIT:
        raise ValueError("Empty or oversized source object")
    return data


def mounted_files(root, account, reader):
    """One explicitly bound OS session. Never infer other users' access from this mount."""
    identity = (subprocess.check_output(["whoami"], text=True).strip() if os.name == "nt"
                else __import__("pwd").getpwuid(os.geteuid()).pw_name)
    if identity.casefold() != account.casefold():
        raise PermissionError("Unexpected operating system principal")
    def link(path):
        return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0)
                                         & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    if link(root) or not root.is_dir():
        raise ValueError("Expected a mounted directory without symlinks")
    def failure(err):
        raise err
    for folder, dirs, files in os.walk(root, onerror=failure):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not link(Path(folder) / d))
        for name in sorted(files):
            path = Path(folder) / name
            if name.startswith((".", "~$")) or path.suffix.lower() not in FORMATS:
                continue
            try:
                if link(path) or not path.is_file():
                    continue
                before = path.stat()
                if not before.st_ino:
                    raise ValueError("This mount does not expose stable file IDs")
                with path.open("rb") as f:
                    data = read_limited(f)
                    after = os.fstat(f.fileno())
                if (not os.path.samestat(before, after)
                        or before.st_mtime_ns != after.st_mtime_ns
                        or not (before.st_size == after.st_size == len(data))):
                    raise RuntimeError("File changed during read. Retry scan.")
                # An SMB client can return cached bytes padded to a new file size.
                if path.suffix.lower() in {".txt", ".md", ".csv"} and b"\x00" in data:
                    raise ValueError("NUL in source text. Verify encoding and refresh the mount before retrying.")
                yield Item(str(before.st_ino), name, data, (reader,))
            except PermissionError:
                # A completed scan excludes files the configured identity can no longer open.
                continue


GRAPH = "https://graph.microsoft.com/v1.0"


def graph_request(url, content=False):
    if not url.startswith(GRAPH + "/") or urlsplit(url).netloc != "graph.microsoft.com":
        raise ValueError("Unexpected Graph page origin")
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.environ["GRAPH_TOKEN"]})
    opener = urllib.request.build_opener(NoRedirect)
    try:
        with opener.open(req, timeout=60) as response:
            return read_limited(response) if content else json.load(response)
    except urllib.error.HTTPError as exc:
        if not content or exc.code != 302:
            raise
        location = exc.headers["Location"]
    # Pre-authenticated content URLs are temporary. Never log or forward the bearer header.
    parsed = urlsplit(location)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Unexpected download target")
    with opener.open(urllib.request.Request(location), timeout=120) as response:
        return read_limited(response)


def drive_files(drive, folder, subject, reader, fetch=graph_request):
    if not subject or fetch(GRAPH + "/me?$select=id")["id"] != subject:
        raise PermissionError("Delegated Graph account mismatch")
    base = GRAPH + "/drives/" + quote(drive, safe="") + "/items/"
    pending = [folder]
    seen = set()
    while pending:
        url = base + quote(pending.pop(), safe="") + "/children"
        while url:
            if url in seen:
                raise ValueError("Repeated Graph page")
            seen.add(url)
            page = fetch(url)
            for entry in page["value"]:
                if "remoteItem" in entry or "deleted" in entry:
                    continue
                if "folder" in entry:
                    pending.append(entry["id"])
                    continue
                if "file" not in entry or Path(entry["name"]).suffix.lower() not in FORMATS:
                    continue
                path = base + quote(entry["id"], safe="")
                try:
                    data = fetch(path + "/content", True)
                    # Avoid combining metadata for one revision with bytes from another.
                    if not entry.get("eTag") or fetch(path + "?$select=eTag")["eTag"] != entry["eTag"]:
                        raise RuntimeError("Graph item changed during read. Retry scan.")
                except urllib.error.HTTPError as exc:
                    if exc.code in (403, 404):
                        continue
                    raise
                yield Item(drive + "/" + entry["id"], entry["name"], data, (reader,))
            url = page.get("@odata.nextLink")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True, help="Stable, unique per source and reader binding")
    parser.add_argument("--reader", required=True, help="Mapped BY_RAG username")
    parser.add_argument("--lease", type=int, default=300)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--q2q", action="store_true")
    modes = parser.add_subparsers(dest="mode", required=True)
    mount = modes.add_parser("smb")
    mount.add_argument("--root", type=Path, required=True)
    mount.add_argument("--account", required=True)
    drive = modes.add_parser("graph")
    drive.add_argument("--drive", required=True)
    drive.add_argument("--folder", required=True)
    drive.add_argument("--subject", required=True)
    args = parser.parse_args()
    if not args.reader.strip():
        parser.error("Empty reader")
    items = (mounted_files(args.root, args.account, args.reader) if args.mode == "smb"
             else drive_files(args.drive, args.folder, args.subject, args.reader))
    try:
        result = Connector(args.origin).reconcile(items, args.lease, args.apply, args.q2q)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        # Avoid printing signed URLs and request bodies.
        sys.exit(f"Scan stopped ({type(exc).__name__}, status {getattr(exc, 'code', '-')}). Check bindings and retry.")
    print("applied" if args.apply else "preview", json.dumps(result))


if __name__ == "__main__":
    main()
