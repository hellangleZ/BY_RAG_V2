"""Run in the operator's network. The connector never auto-publishes source content."""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
import urllib.request
from urllib.parse import urlsplit
import uuid

LIMIT = 30 * 1024 * 1024
FORMATS = {".txt", ".md", ".pdf", ".docx", ".csv"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def request(route, body=None, mime="application/json"):
    url = os.environ["BYRAG_URL"].rstrip("/")
    target = urlsplit(url)
    if target.scheme != "https" and not (
        target.scheme == "http" and target.hostname in {"localhost", "127.0.0.1", "::1"}
    ):
        raise ValueError("Use HTTPS outside localhost")
    headers = {"Authorization": "Bearer " + os.environ["BYRAG_TOKEN"], "Content-Type": mime}
    req = urllib.request.Request(url + route, data=body, headers=headers)
    with urllib.request.build_opener(NoRedirect).open(req, timeout=300) as response:
        return json.load(response)


def submit_batch(batch, submissions, q2q=False, transport=request):
    """batch contains (transport name, bytes, display name)."""
    boundary = uuid.uuid4().hex
    body = bytearray()
    labels = {key: label for key, _, label in batch}
    if not batch or len(labels) != len(batch) or labels.keys() != submissions.keys():
        raise ValueError("One submission per unique transport name required")
    fields = {"submissions": submissions, "display_names": labels, "generate_questions": q2q}
    for field, value in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"\r\n\r\n'.encode())
        body.extend(json.dumps(value).encode() + b"\r\n")
    for name, data, _ in batch:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]{1,180}", name) or len(data) > LIMIT:
            raise ValueError("Invalid part name or size")
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n\r\n'.encode())
        body.extend(data + b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    result = transport("/api/documents/stage", bytes(body), "multipart/form-data; boundary=" + boundary)
    if len(result["candidates"]) != len(batch):
        raise RuntimeError("Incomplete batch")
    return result["candidates"]


@dataclass(frozen=True)
class Item:
    key: str
    label: str
    content: bytes
    readers: tuple[str, ...]


class Connector:
    """One writer per (resolved tenant, owner, origin). Reader IDs are mapped BY_RAG accounts."""
    def __init__(self, origin, transport=request):
        if not origin.strip():
            raise ValueError("Stable origin required")
        self.origin = origin
        self.transport = transport

    def post(self, path, **values):
        return self.transport("/api/documents/" + path, json.dumps(dict(origin=self.origin, **values)).encode())

    def group(self, group_id, seq, expires_ms, members):
        return self.post("groups", group_id=group_id, seq=seq, expires_ms=expires_ms, members=members)

    def policy(self, key, doc, seq, expires_ms, *, complete, users=(), groups=(), denied_users=(),
               denied_groups=(), inherited_from=None, digest=None):
        return self.post("acl", document_id=doc, object_key=key, seq=seq, expires_ms=expires_ms,
                         complete=complete, allow_users=users, allow_groups=groups, deny_users=denied_users,
                         deny_groups=denied_groups, inherited_from=inherited_from, content_sha256=digest)

    def reconcile(self, items, lease=300, apply=False, q2q=False):
        """Use only with a complete, authoritative enumeration. Interrupted scans do not infer removal."""
        if not 1 <= lease <= 3600:
            raise ValueError("Lease must be between 1 and 3600 seconds")
        current = {}
        for r in self.transport("/api/documents")["revisions"]:
            if r["origin"] == self.origin:
                current.setdefault(r["object_key"], r)
        counts = dict(candidates=0, unchanged=0, revoked=0)
        seen = set()
        for item in items:
            if not item.key or item.key in seen:
                raise ValueError("Missing or duplicate object identity")
            seen.add(item.key)
            prior = current.get(item.key)
            digest = sha256(item.content).hexdigest()
            seq = prior["acl_seq"] + 1 if prior else 1
            until = int(time.time() * 1000) + lease * 1000
            if prior and prior["sha256"] == digest and prior["display_name"] == item.label:
                doc = prior["document_id"]
                counts["unchanged"] += 1
            else:
                counts["candidates"] += 1
                if not apply:
                    continue
                submission = dict(note="Source review required: " + self.origin)
                if prior:
                    # Stop serving superseded source bytes even if subsequent processing fails.
                    self.policy(item.key, prior["document_id"], seq, 0, complete=False)
                    seq += 1
                    submission.update(document_id=prior["document_id"], base_revision=prior["revision_id"])
                else:
                    submission.update(origin=self.origin, object_key=item.key)
                name = uuid.uuid4().hex + Path(item.label).suffix.lower()
                staged = submit_batch([(name, item.content, item.label)], {name: submission}, q2q, self.transport)
                doc = staged[0]["document_id"]
            if apply:
                self.policy(item.key, doc, seq, until, complete=True, users=item.readers, digest=digest)
        for key in current.keys() - seen:
            counts["revoked"] += 1
            old = current[key]
            if apply:
                self.policy(key, old["document_id"], old["acl_seq"] + 1, 0, complete=False)
        return counts
