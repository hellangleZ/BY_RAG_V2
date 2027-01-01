"""Stateful Qdrant REST handler (filter `must`/`must_not` matching) for mock upstream."""

from __future__ import annotations

from typing import Any, Dict, Tuple


def _cond_ok(cond: Dict[str, Any], payload: Dict[str, Any]) -> bool:
    key = cond.get("key", "")
    val = payload.get(key)
    m = cond.get("match") or {}
    if "any" in m:
        want = m["any"]
        if isinstance(val, list):
            return any(v in want for v in val)
        return val in want
    if "value" in m:
        return val == m["value"]
    return True


def _filter_ok(flt: Any, payload: Dict[str, Any]) -> bool:
    if not isinstance(flt, dict):
        return True
    for cond in flt.get("must") or []:
        if not _cond_ok(cond, payload):
            return False
    for cond in flt.get("must_not") or []:
        if _cond_ok(cond, payload):
            return False
    return True





def handle_qdrant(st: Any, method: str, path: str, body: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    rel = path[len("/qdrant/"):] if path.startswith("/qdrant/") else path.lstrip("/")
    parts = [p for p in rel.split("/") if p]
    if len(parts) < 2 or parts[0] != "collections":
        return 404, {"status": {"error": "not found"}}
    coll = parts[1]
    store = st.qdrant_collections.setdefault(coll, {})
    if not hasattr(st, "_qdrant_created"):
        st._qdrant_created = set()

    if len(parts) == 2:
        if method == "GET":
            if coll in st._qdrant_created:
                return 200, {"result": {"status": "green", "points_count": len(store)}, "status": "ok"}
            return 404, {"status": {"error": f"Collection {coll} doesn't exist!"}}
        if method == "PUT":
            st._qdrant_created.add(coll)
            return 200, {"result": True, "status": "ok"}
        if method == "DELETE":
            st.qdrant_collections.pop(coll, None)
            st._qdrant_created.discard(coll)
            return 200, {"result": True, "status": "ok"}
        return 405, {"status": {"error": "method not allowed"}}

    if parts[2] != "points":
        return 404, {"status": {"error": "unknown collection subpath"}}

    action = parts[3] if len(parts) > 3 else None
    if method == "PUT" and action is None:
        for pt in body.get("points") or []:
            pid = str(pt.get("id"))
            store[pid] = {
                "id": pt.get("id"),
                "vector": pt.get("vector") or [],
                "payload": pt.get("payload") or {},
            }
        return 200, {"result": {"operation_id": 1, "status": "completed"}, "status": "ok"}

    if method == "POST" and action is None:
        if "points" in body or "ids" not in body:
            return 400, {"status": {"error": "Format error in JSON body: missing field `ids`"}}
        return 200, {"result": {"operation_id": 1, "status": "completed"}, "status": "ok"}

    if method == "POST" and action == "search":
        qv = body.get("vector") or []
        limit = int(body.get("limit") or 5)
        flt = body.get("filter")
        scored = []
        for p in store.values():
            if not _filter_ok(flt, p["payload"]):
                continue
            dot = sum(a * b for a, b in zip(qv, p["vector"]))
            scored.append((dot, p))
        scored.sort(key=lambda x: -x[0])
        out = [{"id": p["id"], "score": s, "payload": p["payload"]} for s, p in scored[:max(1, limit)]]
        return 200, {"result": out, "status": "ok"}

    if method == "POST" and action == "query":
        qv = body.get("query") or []
        limit = int(body.get("limit") or 5)
        flt = body.get("filter")
        scored = [(sum(a * b for a, b in zip(qv, p["vector"])), p) for p in store.values() if _filter_ok(flt, p["payload"])]
        scored.sort(key=lambda x: -x[0])
        pts = [{"id": p["id"], "score": s, "payload": p["payload"]} for s, p in scored[:max(1, limit)]]
        return 200, {"result": {"points": pts}, "status": "ok"}

    if method == "POST" and action == "scroll":
        flt = body.get("filter")
        limit = int(body.get("limit") or 100)
        pts = [{"id": p["id"], "payload": p["payload"]} for p in store.values() if _filter_ok(flt, p["payload"])][:max(1, limit)]
        return 200, {"result": {"points": pts, "next_page_offset": None}, "status": "ok"}

    if method == "POST" and action == "count":
        flt = body.get("filter")
        cnt = sum(1 for p in store.values() if _filter_ok(flt, p["payload"]))
        return 200, {"result": {"count": cnt}, "status": "ok"}

    if method == "POST" and action == "delete":
        ids = body.get("points")
        if isinstance(ids, list):
            for pid in ids:
                store.pop(str(pid), None)
        flt = body.get("filter")
        if isinstance(flt, dict):
            to_del = [k for k, p in store.items() if _filter_ok(flt, p["payload"])]
            for k in to_del:
                store.pop(k, None)
        return 200, {"result": {"status": "completed"}, "status": "ok"}

    return 404, {"status": {"error": f"unhandled qdrant {method} {path}"}}
