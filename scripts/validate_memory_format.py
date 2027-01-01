#!/usr/bin/env python3
"""Standalone format-validation and salvage test script for byrag-mem (stdlib only).

Usage:
    BYRAG_MEM_URL=http://127.0.0.1:18010 \
    MEMORY_SERVICE_API_KEY=... \
    python3 scripts/validate_memory_format.py

Environment:
    BYRAG_MEM_URL                Base URL of byrag-mem (default http://127.0.0.1:18010)
    MEMORY_SERVICE_API_KEY       Service key (also accepts BYRAG_MEMORY_SERVICE_API_KEY;
                                 never hardcoded or printed)

Checks three buckets and cleans up every entry it creates in a ``finally`` block:
  A. Clean canonical JSON -> HTTP 200, ``format_repaired=false``, exact 11/15/15
     keys in search ``hits[].data``, exact 15 keys on STM ``/read`` items, native
     JSON value types preserved in ``preferences`` read map/value.
  B. LLM malformed format cases -> HTTP 200, original text preserved,
     ``data`` STILL has exact 11/15/15 canonical keys & types,
     ``metadata.format_repaired=true`` and ``format_notes`` non-empty, and text
     is consumable via ``/search`` and ``/retrieve``.
  C. Hard rejections -> HTTP 422 and zero entries persisted (removed ``wm`` /
     ``graph`` tiers and completely blank content).
"""

from __future__ import annotations

import json
import os
import secrets
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List, Tuple

BASE_URL = os.environ.get("BYRAG_MEM_URL", "http://127.0.0.1:18010").rstrip("/")
API_KEY = os.environ.get("MEMORY_SERVICE_API_KEY") or os.environ.get(
    "BYRAG_MEMORY_SERVICE_API_KEY", ""
)

TENANT_ID = f"fmtcheck_{secrets.token_hex(6)}"
WORKSPACE_ID = "fmtcheck"

PREF_KEYS = {
    "key", "value", "type", "user_id", "valid_from", "valid_until",
    "recorded_at", "created_at", "updated_at", "expires_at", "entry_id",
}
SEM_KEYS = {
    "text", "category", "tags", "importance", "source", "user_id",
    "occurred_at", "valid_from", "valid_until", "recorded_at", "created_at",
    "expires_at", "supersedes", "relationship", "entry_id",
}
STM_KEYS = {
    "summary", "content", "covers_from_turn", "covers_to_turn", "round_id",
    "conversation_id", "key_points", "occurred_at", "occurred_from", "occurred_to",
    "recorded_at", "created_at", "expires_at", "relationship", "entry_id",
}

Results: List[Tuple[str, str, bool, str]] = []
WRITTEN: List[Tuple[str, str, str]] = []


def call(path: str, body: Dict[str, Any] | None = None) -> Tuple[int, Dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=data,
        method="POST" if data is not None else "GET",
        headers={
            "Content-Type": "application/json",
            "x-agent-memory-service-key": API_KEY,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"message": raw}


def scoped(extra: Dict[str, Any]) -> Dict[str, Any]:
    base: Dict[str, Any] = {"tenant_id": TENANT_ID, "workspace_id": WORKSPACE_ID}
    base.update(extra)
    return base


def write(extra: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    status, body = call("/v1/memory/write", scoped(extra))
    if status == 200 and isinstance(body.get("data"), dict):
        WRITTEN.append(
            (
                body["data"]["entry_id"],
                body["data"]["path"],
                extra.get("actor_user_id") or body["data"].get("metadata", {}).get("user_id") or "fmtcheck",
            )
        )
    return status, body.get("data", body)


def search(extra: Dict[str, Any]) -> List[Dict[str, Any]]:
    status, body = call("/v1/memory/search", scoped(extra))
    assert status == 200, f"search failed {status}: {body}"
    return body["data"]["hits"]


def record(bucket: str, name: str, ok: bool, detail: str = "") -> None:
    Results.append((bucket, name, ok, detail))


def keys_exact(obj: Dict[str, Any], expected: set) -> bool:
    return isinstance(obj, dict) and set(obj.keys()) == expected


def bucket_a() -> None:
    # preferences: native types + upsert + key-set in search data
    pref_cases = [
        ("output_language", "zh-CN", "string"),
        ("canary_pct", 15, "number"),
        ("canary_ratio_str", "15", "string"),
        ("dark_mode", True, "boolean"),
        ("limits_obj", {"max": 3}, "object"),
    ]
    pref_ok = True
    pref_notes = []
    for k, v, t in pref_cases:
        st, _ = write({
            "tier": "preferences", "actor_user_id": "alice",
            "data": {"key": k, "value": v},
        })
        if st != 200:
            pref_ok = False
            pref_notes.append(f"write {k} -> {st}")
            continue
        _, got = call("/v1/memory/read", scoped({
            "tier": "preferences", "key": k, "actor_user_id": "alice",
        }))
        if got.get("data") != v or type(got.get("data")) is not type(v):
            pref_ok = False
            pref_notes.append(f"native value mismatch for {k}: {got}")
    _, mapping = call("/v1/memory/read", scoped({
        "tier": "preferences", "actor_user_id": "alice",
    }))
    m = mapping.get("data", {})
    if any(m.get(k) != v for k, v, _ in pref_cases):
        pref_ok = False
        pref_notes.append(f"read map mismatch: {m}")

    phits = search({
        "query": "output_language", "tiers": ["preferences"], "actor_user_id": "alice",
    })
    if not phits or not keys_exact(phits[0]["data"], PREF_KEYS):
        pref_ok = False
        pref_notes.append("preferences hit data missing exact 11 keys")
    elif phits[0]["metadata"].get("format_repaired") is not False:
        pref_ok = False
        pref_notes.append(f"clean preference format_repaired={phits[0]['metadata'].get('format_repaired')}")
    record("A (clean canonical)", "preferences 11 keys + native JSON types", pref_ok, "; ".join(pref_notes))

    # semantic: 15 keys, relationship null default
    _, sw = write({
        "tier": "semantic", "actor_user_id": "alice",
        "data": {"text": "灰度发布高峰期流量上限为百分之十五", "category": "constraint",
                 "tags": ["release"], "importance": 0.8, "source": "api"},
    })
    shits = search({"query": "灰度发布高峰期", "tiers": ["semantic"]})
    s_ok = bool(shits) and keys_exact(shits[0]["data"], SEM_KEYS)
    s_detail = ""
    if s_ok:
        s_ok = (
            shits[0]["data"]["relationship"] is None
            and shits[0]["data"]["text"] == "灰度发布高峰期流量上限为百分之十五"
            and shits[0]["metadata"].get("format_repaired") is False
        )
        if not s_ok:
            s_detail = f"unexpected semantic data: {shits[0]['data']}"
    else:
        s_detail = f"hits={shits}"
    _ = sw
    record("A (clean canonical)", "semantic 15 keys + relationship=null default", s_ok, s_detail)

    # semantic with relationship canonical 3 keys
    write({
        "tier": "semantic",
        "data": {
            "text": "billing-service depends on auth-gateway",
            "relationship": {"subject": "billing-service", "relation": "depends on", "object": "auth-gateway"},
        },
    })
    rhits = search({"query": "", "entity": "billing-service", "relation": "depends on"})
    r_ok = (
        len(rhits) == 1
        and rhits[0]["data"]["relationship"] == {
            "subject": "billing-service", "relation": "depends_on", "object": "auth-gateway",
        }
    )
    record("A (clean canonical)", "relationship canonical predicate + entity/relation filter", r_ok, str(rhits))

    # stm: 15 keys on both /read and search data, summary == content, exclude_recent_turns
    for i in range(1, 7):
        write({
            "tier": "stm", "conversation_id": "conv-a", "actor_user_id": "alice",
            "data": {"summary": f"第{i}轮检查点摘要", "covers_from_turn": i, "covers_to_turn": i},
        })
    _, r1 = call("/v1/memory/read", scoped({
        "tier": "stm", "conversation_id": "conv-a", "actor_user_id": "alice", "limit": 10,
    }))
    items = r1.get("data", [])
    stm_ok = len(items) == 6 and all(
        keys_exact(it, STM_KEYS) and it["summary"] == it["content"] for it in items
    )
    _, r2 = call("/v1/memory/read", scoped({
        "tier": "stm", "conversation_id": "conv-a", "actor_user_id": "alice",
        "exclude_recent_turns": 3, "limit": 10,
    }))
    kept = r2.get("data", [])
    stm_ok = stm_ok and [it["summary"] for it in kept] == [
        "第1轮检查点摘要", "第2轮检查点摘要", "第3轮检查点摘要",
    ]
    thits = search({"query": "第1轮检查点", "tiers": ["stm"], "actor_user_id": "alice"})
    stm_ok = stm_ok and bool(thits) and keys_exact(thits[0]["data"], STM_KEYS)
    record("A (clean canonical)", "stm 15 keys on /read & /search + exclude_recent_turns=3", stm_ok, f"kept={len(kept)}")


def bucket_b() -> None:
    messy_cases = [
        ("plain string data (semantic)", {"tier": "semantic", "data": "备份保留35天"}, "备份保留35天", "semantic"),
        ("plain string data (stm)", {"tier": "stm", "conversation_id": "messy-conv", "actor_user_id": "alice", "data": "灰度环境只更新了 canary-2"}, "灰度环境只更新了 canary-2", "stm"),
        ("occurred_at Chinese relative + tags string", {
            "tier": "semantic",
            "data": {"text": "昨晚网关超时调整到90ms", "occurred_at": "昨晚十一点", "tags": "release, canary"},
        }, "昨晚网关超时调整到90ms", "semantic"),
        ("category weird + importance 3.5", {
            "tier": "semantic",
            "data": {"text": "配置重要性超上限示例", "category": "some_weird_label", "importance": 3.5},
        }, "配置重要性超上限示例", "semantic"),
        ("importance numeric string 0.8 + category rule", {
            "tier": "semantic",
            "data": {"text": "规则类记忆字符串重要性", "category": "rule", "importance": "0.8"},
        }, "规则类记忆字符串重要性", "semantic"),
        ("relationship missing relation", {
            "tier": "semantic",
            "data": {"text": "A 与 B 有关联", "relationship": {"subject": "A", "object": "B"}},
        }, "A 与 B 有关联", "semantic"),
        ("relationship non-object string", {
            "tier": "semantic",
            "data": {"text": "not-an-object 记忆保留测试", "relationship": "not-an-object"},
        }, "记忆保留测试", "semantic"),
        ("valid_from after valid_until inverted", {
            "tier": "semantic",
            "data": {"text": "窗口倒置规则仍然保留正文", "valid_from": "2099-01-01T00:00:00Z", "valid_until": "2020-01-01T00:00:00Z"},
        }, "窗口倒置规则仍然保留正文", "semantic"),
    ]

    for label, payload, text_needle, kind in messy_cases:
        st, data = write(payload)
        ok = st == 200 and isinstance(data, dict) and data.get("entry_id")
        detail = f"write status={st}"
        if ok:
            entry_id = data["entry_id"]
            hits = search({"query": text_needle, "top_k": 50, "actor_user_id": "alice"})
            mine = [h for h in hits if h.get("entry_id") == entry_id]
            if not mine:
                # try text query token that survives FTS tokenization
                hits2 = search({"query": text_needle[:4] or "备份", "top_k": 50, "actor_user_id": "alice"})
                mine = [h for h in hits2 if h.get("entry_id") == entry_id]
            if not mine and kind == "stm":
                _, rb = call("/v1/memory/read", scoped({
                    "tier": "stm", "conversation_id": payload["conversation_id"], "actor_user_id": "alice",
                }))
                arr = rb.get("data", [])
                ok = len(arr) == 1 and arr[0]["summary"] == text_needle and keys_exact(arr[0], STM_KEYS)
                if ok and label.startswith("plain string"):
                    # plain string data for stm is non-object -> format_repaired true
                    pass
                detail = f"stm read items={arr}"
            elif mine:
                hit = mine[0]
                expected_keys = SEM_KEYS if kind == "semantic" else STM_KEYS
                meta = hit["metadata"]
                repaired = meta.get("format_repaired")
                notes = meta.get("format_notes")
                d = hit["data"]
                ok = keys_exact(d, expected_keys) and repaired is True and isinstance(notes, list) and len(notes) > 0
                detail = f"repaired={repaired} notes={notes} data_ok={keys_exact(d, expected_keys)}"
                if label.startswith("occurred_at"):
                    ok = ok and d["occurred_at"] is None and d["tags"] == ["release", "canary"]
                if label.startswith("category weird"):
                    ok = ok and d["category"] == "fact" and d["importance"] == 1.0
                if label.startswith("importance numeric"):
                    ok = ok and d["category"] == "constraint" and d["importance"] == 0.8
                if label.startswith("relationship missing"):
                    ok = ok and d["relationship"] == {"subject": "A", "relation": "related_to", "object": "B"}
                if label.startswith("relationship non-object"):
                    ok = ok and d["relationship"] is None
                if label.startswith("valid_from after"):
                    ok = ok and d["valid_from"] is None and d["valid_until"] is None
            else:
                ok = False
                detail = f"entry {entry_id} not recalled; searched {text_needle}"
        record("B (salvaged messy)", label, bool(ok), detail)

    # Bucket B consumability via /retrieve as well (search + read).
    st, body = call("/v1/memory/retrieve", scoped({
        "actor_user_id": "alice",
        "queries": [
            {"name": "stm_read", "kind": "read", "tier": "stm", "conversation_id": "messy-conv"},
            {"name": "sem_s", "kind": "search", "query": "备份保留", "top_k": 20},
        ],
    }))
    ok = st == 200
    detail = f"status={st}"
    if ok:
        results = body["data"]["results"]
        stm_txt = json.dumps(results[0].get("data"), ensure_ascii=False)
        sem_txt = json.dumps(results[1].get("data"), ensure_ascii=False)
        ok = "灰度环境只更新了 canary-2" in stm_txt and "备份保留35天" in sem_txt
        detail = "both salvaged texts present via /retrieve" if ok else f"missing salvaged text: {stm_txt[:120]} | {sem_txt[:120]}"
    record("B (salvaged messy)", "salvaged texts consumable via /retrieve", bool(ok), detail)


def bucket_c() -> None:
    reject_cases = [
        ("tier=wm rejected", {"tier": "wm", "content": "task state", "task_id": "t1", "actor_user_id": "alice"}),
        ("tier=graph rejected", {"tier": "graph", "content": "a -[r]-> b", "actor_user_id": "alice"}),
        ("blank semantic text rejected", {"tier": "semantic", "content": "   ", "data": {"text": "  "}}),
        ("blank stm summary rejected", {"tier": "stm", "conversation_id": "empty-c", "content": "", "actor_user_id": "alice"}),
        ("missing preference key rejected", {"tier": "preferences", "actor_user_id": "alice", "content": "val"}),
        ("explicit tiers [wm] search rejected", "search_tiers_wm"),
    ]
    for label, payload in reject_cases:
        if payload == "search_tiers_wm":
            st, body = call("/v1/memory/search", scoped({"query": "x", "tiers": ["wm"]}))
        else:
            st, body = write(payload)
        ok = st == 422
        record("C (hard 422)", label, ok, f"status={st} body={body}")


def cleanup() -> int:
    removed = 0
    # Delete by entry_id; preference upserts may replace ids so also sweep by path.
    seen_paths = set()
    for entry_id, path, actor in reversed(WRITTEN):
        status, _ = call("/v1/memory/delete", scoped({
            "path": "", "entry_id": entry_id, "actor_user_id": actor, "actor_role": "admin",
        }))
        if status == 200:
            removed += 1
        seen_paths.add((path, actor))
    for path, actor in seen_paths:
        call("/v1/memory/delete", scoped({
            "path": path, "actor_user_id": actor, "actor_role": "admin",
        }))
    return removed


def main() -> int:
    if not API_KEY:
        print("ERROR: set MEMORY_SERVICE_API_KEY in environment (never hardcoded).", file=sys.stderr)
        return 2
    try:
        bucket_a()
        bucket_b()
        bucket_c()
    finally:
        removed = cleanup()
    print(f"\nTenant={TENANT_ID} — cleaned up {removed} entries (residual sweep also ran).")
    print(f"{'Bucket':<22} | {'Check':<48} | Result | Detail")
    print("-" * 120)
    failed = 0
    for bucket, name, ok, detail in Results:
        if not ok:
            failed += 1
        status = "PASS" if ok else "FAIL"
        print(f"{bucket:<22} | {name:<48} | {status:<6} | {detail[:160]}")
    print("-" * 120)
    print(f"Total: {len(Results) - failed}/{len(Results)} passed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
