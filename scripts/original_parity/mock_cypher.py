"""Stateful in-memory Neo4j Cypher engine for the Python black-box mock upstream."""

from __future__ import annotations

import re
from collections import Counter, deque
from typing import Any, Dict, List, Optional, Tuple
import json


def _neo_resp(cols: List[str], rows: List[List[Any]]) -> Dict[str, Any]:
    return {
        "columns": cols,
        "data": [{"row": r} for r in rows],
    }


def _empty_cypher() -> Dict[str, Any]:
    return {"columns": [], "data": []}


def _edges_for(state: UpstreamState, tenant: str) -> List[Dict[str, Any]]:
    return [
        e for e in state.neo_edges
        if e["label"] == "RELATES"
        and e["tenant"] == tenant
        and (tenant, e["src"]) in state.neo_nodes
        and (tenant, e["dst"]) in state.neo_nodes
    ]


def _merge_node(state: UpstreamState, tenant: str, row: Dict[str, Any], source: str, ont_tag: str) -> None:
    name = str(row.get("name") or "").strip()
    if not name:
        return
    key = (tenant, name)
    ntype = str(row.get("type") or "").strip() or "Concept"
    desc = str(row.get("description") or "")
    aliases = [str(a) for a in (row.get("aliases") or []) if str(a).strip() and str(a) != name]
    attrs_j = row.get("attributes_json")
    if not isinstance(attrs_j, str):
        attrs = row.get("attributes") or {}
        attrs_j = json.dumps(attrs, ensure_ascii=False) if attrs else ""

    existing = state.neo_nodes.get(key)
    if existing is not None:
        if ntype and ntype != "Concept":
            existing["type"] = ntype
        elif not existing.get("type"):
            existing["type"] = ntype
        if not existing.get("description") and desc:
            existing["description"] = desc
        for a in aliases:
            if a not in existing["aliases"]:
                existing["aliases"].append(a)
        if not existing.get("attributes_json") and attrs_j:
            existing["attributes_json"] = attrs_j
        if source:
            if not existing.get("source"):
                existing["source"] = source
            if source not in existing["sources"]:
                existing["sources"].append(source)
        if ont_tag:
            existing["ontology"] = ont_tag
    else:
        state.neo_nodes[key] = {
            "tenant": tenant,
            "name": name,
            "type": ntype,
            "description": desc,
            "aliases": aliases,
            "attributes_json": attrs_j,
            "source": source,
            "sources": [source] if source else [],
            "ontology": ont_tag or "general:2.0",
            "group_id": "",
            "labels": [],
            "summary": "",
        }


def _merge_rel(state: UpstreamState, tenant: str, row: Dict[str, Any], source: str, ont_tag: str) -> None:
    src = str(row.get("source") or "").strip()
    dst = str(row.get("target") or "").strip()
    rel = str(row.get("relation") or row.get("type") or "").strip()
    if not src or not dst or not rel or src == dst:
        return
    for ep in (src, dst):
        if (tenant, ep) not in state.neo_nodes:
            _merge_node(state, tenant, {"name": ep, "type": "Concept"}, source, ont_tag)
    desc = str(row.get("description") or "")
    conf = float(row.get("confidence", 0.85))
    for e in state.neo_edges:
        if e["label"] == "RELATES" and e["tenant"] == tenant and e["src"] == src and e["dst"] == dst and e["type"] == rel:
            e["confidence"] = max(e["confidence"], conf)
            if not e["description"] and desc:
                e["description"] = desc
            return
    state.neo_edges.append({
        "tenant": tenant, "src": src, "dst": dst, "type": rel, "label": "RELATES",
        "description": desc, "confidence": conf, "source": source, "fact": "", "group_id": "",
    })


def _bfs_scope(state: UpstreamState, tenant: str, start: str, depth: int) -> List[str]:
    seen = {start}
    frontier = [start]
    for _ in range(max(1, min(depth, 6))):
        nxt = []
        for cur in frontier:
            for e in _edges_for(state, tenant):
                other = e["dst"] if e["src"] == cur else (e["src"] if e["dst"] == cur else None)
                if other and other not in seen:
                    seen.add(other)
                    nxt.append(other)
        if not nxt:
            break
        frontier = nxt
    return sorted(seen)


def _shortest_path(state: UpstreamState, tenant: str, src: str, dst: str, max_d: int) -> Optional[Tuple[List[str], List[Tuple[str, str]]]]:
    if (tenant, src) not in state.neo_nodes or (tenant, dst) not in state.neo_nodes:
        return None
    q = deque([(src, [src], [])])
    visited = {src}
    while q:
        cur, nodes, rels = q.popleft()
        if len(nodes) - 1 >= max_d:
            continue
        for e in _edges_for(state, tenant):
            nxt = None
            if e["src"] == cur:
                nxt = e["dst"]
            elif e["dst"] == cur:
                nxt = e["src"]
            if nxt is None:
                continue
            new_nodes = nodes + [nxt]
            new_rels = rels + [(e["type"], e["description"])]
            if nxt == dst:
                return new_nodes, new_rels
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, new_nodes, new_rels))
    return None


def _exec_cypher(state: UpstreamState, cypher: str, p: Dict[str, Any]) -> Dict[str, Any]:
    c = re.sub(r"\s+", " ", cypher).strip()
    tenant = str(p.get("tenant_id") or "")

    if c.startswith("CREATE INDEX") or c.startswith("CREATE CONSTRAINT") or c.startswith("RETURN 1"):
        return _empty_cypher()

    # --- merge_entities transaction steps ---
    if "RETURN s.name AS s_name, m.name AS m_name" in c:
        s_name, m_name = str(p.get("survivor")), str(p.get("merged"))
        if (tenant, s_name) in state.neo_nodes and (tenant, m_name) in state.neo_nodes:
            return _neo_resp(["s_name", "m_name"], [[s_name, m_name]])
        return _neo_resp(["s_name", "m_name"], [])

    if "MATCH (e:Entity {tenant_id: $tenant_id, name: $name}) RETURN e LIMIT 1" in c:
        target = str(p.get("name") or "")
        return _neo_resp(["e"], [[{"name": target}]]) if (tenant, target) in state.neo_nodes else _neo_resp(["e"], [])

    if "s.name = $new_name" in c:
        old_name, new_name = str(p.get("old_name")), str(p.get("new_name"))
        node = state.neo_nodes.pop((tenant, old_name), None)
        if node is not None:
            if old_name not in node["aliases"]:
                node["aliases"].append(old_name)
            node["name"] = new_name
            state.neo_nodes[(tenant, new_name)] = node
        for e in state.neo_edges:
            if e["tenant"] == tenant:
                if e["src"] == old_name:
                    e["src"] = new_name
                if e["dst"] == old_name:
                    e["dst"] = new_name
        return _empty_cypher()

    if "merge_desc" in c and "SET s." in c:
        s_name, m_name = str(p.get("survivor")), str(p.get("merged"))
        m = state.neo_nodes.get((tenant, m_name))
        s = state.neo_nodes.get((tenant, s_name))
        if m and s:
            for a in list(m["aliases"]) + [m_name]:
                if a != s["name"] and a not in s["aliases"]:
                    s["aliases"].append(a)
            if p.get("merge_desc", True) and m["description"] and m["description"] not in s["description"]:
                s["description"] = f"{s['description']}；{m['description']}" if s["description"] else m["description"]
        return _empty_cypher()

    if "$merged})-[r:RELATES]->(" in c and "MERGE (s)" in c:
        s_name, m_name = str(p.get("survivor")), str(p.get("merged"))
        moved = []
        rest = []
        cnt = 0
        for e in state.neo_edges:
            if e["tenant"] == tenant and e["src"] == m_name and e["dst"] != s_name:
                ne = dict(e)
                ne["src"] = s_name
                moved.append(ne)
                cnt += 1
            else:
                rest.append(e)
        state.neo_edges = rest
        for ne in moved:
            _merge_rel(state, tenant, {"source": ne["src"], "target": ne["dst"], "relation": ne["type"], "description": ne["description"], "confidence": ne["confidence"]}, ne["source"], "general:2.0")
        return _neo_resp(["cnt"], [[cnt]])

    if "]-[r:RELATES]->(m:Entity" in c and "name: $merged" in c and "MERGE (src)" in c:
        s_name, m_name = str(p.get("survivor")), str(p.get("merged"))
        moved = []
        rest = []
        cnt = 0
        for e in state.neo_edges:
            if e["tenant"] == tenant and e["dst"] == m_name and e["src"] != s_name:
                ne = dict(e)
                ne["dst"] = s_name
                moved.append(ne)
                cnt += 1
            else:
                rest.append(e)
        state.neo_edges = rest
        for ne in moved:
            _merge_rel(state, tenant, {"source": ne["src"], "target": ne["dst"], "relation": ne["type"], "description": ne["description"], "confidence": ne["confidence"]}, ne["source"], "general:2.0")
        return _neo_resp(["cnt"], [[cnt]])

    # --- UNWIND upserts ---
    if p.get("entities") is not None and ("UNWIND" in c or "MERGE (e:Entity" in c):
        source = str(p.get("source") or "")
        ont_tag = str(p.get("ont_tag") or "general:2.0")
        for row in p["entities"]:
            _merge_node(state, tenant, row, source, ont_tag)
        return _empty_cypher()

    if p.get("relations") is not None and ("UNWIND" in c or "MERGE (a:Entity" in c):
        source = str(p.get("source") or "")
        ont_tag = str(p.get("ont_tag") or "general:2.0")
        for row in p["relations"]:
            _merge_rel(state, tenant, row, source, ont_tag)
        return _empty_cypher()

    # --- Legacy Graphiti ---
    if p.get("group_id") is not None and ("$group_id" in c):
        gid = str(p.get("group_id") or "")
        if "RELATES_TO" in c:
            rows = []
            for e in state.neo_edges:
                a = state.neo_nodes.get(("", e["src"]))
                b = state.neo_nodes.get(("", e["dst"]))
                if a and b and e.get("group_id") == gid and a.get("group_id") == gid and b.get("group_id") == gid:
                    rel_name = e["type"] or "RELATED_TO"
                    desc = e.get("fact") or e.get("description") or ""
                    rows.append([e["src"], e["dst"], rel_name, desc])
            return _neo_resp(["source", "target", "relation", "description"], rows)
        rows = []
        for n in state.neo_nodes.values():
            if not n.get("tenant") and n.get("group_id") == gid:
                desc = n.get("summary") or n.get("description") or ""
                rows.append([n["name"], n["type"], n.get("labels") or [], desc])
        return _neo_resp(["name", "type", "labels", "description"], rows)

    # --- Deletes ---
    if "DELETE r" in c and "r.source = $source" in c:
        src_tag = str(p.get("source") or "")
        before = len(state.neo_edges)
        state.neo_edges = [e for e in state.neo_edges if not (e["label"] == "RELATES" and (not tenant or e["tenant"] == tenant) and e["source"] == src_tag)]
        return _neo_resp(["deleted_relations"], [[before - len(state.neo_edges)]])

    if "DETACH DELETE m" in c:
        m_name = str(p.get("merged") or "")
        state.neo_nodes.pop((tenant, m_name), None)
        state.neo_edges = [e for e in state.neo_edges if not (e["tenant"] == tenant and (e["src"] == m_name or e["dst"] == m_name))]
        return _empty_cypher()

    if "DETACH DELETE e" in c and "e.source = $source" in c:
        src_tag = str(p.get("source") or "")
        orphan_names = []
        for (t, name), n in list(state.neo_nodes.items()):
            if (not tenant or t == tenant) and n.get("source") == src_tag:
                has_edge = any(e["label"] == "RELATES" and e["tenant"] == t and (e["src"] == name or e["dst"] == name) for e in state.neo_edges)
                if not has_edge:
                    orphan_names.append(name)
        for name in orphan_names:
            state.neo_nodes.pop((tenant, name), None)
        state.neo_edges = [e for e in state.neo_edges if not (e["tenant"] == tenant and (e["src"] in orphan_names or e["dst"] in orphan_names))]
        return _neo_resp(["deleted_entities"], [[len(orphan_names)]])

    if "DETACH DELETE" in c and "$tenant_id" in c:
        cnt = sum(1 for (t, _) in state.neo_nodes if t == tenant)
        for k in [k for k in state.neo_nodes if k[0] == tenant]:
            state.neo_nodes.pop(k, None)
        state.neo_edges = [e for e in state.neo_edges if e["tenant"] != tenant]
        return _neo_resp(["deleted_entities", "cnt"], [[cnt, cnt]])

    # --- Shortest path ---
    if "shortestPath" in c:
        depth_m = re.search(r"\*1\.\.(\d+)", c)
        depth = int(depth_m.group(1)) if depth_m else 4
        sp = _shortest_path(state, tenant, str(p.get("from_name") or ""), str(p.get("to_name") or ""), depth)
        if sp is None:
            return _neo_resp(["nodes", "relations"], [])
        names, rels = sp
        nodes_j = []
        for nm in names:
            n = state.neo_nodes.get((tenant, nm))
            nodes_j.append({"name": nm, "type": (n or {}).get("type") or "Concept"})
        rels_j = [{"type": rt, "relation": rt, "description": d, "desc": d, "confidence": 0.85} for (rt, d) in rels]
        if "AS rels" in c:
            return _neo_resp(["nodes", "rels"], [[nodes_j, rels_j]])
        return _neo_resp(["nodes", "relations"], [[nodes_j, rels_j]])

    # --- Dedup scan ---
    if "count(r) AS rel_count" in c:
        rows = []
        for (t, name), n in state.neo_nodes.items():
            if t != tenant:
                continue
            rc = sum(1 for e in _edges_for(state, tenant) if e["src"] == name or e["dst"] == name)
            rows.append((rc, name, [n["name"], n["type"] or "Concept", n["description"], n["aliases"], rc]))
        rows.sort(key=lambda x: (-x[0], x[1]))
        return _neo_resp(["name", "type", "description", "aliases", "rel_count"], [r[2] for r in rows])

    # --- Ontology audit ---
    if "COALESCE(e.type, 'Unknown') AS type, count(e) AS cnt" in c:
        cnt_map: Counter = Counter()
        for (t, _), n in state.neo_nodes.items():
            if t == tenant:
                cnt_map[n["type"] or "Unknown"] += 1
        return _neo_resp(["type", "cnt"], [[k, v] for k, v in sorted(cnt_map.items())])

    if "COALESCE(r.type, 'Unknown') AS relation" in c:
        rows = []
        for e in _edges_for(state, tenant):
            a = state.neo_nodes[(tenant, e["src"])]
            b = state.neo_nodes[(tenant, e["dst"])]
            rows.append([a["name"], a["type"] or "Unknown", e["type"] or "Unknown", b["name"], b["type"] or "Unknown"])
        return _neo_resp(["source", "source_type", "relation", "target", "target_type"], rows)

    # --- list_sources ---
    if "AS entity_count" in c:
        cnt_map = Counter()
        for (t, _), n in state.neo_nodes.items():
            if t == tenant:
                cnt_map[n.get("source") or "unknown"] += 1
        entries = sorted(cnt_map.items(), key=lambda kv: (-kv[1], kv[0]))
        return _neo_resp(["source", "entity_count"], [[s, c] for s, c in entries])

    # --- get_graph_data ---
    if "AS degree" in c:
        limit = max(1, min(int(p.get("limit") or 120), 500))
        sf = str(p.get("source") or "")
        tf = str(p.get("entity_type") or "")
        items = []
        for (t, name), n in state.neo_nodes.items():
            if t != tenant:
                continue
            if sf and n.get("source") != sf and sf not in (n.get("sources") or []):
                continue
            if tf and n.get("type") != tf:
                continue
            deg = sum(1 for e in _edges_for(state, t) if e["src"] == name or e["dst"] == name)
            items.append((deg, name, n))
        items.sort(key=lambda x: (-x[0], x[1]))
        rows = [[n["name"], n["type"] or "Concept", n["description"], n["aliases"], n["attributes_json"], n.get("source") or "", deg] for deg, _, n in items[:limit]]
        return _neo_resp(["name", "type", "description", "aliases", "attributes_json", "source", "degree"], rows)

    if "a.name IN $names" in c:
        names = set(p.get("names") or [])
        edge_limit = int(p.get("edge_limit") or 960)
        rows = [[e["src"], e["dst"], e["type"], e["description"], e["confidence"]] for e in _edges_for(state, tenant) if e["src"] in names and e["dst"] in names][:edge_limit]
        return _neo_resp(["source", "target", "relation", "description", "confidence"], rows)

    # --- neighbors ---
    if "center" in c and "RELATES*" in c and p.get("name") is not None:
        name = str(p["name"])
        depth_m = re.search(r"\*1\.\.(\d+)", c)
        depth = min(4, max(1, int(depth_m.group(1)) if depth_m else 1))
        center = state.neo_nodes.get((tenant, name))
        if center is None:
            return _neo_resp(["source"], [])
        scope = set(_bfs_scope(state, tenant, name, depth))
        scoped_edges = [e for e in _edges_for(state, tenant) if e["src"] in scope and e["dst"] in scope]
        if "UNWIND scope" in c:
            rows = []
            for e in scoped_edges:
                st = state.neo_nodes[(tenant, e["src"])]["type"] or "Concept"
                tt = state.neo_nodes[(tenant, e["dst"])]["type"] or "Concept"
                rows.append([e["src"], st, e["type"], e["description"], e["confidence"], e["dst"], tt])
            return _neo_resp(["source", "source_type", "relation", "description", "confidence", "target", "target_type"], rows)
        if not scoped_edges:
            return _neo_resp(
                ["source", "source_type", "relation", "description", "confidence", "target", "target_type", "center_name", "center_type", "center_desc", "center_aliases"],
                [[None, None, None, None, None, None, None, center["name"], center["type"], center["description"], center["aliases"]]],
            )
        rows = []
        for e in scoped_edges:
            st = state.neo_nodes[(tenant, e["src"])]["type"] or "Concept"
            tt = state.neo_nodes[(tenant, e["dst"])]["type"] or "Concept"
            rows.append([e["src"], st, e["type"], e["description"], e["confidence"], e["dst"], tt, center["name"], center["type"], center["description"], center["aliases"]])
        return _neo_resp(["source", "source_type", "relation", "description", "confidence", "target", "target_type", "center_name", "center_type", "center_desc", "center_aliases"], rows)

    # --- relations (in/out or UNION ALL) ---
    if p.get("name") is not None and "RELATES" in c and "RETURN" in c and "name: $name" in c and "degree" not in c and "center" not in c:
        name = str(p["name"])
        desc_key = "rel_desc" if "AS rel_desc" in c else "description"
        cols = ["source", "relation", "target", desc_key, "confidence"]
        want_tt = "AS target_type" in c and "AS source_type" not in c
        want_st = "AS source_type" in c and "AS target_type" not in c
        if want_tt:
            cols.append("target_type")
        if want_st:
            cols.append("source_type")
        is_in_only = ("(other:Entity)-[r:RELATES]->(e" in c or "]->(e:Entity {name: $name})" in c or "]->(e:Entity {tenant_id: $tenant_id, name: $name})" in c) and "UNION ALL" not in c
        is_out_only = not is_in_only and ("(e:Entity {name: $name})-[r:RELATES]->" in c or "name: $name})-[r:RELATES]->" in c)
        rows = []
        for e in _edges_for(state, tenant):
            keep = (e["dst"] == name) if is_in_only else ((e["src"] == name) if is_out_only else (e["src"] == name or e["dst"] == name))
            if keep:
                r = [e["src"], e["type"], e["dst"], e["description"], e["confidence"]]
                if want_tt:
                    r.append(state.neo_nodes[(tenant, e["dst"])]["type"] or "Concept")
                if want_st:
                    r.append(state.neo_nodes[(tenant, e["src"])]["type"] or "Concept")
                rows.append(r)
        return _neo_resp(cols, rows)

    # --- stats ---
    if "count(e) AS cnt" in c and "COALESCE" not in c:
        cnt = sum(1 for (t, _) in state.neo_nodes if t == tenant)
        return _neo_resp(["cnt"], [[cnt]])
    if "count(r) AS cnt" in c and "rel_count" not in c:
        cnt = len(_edges_for(state, tenant))
        return _neo_resp(["cnt"], [[cnt]])
    if "count(*) AS cnt" in c:
        cnt_map = Counter()
        for (t, _), n in state.neo_nodes.items():
            if t == tenant:
                cnt_map[n["type"] or "Concept"] += 1
        return _neo_resp(["type", "cnt"], [[k, v] for k, v in sorted(cnt_map.items(), key=lambda kv: -kv[1])])

    # --- search ---
    if p.get("keyword") is not None and "RETURN" in c:
        kw = str(p["keyword"]).lower()
        limit = max(1, min(int(p.get("limit") or 20), 200))
        matched = []
        for (t, _), n in sorted(state.neo_nodes.items(), key=lambda kv: kv[0][1]):
            if t != tenant:
                continue
            if kw in n["name"].lower() or kw in n["description"].lower() or any(kw in a.lower() for a in n["aliases"]):
                matched.append(n)
        rows = [[n["name"], n["type"] or "Concept", n["description"], n["aliases"], n["attributes_json"]] for n in matched[:limit]]
        return _neo_resp(["name", "type", "description", "aliases", "attributes_json"], rows)

    return _empty_cypher()


