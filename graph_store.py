"""Transactional, tenant-scoped Neo4j writes with source-level evidence.

Legacy display properties are projections. Each assertion keeps its source,
chunk and original entity identity, so removing one document can recompute
the projection without deleting a fact still supported by another document.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone


class EvidenceConflict(ValueError):
    """An ambiguous legacy record or stale undo must not be destructively guessed."""


class AutomaticMergeBlocked(EvidenceConflict):
    """A candidate needs human review even if a model endorsed the match."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _unique(values):
    return list(dict.fromkeys(x for x in values if x))


def _sources(props):
    return _unique([props.get("source"), *(props.get("sources") or [])])


def _evidence(props, *, edge=False):
    if not props:
        return []
    if "evidence_json" in props:
        rows = json.loads(props["evidence_json"])
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) and r.get("source") for r in rows):
            raise EvidenceConflict("Invalid evidence. Restore the source data before editing.")
        return rows

    # Earlier records have no source-specific attribution. Do not infer that
    # every shared endpoint also supports an edge from a different document.
    sources = _sources(props) or ["unknown"]
    rows = []
    for source in sources:
        row = {"source": source, "chunk": -1, "description": props.get("description", ""),
               "ontology": props.get("ontology", ""), "legacy": True}
        if edge:
            row["confidence"] = props.get("confidence", 0.85)
        else:
            row.update(name=props["name"], type=props.get("type", "Concept"),
                       aliases=props.get("aliases") or [], attributes=json.loads(props.get("attributes_json") or "{}"))
        rows.append(row)
    return rows


def _combine(rows, additions):
    # Retry of a chunk replaces the same assertion. Keep both originals when
    # otherwise identical edges are joined by a merge.
    def key(row):
        return row["source"], row["chunk"], row.get("name"), row.get("origin")

    merged = {key(row): row for row in rows}
    for row in additions:
        if not row.get("legacy"):
            merged = {k: v for k, v in merged.items()
                      if not (v.get("legacy") and v["source"] == row["source"]
                              and v.get("name") == row.get("name")
                              and v.get("origin") in (None, row.get("origin")))}
        merged[key(row)] = row
    return list(merged.values())


def _projection(rows, *, name=None):
    sources = _unique(r["source"] for r in rows)
    output = {"sources": sources, "source": sources[0], "evidence_json": _json(rows),
              "ontology": next((r["ontology"] for r in rows if r.get("ontology")), "")}
    descriptions = _unique(r.get("description") for r in rows if not r.get("hide_description"))
    output["description"] = "。".join(descriptions)
    if name is None:
        output["confidence"] = max(float(r["confidence"]) for r in rows)
    else:
        output["type"] = next((r["type"] for r in rows if r.get("type") and not r.get("implicit")), "Concept")
        output["aliases"] = _unique(
            a for r in rows for a in [r.get("name"), *r.get("aliases", [])] if a != name
        )
        values = {}
        for row in rows:
            for k, v in row.get("attributes", {}).items():
                if v not in values.setdefault(k, []):
                    values[k].append(v)
        output["attributes_json"] = _json({k: vs[0] if len(vs) == 1 else vs for k, vs in values.items()})
    return output


def public_evidence(item, source, *, edge=False):
    """A source filter also scopes displayed attributes and confidence to the selected evidence."""
    evidence = item.pop("evidence_json", None)
    if not evidence:
        return item
    rows = _evidence({"evidence_json": evidence}, edge=edge)
    if source:
        rows = [row for row in rows if row["source"] == source]
        if not rows:
            raise EvidenceConflict("The source attribution is inconsistent.")
        view = _projection(rows, name=None if edge else item["name"])
        item.update(sources=view["sources"], description=view["description"])
        if edge:
            item["confidence"] = view["confidence"]
        else:
            item.update(source=source, aliases=view["aliases"], type=view["type"],
                        attributes=json.loads(view["attributes_json"]))
    item["evidence"] = [{k: row.get(k) for k in ("source", "chunk", "version", "ontology")} for row in rows]
    return item


def revision(driver, tenant_id):
    """The revision is committed atomically with each graph change, across processes."""
    with driver.session() as session:
        row = session.run(
            "MATCH (g:ByragGraph {tenant_id:$t}) RETURN g.version AS version", t=tenant_id,
        ).single(strict=False)
        return row["version"] if row and row["version"] else "initial"


def _lock(tx, tenant, *, invalidate_undo=True, expected_revision=None):
    if not tenant:
        raise ValueError("A graph mutation requires a tenant.")
    # Direct property dependency takes the Neo4j write lock before reading.
    state = tx.run("""
        MERGE (g:ByragGraph {tenant_id:$t})
        SET g.generation = coalesce(g.generation, 0) + 1
        WITH g, coalesce(g.version, 'initial') AS previous
        SET g.version = randomUUID()
        RETURN g.undo AS undo, previous
        """, t=tenant).single(strict=True)
    if expected_revision is not None and state["previous"] != expected_revision:
        raise EvidenceConflict("图谱已变化，本次未写入。请重新预览并审核。")
    if invalidate_undo and state["undo"]:
        tx.run("MATCH (g:ByragGraph {tenant_id:$t}) REMOVE g.undo", t=tenant).consume()
    return [] if invalidate_undo else (state["undo"] or [])


def _nodes(tx, tenant, names):
    return {row["p"]["name"]: row["p"] for row in tx.run("""
        UNWIND $names AS name
        MATCH (e:Entity {tenant_id:$t, name:name}) RETURN properties(e) AS p
        """, t=tenant, names=list(names))}


def _save(tx, tenant, nodes, edges):
    if nodes:
        tx.run("""
            UNWIND $rows AS row
            MERGE (e:Entity {tenant_id:$t, name:row.name})
            ON CREATE SET e.created_at=datetime()
            SET e += row.props
            """, t=tenant, rows=[{"name": k, "props": v} for k, v in nodes.items()]).consume()
    if edges:
        saved = tx.run("""
            UNWIND $rows AS row
            MATCH (a:Entity {tenant_id:$t, name:row.a}), (b:Entity {tenant_id:$t, name:row.b})
            MERGE (a)-[r:RELATES {tenant_id:$t, type:row.kind}]->(b)
            ON CREATE SET r.created_at=datetime()
            SET r += row.props
            RETURN count(r) AS n
            """, t=tenant, rows=[{"a": a, "b": b, "kind": k, "props": v}
                                  for (a, b, k), v in edges.items()]).single(strict=True)
        if saved["n"] != len(edges):
            raise EvidenceConflict("Inconsistent graph endpoints. No changes were applied.")


def write_chunk(driver, tenant, source, result, ontology):
    chunk = result.chunk_index
    facts = {e.name: {"source": source, "chunk": chunk, "ontology": ontology, "name": e.name,
                      "type": e.type, "description": e.description, "attributes": e.attributes,
                      "aliases": e.aliases} for e in result.entities}
    assertions = {}
    for rel in result.relations:
        for name in (rel.source, rel.target):
            facts.setdefault(name, {"name": name, "source": source, "chunk": chunk,
                                    "implicit": True, "ontology": ontology})
        k = (rel.source, rel.target, rel.relation)
        assertions[k] = {"source": source, "chunk": chunk, "description": rel.description,
                         "confidence": rel.confidence, "origin": _json(k), "ontology": ontology}

    for fact in (*facts.values(), *assertions.values()):
        fact["version"] = result.source_version

    def apply(tx):
        _lock(tx, tenant)
        old_nodes = _nodes(tx, tenant, facts)
        nodes = {name: _projection(_combine(_evidence(old_nodes.get(name)), [row]), name=name)
                 for name, row in facts.items()}
        edges = {}
        if assertions:
            existing = tx.run("""
                UNWIND $keys AS k
                MATCH (a:Entity {tenant_id:$t, name:k.a})-[r:RELATES {type:k.kind}]->(b:Entity {tenant_id:$t, name:k.b})
                RETURN k.a AS a, k.b AS b, k.kind AS kind, properties(r) AS p
                """, t=tenant, keys=[dict(a=a, b=b, kind=k) for a, b, k in assertions])
            previous = {(r["a"], r["b"], r["kind"]): r["p"] for r in existing}
            for key, fact in assertions.items():
                old = _evidence(previous.get(key), edge=True)
                edges[key] = _projection(_combine(old, [fact]))
        _save(tx, tenant, nodes, edges)
        return len(result.entities), len(result.relations)

    with driver.session() as session:
        return session.execute_write(apply)


def _incident(tx, tenant, names):
    return {(row["a"], row["b"], row["p"]["type"]): row["p"] for row in tx.run("""
        UNWIND $names AS name
        MATCH (e:Entity {tenant_id:$t, name:name})-[r:RELATES]-(o:Entity {tenant_id:$t})
        WITH DISTINCT r
        RETURN startNode(r).name AS a, endNode(r).name AS b, properties(r) AS p
        """, t=tenant, names=list(names))}


def remove_source(driver, tenant, source):
    def apply(tx):
        _lock(tx, tenant)
        actual = {row["p"]["name"]: row["p"] for row in tx.run("""
            MATCH (e:Entity {tenant_id:$t})
            WHERE e.source=$s OR $s IN coalesce(e.sources, [])
            RETURN properties(e) AS p
            """, t=tenant, s=source)}
        old_edges = tx.run("""
            MATCH (a:Entity {tenant_id:$t})-[r:RELATES]->(b:Entity {tenant_id:$t})
            WHERE r.source=$s OR $s IN coalesce(r.sources, [])
            RETURN a.name AS a, b.name AS b, properties(r) AS p, elementId(r) AS rid,
                   coalesce(a.sources,[a.source]) AS left, coalesce(b.sources,[b.source]) AS right
            """, t=tenant, s=source)
        updates, edges, remove_edges, remove_nodes = {}, {}, [], []
        for rec in old_edges:
            current = _evidence(rec["p"], edge=True)
            retained = [r for r in current if r["source"] != source]
            if retained:
                edges[rec["a"], rec["b"], rec["p"]["type"]] = _projection(retained)
            elif any(r.get("legacy") for r in current) and (set(rec["left"]) & set(rec["right"])) - {source, None}:
                raise EvidenceConflict("旧关系缺少多来源记录。请先用原文重新抽取相关文档，再按来源删除。")
            else:
                remove_edges.append(rec["rid"])
        for name, props in actual.items():
            retained = [r for r in _evidence(props) if r["source"] != source]
            if retained:
                updates[name] = _projection(retained, name=name)
            else:
                remove_nodes.append(name)
        _save(tx, tenant, updates, edges)
        deleted = tx.run("""
            UNWIND $ids AS id
            MATCH ()-[r:RELATES]->() WHERE elementId(r)=id
            DELETE r RETURN count(*) AS n
            """, ids=remove_edges).single(strict=True)["n"]
        orphaned = tx.run("""
            UNWIND $names AS name
            MATCH (e:Entity {tenant_id:$t, name:name})
            WHERE NOT EXISTS { MATCH (e)--() }
            DELETE e RETURN count(*) AS n
            """, t=tenant, names=remove_nodes).single(strict=True)["n"]
        if orphaned != len(remove_nodes):
            raise EvidenceConflict("存在缺失来源的旧关系。请先重新抽取相关文档。")
        return {"source": source, "deleted_entities": orphaned, "deleted_relations": deleted}

    with driver.session() as session:
        return session.execute_write(apply)


def clear_graph(driver, tenant):
    def apply(tx):
        _lock(tx, tenant)
        tx.run("MATCH (g:ByragGraph {tenant_id:$t}) REMOVE g.merge_audit", t=tenant).consume()
        return tx.run("""
            MATCH (e:Entity {tenant_id:$t}) DETACH DELETE e RETURN count(*) AS n
            """, t=tenant).single(strict=True)["n"]
    with driver.session() as session:
        return {"tenant_id": tenant, "deleted_entities": session.execute_write(apply)}


def _dismiss_tx(tx, tenant, left, right):
    old = _nodes(tx, tenant, [left, right])
    if len(old) != 2:
        raise EvidenceConflict("请重新核对两个独立实体，别名未修改。")
    updates = {}
    for name, props in old.items():
        reject = right if name == left else left
        if reject not in (props.get("aliases") or []):
            continue
        rows = _evidence(props)
        for r in rows:
            r["aliases"] = [a for a in r.get("aliases", []) if a != reject]
            if r.get("name") == reject:
                r["name"] = name
        updates[name] = _projection(rows, name=name)
    if not updates:
        raise EvidenceConflict("两实体没有相互引用的别名，请重新预览。")
    _save(tx, tenant, updates, {})


def dismiss_alias(driver, tenant, left, right, actor_id=None):
    def apply(tx):
        _lock(tx, tenant)
        _dismiss_tx(tx, tenant, left, right)
        _merge_audit(tx, tenant, "dismiss", actor_id, None, [left, right])
        return True

    with driver.session() as session:
        return session.execute_write(apply)


def _remove_nodes(tx, tenant, names):
    # Never detach unrelated relationship types. Neo4j will roll back the
    # transaction if a node cannot safely be removed.
    tx.run("""
        MATCH (e:Entity {tenant_id:$t})-[r:RELATES]-(o:Entity {tenant_id:$t})
        WHERE e.name IN $names WITH DISTINCT r DELETE r
        """, t=tenant, names=names).consume()
    tx.run("MATCH (e:Entity {tenant_id:$t}) WHERE e.name IN $names DELETE e",
           t=tenant, names=names).consume()


def _archive(props):
    props = dict(props)
    if "created_at" in props and hasattr(props["created_at"], "iso_format"):
        props["created_at"] = {"datetime": props["created_at"].iso_format()}
    return props


def _restore(props):
    if isinstance(props.get("created_at"), dict):
        from neo4j.time import DateTime
        props["created_at"] = DateTime.from_iso_format(props["created_at"]["datetime"])
    return props


def _merge_audit(tx, tenant, action, actor_id, undo_id, names):
    # Keep a small transaction-local history separate from full undo snapshots.
    entry = _json({"at": datetime.now(timezone.utc).isoformat(), "action": action,
                   "actor_id": actor_id, "id": undo_id, "names": names})
    tx.run("""
        MATCH (g:ByragGraph {tenant_id:$t})
        SET g.merge_audit = (coalesce(g.merge_audit, []) + [$entry])[-200..]
        """, t=tenant, entry=entry).consume()


def _merge_tx(tx, tenant, keep, drop, history, combine_description=True, new_name=None,
              preview=False, automatic=False, actor_id=None):
    final = (new_name or "").strip() or keep
    if not tenant or not keep or not drop or keep == drop:
        raise ValueError("Select two distinct entities.")

    nodes = _nodes(tx, tenant, set((keep, drop, final)))
    if keep not in nodes or drop not in nodes:
        return {"success": False, "message": "未找到指定实体。"}
    if final not in (keep, drop) and final in nodes:
        raise ValueError("合并后的名称已被其他实体使用。")

    edges = _incident(tx, tenant, [keep, drop])
    if automatic:
        # Recheck under the tenant lock. Candidates can go stale during model calls.
        if any({left, right} == {keep, drop} for left, right, kind in edges):
            raise AutomaticMergeBlocked("两实体之间存在直接关系，请人工复核。")
        if all(sum(name in key[:2] for key in edges) >= 15 for name in (keep, drop)):
            raise AutomaticMergeBlocked("两个实体各自都有较多关系，请人工复核。")
        if nodes[keep].get("type") != nodes[drop].get("type"):
            raise AutomaticMergeBlocked("实体类型不同，请人工复核。")
    rows = _evidence(nodes[keep])
    removed = _evidence(nodes[drop])
    if not combine_description:
        for row in removed:
            row["hide_description"] = True
    rows = _combine(rows, removed)
    attrs = _projection(rows, name=final)
    attrs["aliases"] = _unique(attrs["aliases"] + [n for n in (keep, drop) if n != final])
    merged = {}
    moved = collapsed = 0
    for (a, b, kind), props in edges.items():
        source = final if a in (keep, drop) else a
        target = final if b in (keep, drop) else b
        if source == target and a != b:
            collapsed += 1
            continue
        moved += int(drop in (a, b))
        k = (source, target, kind)
        evidence = _evidence(props, edge=True)
        for row in evidence:
            row.setdefault("origin", _json([a, b, kind]))
        merged[k] = _combine(merged.get(k, []), evidence)
    conflicts = {k: v for k, v in json.loads(attrs["attributes_json"]).items() if isinstance(v, list)}
    result = {
        "success": True, "surviving_name": final, "merged_name": drop,
        "relationships_migrated": moved, "internal_edges": collapsed,
        "attribute_conflicts": conflicts, "sources": attrs["sources"],
        "preview": preview,
        "message": f"合并「{drop}」到「{final}」，迁移 {moved} 条关系，保留 {len(conflicts)} 组属性冲突。",
    }
    if preview:
        return result

    undo_id = uuid.uuid4().hex
    archive = _json({
        "id": undo_id, "final": final,
        "nodes": {name: _archive(p) for name, p in nodes.items()},
        "edges": [[a, b, kind, _archive(p)] for (a, b, kind), p in edges.items()],
    })
    _remove_nodes(tx, tenant, [drop])
    if final != keep:
        tx.run("MATCH (e:Entity {tenant_id:$t, name:$old}) SET e.name=$new",
               t=tenant, old=keep, new=final).consume()
    _save(tx, tenant, {final: attrs}, {k: _projection(rs) for k, rs in merged.items()})
    history[:] = [*history[-19:], archive]
    tx.run("MATCH (g:ByragGraph {tenant_id:$t}) SET g.undo=$history",
           t=tenant, history=history).consume()
    _merge_audit(tx, tenant, "auto" if automatic else "manual", actor_id, undo_id, [keep, drop, final])
    result["undo_id"] = undo_id
    return result


def merge(driver, tenant, keep, drop, combine_description=True, new_name=None, preview=False,
          *, automatic=False, actor_id=None):
    def plan(tx):
        history = [] if preview else _lock(tx, tenant, invalidate_undo=False)
        return _merge_tx(tx, tenant, keep, drop, history, combine_description, new_name, preview,
                         automatic=automatic, actor_id=actor_id)

    with driver.session() as session:
        return session.execute_read(plan) if preview else session.execute_write(plan)


def apply_reviewed(driver, tenant, actor_id, revision_id, actions):
    """Apply one reviewed selection atomically, retaining reverse merge order for undo."""
    if not revision_id or not 1 <= len(actions) <= 20:
        raise EvidenceConflict("请选择本次预览中的 1 到 20 项。")
    merges = [(a["keep"], a["drop"]) for a in actions if a["action"] == "merge"]
    dismissals = [(a["keep"], a["drop"]) for a in actions if a["action"] == "dismiss"]
    removed = {drop for keep, drop in merges}
    if (len(merges) + len(dismissals) != len(actions) or len(removed) != len(merges)
            or removed.intersection(keep for keep, drop in merges)
            or any(removed.intersection(pair) for pair in dismissals)):
        raise EvidenceConflict("选中项有冲突。请取消重复、连锁或涉及被移除实体的操作。")

    def apply(tx):
        history = _lock(tx, tenant, invalidate_undo=bool(dismissals), expected_revision=revision_id)
        for left, right in dismissals:
            _dismiss_tx(tx, tenant, left, right)
            _merge_audit(tx, tenant, "dismiss", actor_id, None, [left, right])
        results = []
        for keep, drop in merges:
            result = _merge_tx(tx, tenant, keep, drop, history, automatic=True, actor_id=actor_id)
            if not result["success"]:
                raise EvidenceConflict("候选实体已变化，请重新预览。")
            results.append(result)
        return {"success": True, "merged_count": len(merges), "cleaned_aliases_count": len(dismissals),
                "undo_id": results[-1]["undo_id"] if results else None}

    with driver.session() as session:
        return session.execute_write(apply)


def undo_merge(driver, tenant, undo_id, *, actor_id=None):
    def apply(tx):
        history = _lock(tx, tenant, invalidate_undo=False)
        item = json.loads(history[-1]) if history else None
        if not item or item["id"] != undo_id:
            raise EvidenceConflict("只能按倒序撤销当前图谱中连续执行的合并。")
        _remove_nodes(tx, tenant, [item["final"]])
        nodes = {name: _restore(p) for name, p in item["nodes"].items()}
        edges = {(a, b, k): _restore(p) for a, b, k, p in item["edges"]}
        _save(tx, tenant, nodes, edges)
        tx.run("MATCH (g:ByragGraph {tenant_id:$t}) SET g.undo=$history",
               t=tenant, history=history[:-1]).consume()
        _merge_audit(tx, tenant, "undo", actor_id, undo_id, list(nodes))
        return {"success": True, "restored": list(nodes),
                "undo_id": json.loads(history[-2])["id"] if len(history) > 1 else None}

    with driver.session() as session:
        return session.execute_write(apply)
