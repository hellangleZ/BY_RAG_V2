"""Real graph tests only use a random tenant on an explicitly configured test server."""
import os
import uuid

import pytest

import graph_store
from graph_builder import Entity, ExtractionResult, GraphBuilder, GraphQuerier, Relation


@pytest.fixture
def graph(monkeypatch):
    uri = os.getenv("BYRAG_TEST_NEO4J_URI")
    if not uri:
        pytest.skip("Requires an isolated test Neo4j")
    tenant = "test_" + uuid.uuid4().hex
    pwd = os.environ["BYRAG_TEST_NEO4J_PASSWORD"]
    args = (uri, "neo4j", pwd)
    monkeypatch.setenv("NEO4J_URI", uri)
    monkeypatch.setenv("NEO4J_PASSWORD", pwd)
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    builder, q = GraphBuilder(*args), GraphQuerier(*args, tenant_id=tenant)

    def write(source, person="Alice", confidence=0.66, role="author", reverse=False, relation=True):
        left, right = (person, "Acme") if not reverse else ("Acme", person)
        result = ExtractionResult(
            entities=[Entity(person, "Person", aliases=[source + " alias"],
                             attributes={"role": role, source: "present"}), Entity("Acme", "Organization")],
            relations=[Relation(left, right, "BELONGS_TO", source, confidence)] if relation else [],
        )
        return builder._write_to_neo4j(result, source, tenant)

    try:
        yield q, write, tenant
    finally:
        with q._get_driver().session() as session:
            session.run("MATCH (e:Entity {tenant_id:$t}) DETACH DELETE e", t=tenant).consume()
            session.run("MATCH (g:ByragGraph {tenant_id:$t}) DELETE g", t=tenant).consume()


@pytest.mark.parametrize("first", ["A", "B"])
def test_independent_sources_delete_both_orders(graph, first):
    q, write, t = graph
    write("A")
    write("B", confidence=0.98, role="editor")
    write("B", confidence=0.98, role="editor")
    assert {r["source"] for r in q.list_sources()} == {"A", "B"}
    assert q.get_graph_data()["edge_count"] == 1
    filtered = q.get_graph_data(source="A")
    assert filtered["relations"][0]["confidence"] == 0.66
    person = next(e for e in filtered["entities"] if e["name"] == "Alice")
    assert person["attributes"]["role"] == "author" and "B" not in person["attributes"]
    assert person["evidence"][0]["source"] == "A"
    before = q.revision(t)
    other = "B" if first == "A" else "A"
    assert q.delete_source(first)["deleted_entities"] == 0
    assert q.revision(t) != before
    assert q.get_graph_data(source=first)["node_count"] == 0
    data = q.get_graph_data(source=other)
    assert (data["node_count"], data["edge_count"]) == (2, 1)
    assert data["relations"][0]["confidence"] == (0.98 if other == "B" else 0.66)
    person = next(e for e in data["entities"] if e["name"] == "Alice")
    assert first not in person["attributes"]
    assert person["aliases"] == [other + " alias"]
    assert q.delete_source(other)["deleted_entities"] == 2
    assert not q.list_sources()


def test_source_filter_and_reverse_path(graph):
    q, write, t = graph
    write("A")
    write("B", relation=False)
    path = q.find_path("Acme", "Alice").paths[0]
    assert path["relations"][0]["source"] == "Alice"
    assert path["relations"][0]["target"] == "Acme"
    assert path["relations"][0]["direction"] == "reverse"
    assert q.find_path("Alice", "Acme").paths[0]["relations"][0]["direction"] == "forward"
    assert q.get_graph_data(source="B")["edge_count"] == 0
    assert q.delete_source("A")["deleted_relations"] == 1
    assert q.get_stats(t)["total_entities"] == 2


def test_preview_merge_evidence_and_undo(graph):
    q, write, t = graph
    write("A", "Keep")
    write("B", "Alias", confidence=0.98, role="editor")
    write("C", "Alias", reverse=True)
    version = q.revision(t)
    preview = q.merge_entities("Keep", "Alias", t, preview=True)
    assert q.revision(t) == version
    assert set(preview["attribute_conflicts"]["role"]) == {"author", "editor"}
    result = q.merge_entities("Keep", "Alias", t, new_name="Survivor")
    assert result["success"] and result["relationships_migrated"] == 2
    data = q.get_graph_data()
    assert (data["node_count"], data["edge_count"]) == (2, 2)
    node = next(e for e in data["entities"] if e["name"] == "Survivor")
    assert {"Keep", "Alias"}.issubset(node["aliases"])
    assert {"A", "B", "C"}.issubset(node["attributes"])
    merged = next(r for r in data["relations"] if r["source"] == "Survivor")
    assert set(merged["sources"]) == {"A", "B"}
    assert merged["confidence"] == 0.98
    with pytest.raises(graph_store.EvidenceConflict):
        q.undo_merge(t, "stale")
    assert q.undo_merge(t, result["undo_id"])["success"]
    data = q.get_graph_data()
    assert (data["node_count"], data["edge_count"]) == (3, 3)
    assert {e["name"] for e in data["entities"]} == {"Acme", "Keep", "Alias"}
    assert q.delete_source("A")["deleted_relations"] == 1
    with pytest.raises(graph_store.EvidenceConflict):
        q.undo_merge(t, result["undo_id"])


def test_old_ambiguous_relationship_is_preserved(graph):
    q, write, t = graph
    write("A")
    write("B")
    with q._get_driver().session() as s:
        s.run("""MATCH (:Entity {tenant_id:$t})-[r:RELATES]->()
                 REMOVE r.sources,r.evidence_json SET r.source='A'""", t=t).consume()
    before = q.revision(t)
    with pytest.raises(graph_store.EvidenceConflict):
        q.delete_source("A")
    assert q.revision(t) == before
    assert q.get_graph_data()["edge_count"] == 1


def test_strict_missing_and_ambiguous_endpoints():
    from ontology import get_preset_ontology
    ont = get_preset_ontology("general")
    ont.strict_mode = True
    _, relations, _ = ont.validate_and_normalize([
        {"name": "Rejected", "type": "MadeUpType"},
        {"name": "Acme", "type": "Organization"},
        {"name": "Alice", "type": "Person", "aliases": ["someone", "Bob"]},
        {"name": "Bob", "type": "Person", "aliases": ["someone"]},
    ], [{"source": name, "target": "Acme", "relation": "BELONGS_TO"}
        for name in ("Rejected", "someone", "Bob", "absent")])
    assert [r["source"] for r in relations] == ["Bob"]


def test_graph_cache_changes_after_writes_and_clearing(graph, monkeypatch):
    import core_logic as core
    import answer_generator
    q, write, tenant = graph

    def prepare(**kwargs):
        context = core._get_graph_context("Alice", tenant)
        return {"related_documents": [{"text": "base"}], "related_questions": [],
                "graph_context": context, "graph_summary": context.get("summary"),
                "routing_decision": None, "effective_graph": True}

    monkeypatch.setattr(core, "_prepare_retrieval_and_graph", prepare)
    monkeypatch.setattr(answer_generator, "generate_final_answer", lambda ctx, text, graph_context=None: graph_context or "plain")

    def ask():
        return core.query_documents(tenant, "Alice", {"model_type": "local"}, use_graph=True)

    assert ask()["answer"] == "plain"
    assert ask()["cache_hit"]
    write("A")
    assert "BELONGS_TO" in ask()["answer"]
    assert ask()["cache_hit"]
    q.clear_tenant_graph(tenant)
    assert ask()["answer"] == "plain"


def test_chinese_mention_and_alias_search(graph):
    import core_logic as core

    q, write, t = graph
    for text in ("上海在哪里？", "上海", "中国"):
        assert text[:2] in core._extract_keywords(text)
    write("中国", "上海")
    result = q.context_for_query("张三到上海工作吗？", [], t)
    assert result.entities[0]["name"] == "上海"
    assert len(result.relations) == 1
    assert q.context_for_query("中国 alias", [], t).entities[0]["name"] == "上海"
    assert not q.context_for_query("上海", ["上海"], "another_tenant").entities


def test_frequent_characters_keep_exact_matches():
    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def session(self):
            return self

        def run(self, *args, **kwargs):
            names = ["上海", "上 海", "沪上"] + ["上海沪" + str(n) for n in range(251)]
            return [dict(name=n, type="Place", description="", aliases=["上海"] if n=="沪上" else [],
                         rel_count=1) for n in names]

    q = GraphQuerier(tenant_id="local")
    q._driver = Session()
    pairs = q.scan_duplicate_entities(min_similarity=0.95)
    assert any(p["match_type"] == "exact" for p in pairs)
    assert any(p["match_type"] == "alias" for p in pairs)


def test_relation_evidence_survives_higher_confidence_distractions(graph):
    q, _, tenant = graph
    entities = [
        Entity("小岚", "Character", aliases=["林小岚"]), Entity("小东", "Character"),
        Entity("老江", "Character"), Entity("无关人物", "Character", aliases=["他爸"]),
    ]
    rels = [
        Relation("小东", "小岚", "SPOUSE_OR_LOVER", "两人结婚", .70),
        Relation("小东", "老江", "FAMILY_OF", "小东是老江的儿子", .68),
        Relation("老江", "小岚", "FAMILY_OF", "小岚是老江的儿媳", .63),
    ] + [Relation("小东", f"活动{i}", "PARTICIPATED_IN", "其他活动", .99) for i in range(42)]
    graph_store.write_chunk(q._get_driver(), tenant, "book", ExtractionResult(entities=entities, relations=rels), "demo")
    context = q.context_for_query("林小岚和小东他爸是什么关系？", ["林小岚", "小东他爸"], tenant)
    assert {e["name"] for e in context.entities} == {"小东", "小岚"}
    assert {r["description"] for r in context.relations[:3]} == {"两人结婚", "小东是老江的儿子", "小岚是老江的儿媳"}
    assert len(context.relations) == 15


def test_automatic_merge_respects_graph_evidence_and_records_who_acted(graph):
    import json
    q, write, tenant = graph
    write("book")
    driver = q._get_driver()
    before = q.revision(tenant)
    with pytest.raises(graph_store.AutomaticMergeBlocked):
        q.merge_entities("Alice", "Acme", tenant, automatic=True, actor_id=7)
    assert q.revision(tenant) == before
    write("alias", "Ally")
    result = q.merge_entities("Alice", "Ally", tenant, automatic=True, actor_id=7)
    assert result["success"]
    q.undo_merge(tenant, result["undo_id"], actor_id=8)
    q.merge_entities("Ally", "Alice", tenant, actor_id=8)
    with driver.session() as session:
        items = session.run("MATCH (g:ByragGraph {tenant_id:$t}) RETURN g.merge_audit AS entries",
                            t=tenant).single()["entries"]
        assert [(json.loads(entry)["action"], json.loads(entry)["actor_id"]) for entry in items] == [
            ("auto", 7), ("undo", 8), ("manual", 8)
        ]


def test_confident_alias_decision_cannot_automatically_merge_two_hubs(monkeypatch):
    q = GraphQuerier()
    pair = {
        "entity1": {"name": "甲一", "type": "Person", "rel_count": 65},
        "entity2": {"name": "甲二", "type": "Person", "rel_count": 28, "aliases": ["甲一"]},
        "match_type": "alias", "similarity_score": .98,
    }
    monkeypatch.setattr(q, "scan_duplicate_entities", lambda **kw: [pair])
    monkeypatch.setattr(q, "confirm_duplicates_batch_with_llm",
                        lambda *a, **kw: [{"are_duplicates": True, "confidence": 1.0}])
    monkeypatch.setattr(q, "merge_entities", lambda *a, **kw: pytest.fail("unexpected merge"))
    result = q.auto_resolve_duplicates("t")
    assert not result["merges"] and len(result["review"]) == 1


def test_reviewed_merges_only_selected_replay_guard_and_reverse_undo(graph):
    q, write, tenant = graph
    before = {"Alice", "Ally", "Betty", "Beth", "Other"}
    for name in before:
        write(name, name)
    version = q.revision(tenant)
    actions = [
        {"action": "merge", "keep": "Alice", "drop": "Ally"},
        {"action": "merge", "keep": "Betty", "drop": "Beth"},
    ]
    result = q.apply_reviewed(tenant, 7, version, actions)
    assert result["merged_count"] == 2 and result["undo_id"]
    assert {e["name"] for e in q.get_graph_data()["entities"]} == {"Alice", "Betty", "Other", "Acme"}
    with pytest.raises(graph_store.EvidenceConflict, match="图谱已变化"):
        q.apply_reviewed(tenant, 7, version, actions)
    undo = q.undo_merge(tenant, result["undo_id"])
    assert set(undo["restored"]) == {"Betty", "Beth"}
    assert q.undo_merge(tenant, undo["undo_id"])["undo_id"] is None
    data = q.get_graph_data()
    assert {e["name"] for e in data["entities"]} == before | {"Acme"}
    assert data["edge_count"] == len(before)


def test_conflicting_or_blocked_actions_leave_entire_batch_intact(graph):
    q, write, tenant = graph
    write("A")
    write("B", "Ally")
    write("C", "Carol")
    version = q.revision(tenant)
    first = {"action": "merge", "keep": "Alice", "drop": "Ally"}
    with pytest.raises(graph_store.AutomaticMergeBlocked, match="直接关系"):
        q.apply_reviewed(tenant, 7, version, [first, {"action": "merge", "keep": "Carol", "drop": "Acme"}])
    for conflict in (
        {"action": "merge", "keep": "Ally", "drop": "Carol"},
        {"action": "merge", "keep": "Carol", "drop": "Ally"},
        {"action": "dismiss", "keep": "Carol", "drop": "Ally"},
    ):
        with pytest.raises(graph_store.EvidenceConflict, match="冲突"):
            q.apply_reviewed(tenant, 7, version, [first, conflict])
    assert q.revision(tenant) == version
    assert q.get_graph_data()["node_count"] == 4
    assert q.get_graph_data()["edge_count"] == 3


def test_reviewed_dismissal_distinct_nodes_and_actual_alias_required(graph):
    q, write, t = graph
    write("Short", "Alice")
    write("B", "Short alias")
    write("C", "Alicia")
    version = q.revision(t)
    action = {"action": "dismiss", "keep": "Alice", "drop": "Short alias"}
    for other in ("Alicia", "Alice", "missing"):
        with pytest.raises(graph_store.EvidenceConflict):
            q.apply_reviewed(t, 8, version, [dict(action, drop=other)])
    assert q.revision(t) == version
    result = q.apply_reviewed(t, 8, version, [action])
    assert result["cleaned_aliases_count"] == 1
    assert result["merged_count"] == 0 and result["undo_id"] is None
    entities = {e["name"]: e for e in q.get_graph_data()["entities"]}
    assert len(entities) == 4 and "Short alias" in entities
    assert "Short alias" not in entities["Alice"]["aliases"]
    assert entities["Short alias"]["aliases"] == ["B alias"]


def test_preview_does_not_retry_malformed_or_missing_decisions(monkeypatch):
    import azure_client
    import json
    q = GraphQuerier()
    pairs = [{
        "entity1": {"name": f"First{i}", "type": "Person", "rel_count": 1},
        "entity2": {"name": f"Second{i}", "type": "Person", "rel_count": 0},
        "match_type": "alias", "similarity_score": .99,
    } for i in range(30)]
    calls = []
    monkeypatch.setattr(q, "scan_duplicate_entities", lambda **kw: pairs)
    monkeypatch.setattr(azure_client, "is_configured", lambda: True)

    def classify(*args, **kwargs):
        calls.append(1)
        return json.dumps([
            {"id": 1, "confidence": 1, "are_duplicates": "yes"},
            {"id": 3, "confidence": 1, "are_duplicates": True},
        ])

    monkeypatch.setattr(azure_client, "chat_completion", classify)
    result = q.auto_resolve_duplicates("tenant", max_merges=1)
    assert calls == [1]  # No per-pair retries or new batch once the preview is full.
    assert result["proposals"][0]["keep"] == "First2"
    assert [entry["entity1"] for entry in result["review"]] == ["First0", "First1"]
