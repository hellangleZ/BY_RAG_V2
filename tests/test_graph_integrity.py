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
