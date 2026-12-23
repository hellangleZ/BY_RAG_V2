"""Lightweight Knowledge Graph Builder for BY_RAG_V2.

This module provides a simple, fast approach to building knowledge graphs
from text documents. Unlike Graphiti which makes 5-10 LLM calls per chunk,
this uses a single LLM call per chunk to extract entities and relations.

Performance comparison (42 chunks):
- Graphiti: 200-400 LLM calls → 20-60 minutes
- This module: 42 LLM calls → 2-3 minutes

Usage:
    from graph_builder import GraphBuilder

    builder = GraphBuilder(neo4j_uri="bolt://localhost:7687")
    await builder.build_from_text(text, source="document.txt")
"""

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_MAX_GRAPH_DEPTH = 6


def _validate_depth(depth: int, max_allowed: int = _MAX_GRAPH_DEPTH) -> int:
    """Validate and clamp Cypher variable-length path depth as a safe int."""
    try:
        val = int(depth)
    except (TypeError, ValueError) as e:
        raise ValueError("depth must be an integer") from e
    if val < 1 or val > max_allowed:
        raise ValueError(f"depth must be between 1 and {max_allowed}")
    return val


def _parse_json_object(raw: str) -> dict:
    """Parse JSON object from LLM output, stripping optional markdown fences."""
    cleaned = _CODE_FENCE_RE.sub("", (raw or "").strip()).strip()
    return json.loads(cleaned)


def _infer_tenant_id(source: str, explicit_tenant_id: Optional[str]) -> str:
    if explicit_tenant_id:
        return explicit_tenant_id
    if source and ":" in source:
        prefix = source.split(":", 1)[0].strip()
        if prefix:
            return prefix
    return "default"

# Extraction prompt - single call extracts both entities and relations
EXTRACTION_PROMPT = """从以下文本中提取知识图谱的实体和关系。

文本：
{text}

请返回 JSON 格式：
{{
  "entities": [
    {{"name": "实体名称", "type": "类型", "description": "简短描述"}}
  ],
  "relations": [
    {{"source": "源实体名", "target": "目标实体名", "relation": "关系类型", "description": "关系描述"}}
  ]
}}

实体类型包括：人物、地点、组织、事件、概念、物品、时间、作品
关系类型包括：属于、位于、创建、参与、拥有、认识、相关、发生于、导致、包含

注意：
1. 只提取文本中明确提到的实体和关系
2. 实体名称要规范化（如"小明"和"明明"如果指同一人，统一用一个名称）
3. 每个实体和关系都要有简短的描述
4. 最多提取 30 个实体和 50 个关系"""


@dataclass
class Entity:
    """Extracted entity."""
    name: str
    type: str
    description: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.type, "description": self.description}


@dataclass
class Relation:
    """Extracted relation between entities."""
    source: str
    target: str
    relation: str
    description: str = ""

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "description": self.description,
        }


@dataclass
class ExtractionResult:
    """Result of a single extraction."""
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    chunk_index: int = 0
    source: str = ""
    error: Optional[str] = None


@dataclass
class GraphBuildResult:
    """Result of building a complete graph."""
    total_entities: int = 0
    total_relations: int = 0
    unique_entities: int = 0
    unique_relations: int = 0
    chunks_processed: int = 0
    duration_seconds: float = 0.0
    errors: list[str] = field(default_factory=list)


class GraphBuilder:
    """Lightweight knowledge graph builder using single LLM call per chunk."""

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "password",
        chunk_size: int = 4000,
        chunk_overlap: int = 200,
        max_concurrency: int = 4,
    ):
        """Initialize the graph builder."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.chunk_size = int(chunk_size)
        # Clamp overlap strictly below half of chunk_size to prevent infinite loops.
        self.chunk_overlap = max(0, min(int(chunk_overlap), self.chunk_size // 2))
        self.max_concurrency = max(1, int(max_concurrency))
        self._driver = None
        self._llm_client = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _get_neo4j_driver(self):
        """Get or create Neo4j driver."""
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
                self._driver = GraphDatabase.driver(
                    self.neo4j_uri,
                    auth=(self.neo4j_user, self.neo4j_password),
                )
            except ImportError:
                raise ImportError("neo4j package required. Install with: pip install neo4j")
        return self._driver

    def _get_llm_client(self):
        """Get LLM client using azure_client module."""
        if self._llm_client is None:
            from azure_client import get_client, is_configured
            if not is_configured():
                raise ValueError("Azure OpenAI not configured. Set environment variables.")
            self._llm_client = get_client()
        return self._llm_client

    def chunk_text(self, text: str) -> list[str]:
        """Split text into chunks with bounded overlap (guaranteed to terminate)."""
        if not text or not text.strip():
            return []
        if len(text) <= self.chunk_size:
            return [text.strip()]

        chunks = []
        text_len = len(text)
        start = 0

        while start < text_len:
            end = min(start + self.chunk_size, text_len)

            if end < text_len:
                window = text[start:end]
                for sep in ("。", "！", "？", ".", "!", "?", "\n\n", "\n"):
                    last_sep = window.rfind(sep)
                    if last_sep > self.chunk_size // 2:
                        end = start + last_sep + len(sep)
                        break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= text_len:
                break

            next_start = end - self.chunk_overlap
            start = next_start if next_start > start else end

        return chunks

    async def extract_from_chunk(self, text: str, chunk_index: int = 0) -> ExtractionResult:
        """Extract entities and relations from a single chunk without blocking the event loop."""
        from azure_client import chat_completion

        prompt = EXTRACTION_PROMPT.format(text=text)

        try:
            content = await asyncio.to_thread(
                chat_completion,
                [{"role": "user", "content": prompt}],
                4000,
                0.2,
                None,
                {"type": "json_object"},
            )
            data = _parse_json_object(content)

            entities = [
                Entity(
                    name=str(e.get("name", "")).strip(),
                    type=str(e.get("type", "未知")).strip() or "未知",
                    description=str(e.get("description", "")).strip(),
                )
                for e in data.get("entities", [])
                if isinstance(e, dict) and str(e.get("name", "")).strip()
            ]

            relations = [
                Relation(
                    source=str(r.get("source", "")).strip(),
                    target=str(r.get("target", "")).strip(),
                    relation=str(r.get("relation", "相关")).strip() or "相关",
                    description=str(r.get("description", "")).strip(),
                )
                for r in data.get("relations", [])
                if isinstance(r, dict)
                and str(r.get("source", "")).strip()
                and str(r.get("target", "")).strip()
            ]

            logger.info(
                "Chunk %d: extracted %d entities, %d relations",
                chunk_index,
                len(entities),
                len(relations),
            )

            return ExtractionResult(
                entities=entities,
                relations=relations,
                chunk_index=chunk_index,
            )

        except json.JSONDecodeError as e:
            msg = f"Chunk {chunk_index}: JSON parse error: {e}"
            logger.error(msg)
            return ExtractionResult(chunk_index=chunk_index, error=msg)
        except Exception as e:
            msg = f"Chunk {chunk_index}: extraction error: {e}"
            logger.error(msg)
            return ExtractionResult(chunk_index=chunk_index, error=msg)

    def _write_to_neo4j(
        self,
        result: ExtractionResult,
        source: str,
        tenant_id: str = "default",
    ) -> tuple[int, int]:
        """Batch-write tenant-scoped entities and relations to Neo4j using UNWIND."""
        if not result.entities and not result.relations:
            return 0, 0

        driver = self._get_neo4j_driver()
        entity_rows = [e.to_dict() for e in result.entities]
        relation_rows = [r.to_dict() for r in result.relations]

        with driver.session() as session:
            if entity_rows:
                session.run(
                    """
                    UNWIND $entities AS ent
                    MERGE (e:Entity {tenant_id: $tenant_id, name: ent.name})
                    ON CREATE SET
                        e.type = ent.type,
                        e.description = ent.description,
                        e.source = $source,
                        e.created_at = datetime()
                    ON MATCH SET
                        e.type = COALESCE(e.type, ent.type),
                        e.description = CASE
                            WHEN e.description IS NULL OR e.description = '' THEN ent.description
                            ELSE e.description
                        END
                    """,
                    entities=entity_rows,
                    tenant_id=tenant_id,
                    source=source,
                )

            if relation_rows:
                # MERGE endpoints within the same tenant so relations aren't silently dropped
                # when the LLM omits an endpoint from the entities array.
                session.run(
                    """
                    UNWIND $relations AS rel
                    MERGE (a:Entity {tenant_id: $tenant_id, name: rel.source})
                    ON CREATE SET a.type = '未知', a.description = '', a.source = $source, a.created_at = datetime()
                    MERGE (b:Entity {tenant_id: $tenant_id, name: rel.target})
                    ON CREATE SET b.type = '未知', b.description = '', b.source = $source, b.created_at = datetime()
                    MERGE (a)-[r:RELATES {tenant_id: $tenant_id, type: rel.relation}]->(b)
                    ON CREATE SET
                        r.description = rel.description,
                        r.source = $source,
                        r.created_at = datetime()
                    """,
                    relations=relation_rows,
                    tenant_id=tenant_id,
                    source=source,
                )

        return len(entity_rows), len(relation_rows)

    async def build_from_text(
        self,
        text: str,
        source: str = "unknown",
        progress_callback: Optional[Callable] = None,
        tenant_id: Optional[str] = None,
    ) -> GraphBuildResult:
        """Build a tenant-scoped knowledge graph from text with bounded concurrency."""
        start_time = time.time()
        resolved_tenant = _infer_tenant_id(source, tenant_id)

        result = GraphBuildResult()
        chunks = self.chunk_text(text)
        result.chunks_processed = 0

        if not chunks:
            result.duration_seconds = time.time() - start_time
            return result

        logger.info(
            "Building graph for tenant=%s from %d chunks, source=%s",
            resolved_tenant,
            len(chunks),
            source,
        )

        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _process_chunk(idx: int, chunk_str: str) -> ExtractionResult:
            async with semaphore:
                if progress_callback:
                    progress_callback(idx, len(chunks), f"Processing chunk {idx + 1}/{len(chunks)}")
                return await self.extract_from_chunk(chunk_str, chunk_index=idx)

        extractions = await asyncio.gather(
            *(_process_chunk(i, chunk) for i, chunk in enumerate(chunks))
        )

        all_entities = set()
        all_relations = set()

        for extraction in extractions:
            if extraction.error:
                result.errors.append(extraction.error)

            if extraction.entities or extraction.relations:
                await asyncio.to_thread(
                    self._write_to_neo4j, extraction, source, resolved_tenant
                )

            result.total_entities += len(extraction.entities)
            result.total_relations += len(extraction.relations)

            for e in extraction.entities:
                all_entities.add(e.name)
            for r in extraction.relations:
                all_relations.add((r.source, r.relation, r.target))

            result.chunks_processed += 1

        result.unique_entities = len(all_entities)
        result.unique_relations = len(all_relations)
        result.duration_seconds = time.time() - start_time

        logger.info(
            "Graph build complete for tenant=%s: %d entities, %d relations in %.1fs (%d errors)",
            resolved_tenant,
            result.unique_entities,
            result.unique_relations,
            result.duration_seconds,
            len(result.errors),
        )

        return result

    async def build_from_file(
        self,
        file_path: str,
        encoding: str = "utf-8",
        progress_callback: Optional[callable] = None,
    ) -> GraphBuildResult:
        """Build knowledge graph from a file.

        Args:
            file_path: Path to text file
            encoding: File encoding (try 'gbk' for Chinese Windows files)
            progress_callback: Optional progress callback

        Returns:
            GraphBuildResult with statistics
        """
        import os

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "r", encoding=encoding) as f:
            text = f.read()

        source = os.path.basename(file_path)
        return await self.build_from_text(text, source=source, progress_callback=progress_callback)

    def close(self):
        """Close connections."""
        if self._driver:
            self._driver.close()
            self._driver = None


# Convenience function for quick use
async def build_graph(
    text: str,
    source: str = "unknown",
    neo4j_uri: str = "bolt://localhost:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "password",
) -> GraphBuildResult:
    """Quick function to build graph from text.

    Args:
        text: Text to process
        source: Source identifier
        neo4j_uri: Neo4j connection URI
        neo4j_user: Neo4j username
        neo4j_password: Neo4j password

    Returns:
        GraphBuildResult
    """
    builder = GraphBuilder(
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
    )
    try:
        return await builder.build_from_text(text, source)
    finally:
        builder.close()


@dataclass
class GraphQueryResult:
    """Result of a graph query."""
    entities: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)
    paths: list[list[dict]] = field(default_factory=list)


class GraphQuerier:
    """Tenant-scoped knowledge graph querier for Neo4j."""

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "password",
        tenant_id: Optional[str] = None,
    ):
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.tenant_id = tenant_id
        self._driver = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _get_driver(self):
        if self._driver is None:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
            )
        return self._driver

    def _tenant_filter(self, alias: str, tenant_id: Optional[str]) -> tuple[str, dict]:
        effective_tenant = tenant_id if tenant_id is not None else self.tenant_id
        if effective_tenant:
            return f"{alias}.tenant_id = $tenant_id", {"tenant_id": effective_tenant}
        return "true", {}

    def search_entities(
        self,
        keyword: str,
        limit: int = 20,
        tenant_id: Optional[str] = None,
    ) -> list[dict]:
        """Search entities by name or description within the tenant's graph."""
        safe_limit = max(1, min(int(limit or 20), 200))
        tenant_clause, extra = self._tenant_filter("e", tenant_id)
        driver = self._get_driver()
        with driver.session() as session:
            result = session.run(
                f"""
                MATCH (e:Entity)
                WHERE ({tenant_clause})
                  AND (
                      toLower(e.name) CONTAINS toLower($keyword)
                      OR toLower(COALESCE(e.description, '')) CONTAINS toLower($keyword)
                  )
                RETURN e.name AS name, e.type AS type, e.description AS description
                LIMIT $limit
                """,
                keyword=keyword,
                limit=safe_limit,
                **extra,
            )
            return [dict(record) for record in result]

    def get_entity_relations(
        self,
        entity_name: str,
        tenant_id: Optional[str] = None,
    ) -> GraphQueryResult:
        """Get all incoming and outgoing relations for an entity in the tenant's graph."""
        t_e, extra = self._tenant_filter("e", tenant_id)
        t_other, _ = self._tenant_filter("other", tenant_id)
        driver = self._get_driver()
        with driver.session() as session:
            out_result = session.run(
                f"""
                MATCH (e:Entity {{name: $name}})-[r:RELATES]->(other:Entity)
                WHERE ({t_e}) AND ({t_other})
                RETURN e.name AS source, r.type AS relation, other.name AS target,
                       r.description AS rel_desc, other.type AS target_type
                """,
                name=entity_name,
                **extra,
            )
            outgoing = [dict(r) for r in out_result]

            in_result = session.run(
                f"""
                MATCH (other:Entity)-[r:RELATES]->(e:Entity {{name: $name}})
                WHERE ({t_e}) AND ({t_other})
                RETURN other.name AS source, r.type AS relation, e.name AS target,
                       r.description AS rel_desc, other.type AS source_type
                """,
                name=entity_name,
                **extra,
            )
            incoming = [dict(r) for r in in_result]

        return GraphQueryResult(relations=outgoing + incoming)

    def find_path(
        self,
        from_entity: str,
        to_entity: str,
        max_depth: int = 4,
        tenant_id: Optional[str] = None,
    ) -> GraphQueryResult:
        """Find shortest path between two entities within the tenant's graph."""
        safe_depth = _validate_depth(max_depth)
        t_a, extra = self._tenant_filter("a", tenant_id)
        t_b, _ = self._tenant_filter("b", tenant_id)
        node_guard = "AND ALL(n IN nodes(path) WHERE n.tenant_id = $tenant_id)" if extra else ""

        driver = self._get_driver()
        with driver.session() as session:
            # Cypher requires an integer literal for variable-length path bounds (not $depth).
            result = session.run(
                f"""
                MATCH (a:Entity {{name: $from_name}}), (b:Entity {{name: $to_name}})
                WHERE ({t_a}) AND ({t_b})
                MATCH path = shortestPath((a)-[:RELATES*1..{safe_depth}]-(b))
                WHERE true {node_guard}
                RETURN [n IN nodes(path) | {{name: n.name, type: n.type}}] AS nodes,
                       [r IN relationships(path) | {{type: r.type, desc: r.description}}] AS rels
                LIMIT 1
                """,
                from_name=from_entity,
                to_name=to_entity,
                **extra,
            )
            record = result.single()
            if record:
                return GraphQueryResult(
                    paths=[{"nodes": record["nodes"], "relations": record["rels"]}]
                )
            return GraphQueryResult()

    def get_neighbors(
        self,
        entity_name: str,
        depth: int = 1,
        tenant_id: Optional[str] = None,
    ) -> GraphQueryResult:
        """Get entity neighborhood within the tenant's graph (for visualization)."""
        safe_depth = _validate_depth(depth, max_allowed=4)
        t_center, extra = self._tenant_filter("center", tenant_id)
        t_neighbor, _ = self._tenant_filter("neighbor", tenant_id)

        driver = self._get_driver()
        with driver.session() as session:
            result = session.run(
                f"""
                MATCH (center:Entity {{name: $name}})
                WHERE ({t_center})
                OPTIONAL MATCH (center)-[:RELATES*1..{safe_depth}]-(neighbor:Entity)
                WHERE ({t_neighbor})
                WITH center, collect(DISTINCT neighbor) AS neighbors
                WITH [center] + [n IN neighbors WHERE n IS NOT NULL] AS scope_nodes
                OPTIONAL MATCH (a:Entity)-[r:RELATES]->(b:Entity)
                WHERE a IN scope_nodes AND b IN scope_nodes
                RETURN DISTINCT
                    a.name AS source, a.type AS source_type,
                    r.type AS relation, r.description AS description,
                    b.name AS target, b.type AS target_type,
                    center.name AS center_name, center.type AS center_type
                """,
                name=entity_name,
                **extra,
            )
            records = [dict(r) for r in result]

        relations = []
        entities = {}
        for rec in records:
            if rec.get("center_name") and rec["center_name"] not in entities:
                entities[rec["center_name"]] = {
                    "name": rec["center_name"],
                    "type": rec.get("center_type") or "未知",
                }
            if rec.get("source") and rec.get("target") and rec.get("relation"):
                relations.append({
                    "source": rec["source"],
                    "source_type": rec.get("source_type") or "未知",
                    "relation": rec["relation"],
                    "description": rec.get("description") or "",
                    "target": rec["target"],
                    "target_type": rec.get("target_type") or "未知",
                })
                entities[rec["source"]] = {"name": rec["source"], "type": rec.get("source_type") or "未知"}
                entities[rec["target"]] = {"name": rec["target"], "type": rec.get("target_type") or "未知"}

        return GraphQueryResult(
            entities=list(entities.values()),
            relations=relations,
        )

    def get_stats(self, tenant_id: Optional[str] = None) -> dict:
        """Get graph statistics scoped to the tenant."""
        t_e, extra = self._tenant_filter("e", tenant_id)
        t_a, _ = self._tenant_filter("a", tenant_id)
        t_b, _ = self._tenant_filter("b", tenant_id)
        driver = self._get_driver()
        with driver.session() as session:
            entity_count = session.run(
                f"MATCH (e:Entity) WHERE ({t_e}) RETURN count(e) AS cnt",
                **extra,
            ).single()["cnt"]
            relation_count = session.run(
                f"MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE ({t_a}) AND ({t_b}) RETURN count(r) AS cnt",
                **extra,
            ).single()["cnt"]
            type_counts = session.run(
                f"MATCH (e:Entity) WHERE ({t_e}) RETURN COALESCE(e.type, '未知') AS type, count(*) AS cnt ORDER BY cnt DESC",
                **extra,
            )
            types = {r["type"]: r["cnt"] for r in type_counts}

        return {
            "total_entities": entity_count,
            "total_relations": relation_count,
            "entity_types": types,
        }

    def close(self):
        if self._driver:
            self._driver.close()
            self._driver = None
