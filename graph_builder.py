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

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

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
    ):
        """Initialize the graph builder.

        Args:
            neo4j_uri: Neo4j connection URI
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
            chunk_size: Size of text chunks in characters
            chunk_overlap: Overlap between chunks
        """
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._driver = None
        self._llm_client = None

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
        """Split text into chunks with overlap.

        Args:
            text: Text to split

        Returns:
            List of text chunks
        """
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to end at a sentence boundary
            if end < len(text):
                # Look for sentence endings
                for sep in ["。", "！", "？", ".", "!", "?", "\n\n", "\n"]:
                    last_sep = text[start:end].rfind(sep)
                    if last_sep > self.chunk_size // 2:
                        end = start + last_sep + 1
                        break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end - self.chunk_overlap

        return chunks

    async def extract_from_chunk(self, text: str, chunk_index: int = 0) -> ExtractionResult:
        """Extract entities and relations from a single chunk.

        This is the core function - ONE LLM call per chunk.

        Args:
            text: Text chunk to process
            chunk_index: Index of this chunk

        Returns:
            ExtractionResult with entities and relations
        """
        import os
        from openai import AzureOpenAI

        client = self._get_llm_client()
        deployment = os.getenv("DEPLOYMENT_NAME")

        prompt = EXTRACTION_PROMPT.format(text=text)

        try:
            response = client.chat.completions.create(
                model=deployment,
                messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=4000,  # Use max_completion_tokens for gpt-5.x models
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content
            data = json.loads(content)

            entities = [
                Entity(
                    name=e.get("name", ""),
                    type=e.get("type", "未知"),
                    description=e.get("description", ""),
                )
                for e in data.get("entities", [])
                if e.get("name")
            ]

            relations = [
                Relation(
                    source=r.get("source", ""),
                    target=r.get("target", ""),
                    relation=r.get("relation", "相关"),
                    description=r.get("description", ""),
                )
                for r in data.get("relations", [])
                if r.get("source") and r.get("target")
            ]

            logger.info(f"Chunk {chunk_index}: extracted {len(entities)} entities, {len(relations)} relations")

            return ExtractionResult(
                entities=entities,
                relations=relations,
                chunk_index=chunk_index,
            )

        except json.JSONDecodeError as e:
            logger.error(f"Chunk {chunk_index}: JSON parse error: {e}")
            return ExtractionResult(chunk_index=chunk_index)
        except Exception as e:
            logger.error(f"Chunk {chunk_index}: extraction error: {e}")
            return ExtractionResult(chunk_index=chunk_index)

    def _write_to_neo4j(self, result: ExtractionResult, source: str) -> tuple[int, int]:
        """Write extraction result to Neo4j.

        Args:
            result: Extraction result
            source: Source document identifier

        Returns:
            Tuple of (entities_created, relations_created)
        """
        driver = self._get_neo4j_driver()
        entities_created = 0
        relations_created = 0

        with driver.session() as session:
            # Create entities
            for entity in result.entities:
                try:
                    session.run(
                        """
                        MERGE (e:Entity {name: $name})
                        ON CREATE SET
                            e.type = $type,
                            e.description = $description,
                            e.source = $source,
                            e.created_at = datetime()
                        ON MATCH SET
                            e.type = COALESCE(e.type, $type),
                            e.description = CASE
                                WHEN e.description IS NULL OR e.description = '' THEN $description
                                ELSE e.description
                            END
                        """,
                        name=entity.name,
                        type=entity.type,
                        description=entity.description,
                        source=source,
                    )
                    entities_created += 1
                except Exception as e:
                    logger.warning(f"Failed to create entity {entity.name}: {e}")

            # Create relations
            for rel in result.relations:
                try:
                    session.run(
                        """
                        MATCH (a:Entity {name: $source})
                        MATCH (b:Entity {name: $target})
                        MERGE (a)-[r:RELATES {type: $relation}]->(b)
                        ON CREATE SET
                            r.description = $description,
                            r.source = $doc_source,
                            r.created_at = datetime()
                        """,
                        source=rel.source,
                        target=rel.target,
                        relation=rel.relation,
                        description=rel.description,
                        doc_source=source,
                    )
                    relations_created += 1
                except Exception as e:
                    logger.warning(f"Failed to create relation {rel.source}->{rel.target}: {e}")

        return entities_created, relations_created

    async def build_from_text(
        self,
        text: str,
        source: str = "unknown",
        progress_callback: Optional[callable] = None,
    ) -> GraphBuildResult:
        """Build knowledge graph from text.

        Args:
            text: Full text to process
            source: Source identifier (e.g., filename)
            progress_callback: Optional callback(chunk_index, total_chunks, message)

        Returns:
            GraphBuildResult with statistics
        """
        import time
        start_time = time.time()

        result = GraphBuildResult()
        chunks = self.chunk_text(text)
        result.chunks_processed = 0

        logger.info(f"Building graph from {len(chunks)} chunks, source: {source}")

        all_entities = set()
        all_relations = set()

        for i, chunk in enumerate(chunks):
            if progress_callback:
                progress_callback(i, len(chunks), f"Processing chunk {i+1}/{len(chunks)}")

            # Extract (1 LLM call)
            extraction = await self.extract_from_chunk(chunk, chunk_index=i)

            # Write to Neo4j
            entities_created, relations_created = self._write_to_neo4j(extraction, source)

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
            f"Graph build complete: {result.unique_entities} entities, "
            f"{result.unique_relations} relations in {result.duration_seconds:.1f}s"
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
    """Query knowledge graph in Neo4j."""

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "password",
    ):
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self._driver = None

    def _get_driver(self):
        if self._driver is None:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
            )
        return self._driver

    def search_entities(self, keyword: str, limit: int = 20) -> list[dict]:
        """Search entities by name (fuzzy match).

        Args:
            keyword: Search keyword
            limit: Max results

        Returns:
            List of matching entities
        """
        driver = self._get_driver()
        with driver.session() as session:
            result = session.run(
                """
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($keyword)
                   OR toLower(e.description) CONTAINS toLower($keyword)
                RETURN e.name AS name, e.type AS type, e.description AS description
                LIMIT $limit
                """,
                keyword=keyword,
                limit=limit,
            )
            return [dict(record) for record in result]

    def get_entity_relations(self, entity_name: str) -> GraphQueryResult:
        """Get all relations for an entity.

        Args:
            entity_name: Name of the entity

        Returns:
            GraphQueryResult with the entity and its relations
        """
        driver = self._get_driver()
        with driver.session() as session:
            # Get outgoing relations
            out_result = session.run(
                """
                MATCH (e:Entity {name: $name})-[r:RELATES]->(t:Entity)
                RETURN e.name AS source, r.type AS relation, t.name AS target,
                       r.description AS rel_desc, t.type AS target_type
                """,
                name=entity_name,
            )
            outgoing = [dict(r) for r in out_result]

            # Get incoming relations
            in_result = session.run(
                """
                MATCH (s:Entity)-[r:RELATES]->(e:Entity {name: $name})
                RETURN s.name AS source, r.type AS relation, e.name AS target,
                       r.description AS rel_desc, s.type AS source_type
                """,
                name=entity_name,
            )
            incoming = [dict(r) for r in in_result]

        return GraphQueryResult(relations=outgoing + incoming)

    def find_path(
        self,
        from_entity: str,
        to_entity: str,
        max_depth: int = 4,
    ) -> GraphQueryResult:
        """Find shortest path between two entities.

        Args:
            from_entity: Start entity name
            to_entity: End entity name
            max_depth: Maximum path length

        Returns:
            GraphQueryResult with path information
        """
        driver = self._get_driver()
        with driver.session() as session:
            result = session.run(
                """
                MATCH path = shortestPath(
                    (a:Entity {name: $from})-[*1..$depth]-(b:Entity {name: $to})
                )
                RETURN [n IN nodes(path) | {name: n.name, type: n.type}] AS nodes,
                       [r IN relationships(path) | {type: r.type, desc: r.description}] AS rels
                LIMIT 1
                """,
                {"from": from_entity, "to": to_entity, "depth": max_depth},
            )
            record = result.single()
            if record:
                return GraphQueryResult(
                    paths=[{"nodes": record["nodes"], "relations": record["rels"]}]
                )
            return GraphQueryResult()

    def get_neighbors(self, entity_name: str, depth: int = 1) -> GraphQueryResult:
        """Get entity neighborhood (for visualization).

        Args:
            entity_name: Center entity
            depth: How many hops

        Returns:
            GraphQueryResult with entities and relations in neighborhood
        """
        driver = self._get_driver()
        with driver.session() as session:
            result = session.run(
                """
                MATCH (center:Entity {name: $name})
                CALL {
                    WITH center
                    MATCH (center)-[r:RELATES*1..$depth]-(neighbor:Entity)
                    RETURN DISTINCT neighbor, r
                }
                WITH center, collect(DISTINCT neighbor) AS neighbors
                MATCH (a:Entity)-[r:RELATES]->(b:Entity)
                WHERE a IN neighbors + [center] AND b IN neighbors + [center]
                RETURN DISTINCT
                    a.name AS source, a.type AS source_type,
                    r.type AS relation,
                    b.name AS target, b.type AS target_type
                """,
                name=entity_name,
                depth=depth,
            )
            relations = [dict(r) for r in result]

            # Extract unique entities
            entities = {}
            for rel in relations:
                entities[rel["source"]] = {"name": rel["source"], "type": rel["source_type"]}
                entities[rel["target"]] = {"name": rel["target"], "type": rel["target_type"]}

        return GraphQueryResult(
            entities=list(entities.values()),
            relations=relations,
        )

    def get_stats(self) -> dict:
        """Get graph statistics."""
        driver = self._get_driver()
        with driver.session() as session:
            entity_count = session.run("MATCH (e:Entity) RETURN count(e) AS cnt").single()["cnt"]
            relation_count = session.run("MATCH ()-[r:RELATES]->() RETURN count(r) AS cnt").single()["cnt"]
            type_counts = session.run(
                "MATCH (e:Entity) RETURN e.type AS type, count(*) AS cnt ORDER BY cnt DESC"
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
