"""Ontology-powered Knowledge Graph Engine for BY_RAG_V2.

Combines lightweight single-call-per-chunk LLM extraction (5-10x faster than
Graphiti) with production graph governance capabilities:
- Shared thread-safe Neo4j driver connection pool + automatic composite indexes
- Fast TCP reachability probe for graceful degradation when Neo4j is offline
- Tenant-scoped Ontology guidance (entity/relation normalization, aliases,
  structured attributes, confidence scores, and Domain/Range constraint checks)
- Full-graph visualization query with document-source & entity-type filtering
- Source document management & tenant graph reset
- High-performance, tenant-isolated Entity Deduplication (inverted-index scan,
  alias overlap, conservative CJK/English similarity, LLM confirmation, atomic merge)
- Ontology compliance audit
- One-click migration from legacy Graphiti (``group_id`` / ``RELATES_TO``) data
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from dotenv import load_dotenv

import graph_store
from ontology import Ontology, load_tenant_ontology, _GENERIC_ROLE_ALIASES

load_dotenv()

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_NORMALIZE_NAME_RE = re.compile(r"[\s·•\-_.,，。!！?？()（）\[\]【】\"'《》]+")
_MAX_GRAPH_DEPTH = 6


# --- Shared Neo4j Connection Pool & Fast Health Probe ---------------------

_POOL_LOCK = threading.Lock()
_DRIVER_POOL: Dict[Tuple[str, str, str], object] = {}
_INDEXES_ENSURED: set = set()


def get_shared_neo4j_driver(uri: str, user: str, password: str):
    """Return a pooled Neo4j Driver singleton keyed by connection tuple."""
    key = (uri, user, password)
    with _POOL_LOCK:
        driver = _DRIVER_POOL.get(key)
        if driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as e:
                raise ImportError("neo4j package required. Install with: pip install neo4j") from e
            max_pool = int(os.getenv("NEO4J_MAX_CONNECTION_POOL_SIZE", "50"))
            conn_timeout = float(os.getenv("NEO4J_CONNECTION_TIMEOUT", "5.0"))
            driver = GraphDatabase.driver(
                uri,
                auth=(user, password),
                max_connection_pool_size=max_pool,
                connection_timeout=conn_timeout,
            )
            _DRIVER_POOL[key] = driver
            logger.info("Initialized shared Neo4j driver pool (pool=%d)", max_pool)

        if key not in _INDEXES_ENSURED:
            try:
                with driver.session() as session:
                    session.run(
                        "CREATE CONSTRAINT byrag_graph_tenant IF NOT EXISTS "
                        "FOR (g:ByragGraph) REQUIRE g.tenant_id IS UNIQUE"
                    ).consume()
                    session.run(
                        "CREATE INDEX entity_tenant_name_idx IF NOT EXISTS "
                        "FOR (e:Entity) ON (e.tenant_id, e.name)"
                    )
                    session.run(
                        "CREATE INDEX entity_tenant_type_idx IF NOT EXISTS "
                        "FOR (e:Entity) ON (e.tenant_id, e.type)"
                    )
                _INDEXES_ENSURED.add(key)
            except Exception as e:
                logger.debug("Skipping automatic Neo4j index creation: %s", e)

        return driver


def close_all_neo4j_drivers() -> None:
    """Close all pooled Neo4j drivers cleanly on application shutdown."""
    with _POOL_LOCK:
        for driver in _DRIVER_POOL.values():
            try:
                driver.close()
            except Exception:
                pass
        _DRIVER_POOL.clear()
        _INDEXES_ENSURED.clear()


def is_neo4j_reachable(
    neo4j_uri: Optional[str] = None,
    timeout_seconds: float = 1.2,
) -> Tuple[bool, Optional[str]]:
    """Fast TCP probe to detect offline Neo4j in milliseconds instead of waiting for driver timeout."""
    uri = neo4j_uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
    parsed = urlparse(uri)
    host = parsed.hostname or "localhost"
    port = parsed.port or 7687
    try:
        with socket.create_connection((host, port), timeout=timeout_seconds):
            return True, None
    except Exception as exc:
        return False, type(exc).__name__


# --- Validation & Utility Helpers -----------------------------------------

def _validate_depth(depth: int, max_allowed: int = _MAX_GRAPH_DEPTH) -> int:
    try:
        val = int(depth)
    except (TypeError, ValueError) as e:
        raise ValueError("depth must be an integer") from e
    if val < 1 or val > max_allowed:
        raise ValueError(f"depth must be between 1 and {max_allowed}")
    return val


def _dedup_verdict(item, suggested_name=""):
    """Only accept an explicit boolean and a finite, bounded confidence."""
    if not isinstance(item, dict) or type(item.get("are_duplicates")) is not bool:
        raise ValueError("Expected a boolean duplicate decision.")
    confidence = item.get("confidence")
    if type(confidence) not in (float, int) or not 0 <= confidence <= 1:
        raise ValueError("Expected a confidence score between zero and one.")
    return {
        "are_duplicates": item["are_duplicates"],
        "confidence": confidence,
        "reasoning": str(item.get("reasoning") or item.get("reason") or ""),
        "suggested_name": str(item.get("suggested_name") or suggested_name),
    }


def _inconclusive(suggested_name=""):
    return {
        "skip": True,
        "are_duplicates": False,
        "confidence": 0.0,
        "reasoning": "未获得有效的模型判定，请人工复核。",
        "suggested_name": suggested_name,
    }


def _parse_json_object(raw: str) -> dict:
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


def _normalize_entity_key(name: str) -> str:
    return _NORMALIZE_NAME_RE.sub("", (name or "").strip()).casefold()


def _parse_attrs_json(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def compute_entity_similarity(
    name1: str,
    name2: str,
    aliases1: Optional[List[str]] = None,
    aliases2: Optional[List[str]] = None,
) -> Tuple[float, str]:
    """Compute conservative bilingual entity name similarity.

    Returns ``(score, match_type)`` where ``match_type`` is one of
    ``'exact'``, ``'alias'``, ``'substring'``, or ``'fuzzy'``.
    """
    n1 = (name1 or "").strip()
    n2 = (name2 or "").strip()
    if not n1 or not n2:
        return 0.0, "none"

    k1 = _normalize_entity_key(n1)
    k2 = _normalize_entity_key(n2)
    if k1 and k1 == k2:
        return 1.0, "exact"

    # Direct canonical-name-in-alias check ONLY (never transitive alias-to-alias overlap,
    # which falsely links unrelated people who both have generic role aliases like "老汉"/"阿公").
    clean_aliases1 = {
        _normalize_entity_key(a)
        for a in (aliases1 or [])
        if a and a.strip().casefold() not in _GENERIC_ROLE_ALIASES
    }
    clean_aliases2 = {
        _normalize_entity_key(a)
        for a in (aliases2 or [])
        if a and a.strip().casefold() not in _GENERIC_ROLE_ALIASES
    }
    clean_aliases1.discard("")
    clean_aliases2.discard("")
    if (k1 not in _GENERIC_ROLE_ALIASES and k1 in clean_aliases2) or (
        k2 not in _GENERIC_ROLE_ALIASES and k2 in clean_aliases1
    ):
        return 0.98, "alias"

    c1, c2 = set(k1), set(k2)
    union_len = len(c1 | c2)
    jaccard = len(c1 & c2) / union_len if union_len else 0.0

    matcher = SequenceMatcher(None, k1, k2)
    lcs = matcher.find_longest_match(0, len(k1), 0, len(k2)).size
    min_len = min(len(k1), len(k2))
    max_len = max(len(k1), len(k2))
    lcs_ratio = lcs / min_len if min_len else 0.0
    length_ratio = min_len / max_len if max_len else 0.0

    if min_len >= 2 and (k1 in k2 or k2 in k1) and length_ratio >= 0.65:
        return round(min(0.94, 0.78 + 0.2 * length_ratio), 4), "substring"

    combined = (jaccard * 0.4 + lcs_ratio * 0.6) * (0.4 + 0.6 * length_ratio)
    return round(combined, 4), "fuzzy"


# --- Data Classes ---------------------------------------------------------

@dataclass
class Entity:
    """Extracted entity aligned with tenant Ontology."""
    name: str
    type: str
    description: str = ""
    aliases: List[str] = field(default_factory=list)
    attributes: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "type": self.type,
            "description": self.description,
            "aliases": self.aliases,
            "attributes": self.attributes,
            "attributes_json": json.dumps(self.attributes, ensure_ascii=False) if self.attributes else "",
        }


@dataclass
class Relation:
    """Extracted relation aligned with tenant Ontology."""
    source: str
    target: str
    relation: str
    description: str = ""
    confidence: float = 0.85

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "description": self.description,
            "confidence": self.confidence,
        }


@dataclass
class ExtractionResult:
    """Result of a single chunk extraction."""
    entities: List[Entity] = field(default_factory=list)
    relations: List[Relation] = field(default_factory=list)
    chunk_index: int = 0
    source: str = ""
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    source_version: str = ""


@dataclass
class GraphBuildResult:
    """Result of building a complete graph."""
    total_entities: int = 0
    total_relations: int = 0
    unique_entities: int = 0
    unique_relations: int = 0
    chunks_processed: int = 0
    duration_seconds: float = 0.0
    ontology_name: str = "general"
    ontology_version: str = "2.0"
    ontology_warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def status(self):
        if not self.errors:
            return "success"
        return "failed" if len(self.errors) >= self.chunks_processed else "partial_success"


@dataclass
class GraphQueryResult:
    """Result of a graph query."""
    entities: List[dict] = field(default_factory=list)
    relations: List[dict] = field(default_factory=list)
    paths: List[dict] = field(default_factory=list)


# --- Graph Builder --------------------------------------------------------

class GraphBuilder:
    """Ontology-guided, concurrent knowledge graph builder."""

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "",
        chunk_size: int = 4000,
        chunk_overlap: int = 200,
        max_concurrency: int = 4,
        ontology: Optional[Ontology] = None,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.chunk_size = int(chunk_size)
        self.chunk_overlap = max(0, min(int(chunk_overlap), self.chunk_size // 2))
        self.max_concurrency = max(1, int(max_concurrency))
        self.ontology = ontology
        self._driver = None
        self._owns_driver = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _get_neo4j_driver(self):
        if self._driver is None:
            self._driver = get_shared_neo4j_driver(
                self.neo4j_uri, self.neo4j_user, self.neo4j_password
            )
            self._owns_driver = False
        return self._driver

    def chunk_text(self, text: str) -> List[str]:
        """Split text into section/sentence-aware chunks with guaranteed termination."""
        from data_loader import chunk_text as smart_chunk_text
        return smart_chunk_text(text, chunk_size=self.chunk_size, overlap=self.chunk_overlap)

    async def extract_from_chunk(
        self,
        text: str,
        chunk_index: int = 0,
        ontology: Optional[Ontology] = None,
        max_retries: int = 1,
    ) -> ExtractionResult:
        """Extract ontology-normalized entities, aliases, attributes and relations with retry."""
        from azure_client import chat_completion

        active_ont = ontology or self.ontology or load_tenant_ontology(None)
        prompt = active_ont.build_extraction_prompt(text)
        last_err = None

        for attempt in range(max_retries + 1):
            try:
                content = await asyncio.to_thread(
                    chat_completion,
                    [{"role": "user", "content": prompt}],
                    max_tokens=int(os.getenv("GRAPH_MAX_TOKENS", "4000")),
                    temperature=0.2,
                    response_format={"type": "json_object"},
                )
                data = _parse_json_object(content)

                norm_ents, norm_rels, warnings = active_ont.validate_and_normalize(
                    data.get("entities", []),
                    data.get("relations", []),
                )

                entities = [
                    Entity(
                        name=e["name"],
                        type=e["type"],
                        description=e.get("description", ""),
                        aliases=e.get("aliases", []),
                        attributes=e.get("attributes", {}),
                    )
                    for e in norm_ents
                ]
                relations = [
                    Relation(
                        source=r["source"],
                        target=r["target"],
                        relation=r["relation"],
                        description=r.get("description", ""),
                        confidence=r.get("confidence", 0.85),
                    )
                    for r in norm_rels
                ]

                logger.info(
                    "Chunk %d [%s]: extracted %d entities, %d relations (%d ontology warnings)",
                    chunk_index,
                    active_ont.name,
                    len(entities),
                    len(relations),
                    len(warnings),
                )

                return ExtractionResult(
                    entities=entities,
                    relations=relations,
                    chunk_index=chunk_index,
                    warnings=warnings,
                )

            except Exception as e:
                last_err = e
                if attempt < max_retries:
                    logger.warning("Chunk %d attempt %d failed (%s); retrying...", chunk_index, attempt + 1, type(e).__name__)
                    await asyncio.sleep(1.0)
                    continue

        msg = f"Chunk {chunk_index}: extraction failed ({type(last_err).__name__})."
        logger.error(msg)
        return ExtractionResult(chunk_index=chunk_index, error=msg)

    def _write_to_neo4j(
        self,
        result: ExtractionResult,
        source: str,
        tenant_id: str = "default",
        ontology: Optional[Ontology] = None,
    ) -> Tuple[int, int]:
        """Batch-write ontology-tagged entities and relations using UNWIND."""
        if not result.entities and not result.relations:
            return 0, 0

        ont_tag = f"{ontology.name}:{ontology.version}" if ontology else "general:2.0"
        return graph_store.write_chunk(self._get_neo4j_driver(), tenant_id, source, result, ont_tag)

    async def build_from_text(
        self,
        text: str,
        source: str = "unknown",
        progress_callback: Optional[Callable] = None,
        tenant_id: Optional[str] = None,
    ) -> GraphBuildResult:
        """Build a tenant-scoped, ontology-validated knowledge graph from text."""
        start_time = time.time()
        resolved_tenant = _infer_tenant_id(source, tenant_id)
        active_ont = self.ontology or load_tenant_ontology(resolved_tenant)

        result = GraphBuildResult(
            ontology_name=active_ont.name,
            ontology_version=active_ont.version,
        )
        chunks = self.chunk_text(text)
        if not chunks:
            result.duration_seconds = time.time() - start_time
            return result

        logger.info(
            "Building graph for tenant=%s ontology=%s@%s from %d chunks, source=%s",
            resolved_tenant,
            active_ont.name,
            active_ont.version,
            len(chunks),
            source,
        )

        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _process_chunk(idx: int, chunk_str: str) -> ExtractionResult:
            async with semaphore:
                if progress_callback:
                    progress_callback(idx, len(chunks), f"Extracting chunk {idx + 1}/{len(chunks)}")
                return await self.extract_from_chunk(chunk_str, chunk_index=idx, ontology=active_ont)

        extractions = await asyncio.gather(
            *(_process_chunk(i, chunk) for i, chunk in enumerate(chunks))
        )

        all_entities = set()
        all_relations = set()

        source_version = hashlib.sha256(text.encode()).hexdigest()
        for extraction in extractions:
            extraction.source_version = source_version
            if extraction.error:
                result.errors.append(extraction.error)
            if extraction.warnings:
                result.ontology_warnings.extend(extraction.warnings[:10])

            if extraction.entities or extraction.relations:
                await asyncio.to_thread(
                    self._write_to_neo4j, extraction, source, resolved_tenant, active_ont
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
        result.ontology_warnings = result.ontology_warnings[:50]
        result.duration_seconds = round(time.time() - start_time, 3)

        logger.info(
            "Graph build complete tenant=%s: %d entities, %d relations in %.2fs",
            resolved_tenant,
            result.unique_entities,
            result.unique_relations,
            result.duration_seconds,
        )
        return result

    async def build_from_file(
        self,
        file_path: str,
        encoding: str = "utf-8",
        progress_callback: Optional[Callable] = None,
        tenant_id: Optional[str] = None,
    ) -> GraphBuildResult:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        with open(file_path, "r", encoding=encoding) as f:
            text = f.read()
        return await self.build_from_text(
            text,
            source=os.path.basename(file_path),
            progress_callback=progress_callback,
            tenant_id=tenant_id,
        )

    def close(self):
        if self._driver and self._owns_driver:
            self._driver.close()
        self._driver = None


async def build_graph(
    text: str,
    source: str = "unknown",
    neo4j_uri: str = "bolt://localhost:7687",
    neo4j_user: str = "neo4j",
    neo4j_password: str = "",
    tenant_id: Optional[str] = None,
) -> GraphBuildResult:
    with GraphBuilder(
        neo4j_uri=neo4j_uri,
        neo4j_user=neo4j_user,
        neo4j_password=neo4j_password,
    ) as builder:
        return await builder.build_from_text(text, source, tenant_id=tenant_id)


# --- Graph Querier, Governance, Dedup & Legacy Migration ------------------

_FAMILY_TYPES = {"FAMILY_OF", "SPOUSE_OR_LOVER", "PARENT_OF", "CHILD_OF", "SPOUSE_OF"}


def _rank_query_relations(rows, anchors, kinship):
    """Prefer edges joining the mentions and their common neighbors over unrelated hubs."""
    neighbors = {}
    for row in rows:
        for key, other in (("source", "target"), ("target", "source")):
            if row[key] in anchors:
                neighbors.setdefault(row[other], set()).add(row[key])

    def rank(row):
        left, right = row["source"], row["target"]
        direct = left in anchors and right in anchors
        bridge = any(len(neighbors.get(node, ())) > 1 for node in (left, right) if node not in anchors)
        family = kinship and row["relation"] in _FAMILY_TYPES
        return (
            not family, not direct, not bridge, -row["confidence"],
            left, right, row["relation"],
        )

    return sorted(rows, key=rank)[:15]


class GraphQuerier:
    """Tenant-scoped Neo4j querier, deduplicator, ontology auditor, and migrator."""

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "",
        tenant_id: Optional[str] = None,
    ):
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.tenant_id = tenant_id
        self._driver = None
        self._owns_driver = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _get_driver(self):
        if self._driver is None:
            self._driver = get_shared_neo4j_driver(
                self.neo4j_uri, self.neo4j_user, self.neo4j_password
            )
            self._owns_driver = False
        return self._driver

    def _tenant_filter(self, alias: str, tenant_id: Optional[str]) -> Tuple[str, dict]:
        effective = tenant_id if tenant_id is not None else self.tenant_id
        if effective:
            return f"{alias}.tenant_id = $tenant_id", {"tenant_id": effective}
        return "true", {}

    def search_entities(
        self,
        keyword: str,
        limit: int = 20,
        tenant_id: Optional[str] = None,
    ) -> List[dict]:
        """Search entities by canonical name, aliases, or description within the tenant."""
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
                      OR ANY(a IN COALESCE(e.aliases, []) WHERE toLower(a) CONTAINS toLower($keyword))
                  )
                WITH e,
                     CASE
                         WHEN toLower(e.name) = toLower($keyword) THEN 0
                         WHEN toLower(e.name) STARTS WITH toLower($keyword) THEN 1
                         WHEN toLower(e.name) CONTAINS toLower($keyword) THEN 2
                         WHEN ANY(a IN COALESCE(e.aliases, []) WHERE toLower(a) CONTAINS toLower($keyword)) THEN 3
                         ELSE 4
                     END AS match_rank
                ORDER BY match_rank ASC, size(e.name) ASC, e.name ASC
                RETURN e.name AS name,
                       COALESCE(e.type, 'Concept') AS type,
                       COALESCE(e.description, '') AS description,
                       COALESCE(e.aliases, []) AS aliases,
                       COALESCE(e.attributes_json, '') AS attributes_json
                LIMIT $limit
                """,
                keyword=keyword,
                limit=safe_limit,
                **extra,
            )
            items = []
            for record in result:
                rec = dict(record)
                rec["attributes"] = _parse_attrs_json(rec.pop("attributes_json", ""))
                items.append(rec)
            return items

    def context_for_query(self, query: str, keywords: List[str], tenant_id: str) -> GraphQueryResult:
        """Resolve mentions and rank a bounded, tenant-scoped neighborhood."""
        from decision_client import relationship_intent

        kinship = relationship_intent(query) == "kinship"
        if not tenant_id:
            return GraphQueryResult()
        with self._get_driver().session() as session:
            rows = session.run("""
                MATCH (e:Entity {tenant_id:$t})
                WITH e, toLower(e.name) AS name,
                     [a IN coalesce(e.aliases,[]) WHERE size(a)>1 AND NOT toLower(a) IN $generic | toLower(a)] AS aliases
                WITH e, name, CASE
                     WHEN size(name)>1 AND $q CONTAINS name THEN 0
                     WHEN any(a IN aliases WHERE $q CONTAINS a) THEN 1
                     WHEN any(k IN $keys WHERE name CONTAINS k OR any(a IN aliases WHERE a CONTAINS k)) THEN 2
                     WHEN any(k IN $keys WHERE toLower(coalesce(e.description,'')) CONTAINS k) THEN 3
                     ELSE 4 END AS priority
                WHERE priority < 4
                RETURN e.name AS name, coalesce(e.type,'Concept') AS type,
                       coalesce(e.description,'') AS description, coalesce(e.aliases,[]) AS aliases,
                       e.attributes_json AS attributes_json, priority
                ORDER BY priority ASC, size(e.name) DESC, e.name LIMIT 10
                """, t=tenant_id, q=query.lower(), keys=[k.lower() for k in keywords[:6]],
                generic=list(_GENERIC_ROLE_ALIASES))
            entities = []
            for row in rows:
                item = dict(row)
                priority = item.pop("priority")
                if entities and priority > 1 and entities[0]["mentioned"]:
                    break
                item["mentioned"] = priority <= 1
                item["aliases"] = [a for a in item["aliases"] if a.casefold() not in _GENERIC_ROLE_ALIASES]
                item["attributes"] = _parse_attrs_json(item.pop("attributes_json", None))
                entities.append(item)
            if not entities:
                return GraphQueryResult()
            names = [item["name"] for item in entities]
            rows = session.run("""
                UNWIND $names AS name
                CALL (name) {
                    MATCH (e:Entity {tenant_id:$t, name:name})-[r:RELATES]-(o:Entity {tenant_id:$t})
                    WHERE coalesce(r.tenant_id,$t) = $t
                    RETURN r ORDER BY o.name IN $names DESC, r.type IN $preferred DESC,
                        coalesce(r.confidence,0.85) DESC, r.type, o.name LIMIT 32
                }
                WITH DISTINCT r
                RETURN startNode(r).name AS source, endNode(r).name AS target, r.type AS relation,
                       left(coalesce(r.description,''),240) AS description,
                       coalesce(r.confidence,0.85) AS confidence, coalesce(r.sources,[r.source]) AS sources
                """, t=tenant_id, names=names, preferred=list(_FAMILY_TYPES) if kinship else [])
            relations = _rank_query_relations([dict(row) for row in rows], set(names), kinship)
            return GraphQueryResult(entities=entities, relations=relations)

    def get_entity_relations(
        self,
        entity_name: str,
        tenant_id: Optional[str] = None,
    ) -> GraphQueryResult:
        """Get all incoming and outgoing relations for an entity in the tenant."""
        t_e, extra = self._tenant_filter("e", tenant_id)
        t_other, _ = self._tenant_filter("other", tenant_id)
        driver = self._get_driver()
        with driver.session() as session:
            out_result = session.run(
                f"""
                MATCH (e:Entity {{name: $name}})-[r:RELATES]->(other:Entity)
                WHERE ({t_e}) AND ({t_other})
                RETURN e.name AS source, r.type AS relation, other.name AS target,
                       COALESCE(r.description, '') AS rel_desc,
                       COALESCE(r.confidence, 0.85) AS confidence,
                       COALESCE(other.type, 'Concept') AS target_type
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
                       COALESCE(r.description, '') AS rel_desc,
                       COALESCE(r.confidence, 0.85) AS confidence,
                       COALESCE(other.type, 'Concept') AS source_type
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
        """Find shortest path between two entities within the tenant."""
        safe_depth = _validate_depth(max_depth)
        t_a, extra = self._tenant_filter("a", tenant_id)
        t_b, _ = self._tenant_filter("b", tenant_id)
        node_guard = "AND ALL(n IN nodes(path) WHERE n.tenant_id = $tenant_id)" if extra else ""

        driver = self._get_driver()
        with driver.session() as session:
            result = session.run(
                f"""
                MATCH (a:Entity {{name: $from_name}})
                WHERE ({t_a})
                WITH a
                MATCH (b:Entity {{name: $to_name}})
                WHERE ({t_b})
                MATCH path = shortestPath((a)-[:RELATES*1..{safe_depth}]-(b))
                WHERE true {node_guard}
                RETURN [n IN nodes(path) | {{name: n.name, type: COALESCE(n.type, 'Concept')}}] AS nodes,
                       [r IN relationships(path) | {{type: r.type,
                         source: startNode(r).name, target: endNode(r).name,
                         desc: COALESCE(r.description, ''), confidence: COALESCE(r.confidence, 0.85)}}] AS rels
                LIMIT 1
                """,
                from_name=from_entity,
                to_name=to_entity,
                **extra,
            )
            record = result.single()
            if record:
                for index, edge in enumerate(record["rels"]):
                    edge["direction"] = "forward" if edge["source"] == record["nodes"][index]["name"] else "reverse"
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
        """Get entity neighborhood within the tenant (for interactive expansion)."""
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
                WITH center, [center] + [n IN neighbors WHERE n IS NOT NULL] AS scope_nodes
                UNWIND scope_nodes AS nd
                WITH center, scope_nodes,
                     collect(DISTINCT {{
                         name: nd.name,
                         type: COALESCE(nd.type, 'Concept'),
                         description: COALESCE(nd.description, ''),
                         aliases: COALESCE(nd.aliases, []),
                         attributes_json: COALESCE(nd.attributes_json, ''),
                         source: COALESCE(nd.source, '')
                     }}) AS node_infos
                OPTIONAL MATCH (a:Entity)-[r:RELATES]->(b:Entity)
                WHERE a IN scope_nodes AND b IN scope_nodes
                RETURN node_infos,
                       collect(DISTINCT CASE WHEN a IS NOT NULL AND b IS NOT NULL AND r IS NOT NULL THEN {{
                           source: a.name,
                           source_type: COALESCE(a.type, 'Concept'),
                           relation: r.type,
                           description: COALESCE(r.description, ''),
                           confidence: COALESCE(r.confidence, 0.85),
                           target: b.name,
                           target_type: COALESCE(b.type, 'Concept')
                       }} END) AS raw_rels
                """,
                name=entity_name,
                **extra,
            )
            record = result.single()

        if not record:
            return GraphQueryResult()

        relations = [r for r in (record.get("raw_rels") or []) if r is not None]
        deg_map: Dict[str, int] = {}
        for rel in relations:
            deg_map[rel["source"]] = deg_map.get(rel["source"], 0) + 1
            deg_map[rel["target"]] = deg_map.get(rel["target"], 0) + 1

        entities = []
        for nd in (record.get("node_infos") or []):
            if not nd or not nd.get("name"):
                continue
            entities.append({
                "name": nd["name"],
                "type": nd.get("type") or "Concept",
                "description": nd.get("description") or "",
                "aliases": nd.get("aliases") or [],
                "attributes": _parse_attrs_json(nd.get("attributes_json", "")),
                "source": nd.get("source") or "",
                "degree": deg_map.get(nd["name"], 0),
            })

        return GraphQueryResult(entities=entities, relations=relations)

    def get_graph_data(
        self,
        limit: int = 120,
        source: Optional[str] = None,
        entity_type: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> dict:
        """Fetch full-graph visualization payload (single-pass, zero N+1 queries)."""
        safe_limit = max(1, min(int(limit or 120), 500))
        t_e, extra = self._tenant_filter("e", tenant_id)
        filters = [f"({t_e})"]
        params = dict(extra)
        params["limit"] = safe_limit

        if source:
            filters.append("(e.source = $source OR $source IN COALESCE(e.sources, []))")
            params["source"] = source
        if entity_type:
            filters.append("e.type = $entity_type")
            params["entity_type"] = entity_type

        where_clause = " AND ".join(filters)
        edge_guard = "AND (r.source=$source OR $source IN coalesce(r.sources, []))" if source else ""

        driver = self._get_driver()

        with driver.session() as session:
            node_rows = session.run(
                f"""
                MATCH (e:Entity)
                WHERE {where_clause}
                OPTIONAL MATCH (e)-[r:RELATES]-(other:Entity)
                WHERE ({self._tenant_filter("other", tenant_id)[0]}) {edge_guard}
                WITH e, count(r) AS degree
                ORDER BY degree DESC, e.name ASC
                LIMIT $limit
                RETURN e.name AS name,
                       COALESCE(e.type, 'Concept') AS type,
                       COALESCE(e.description, '') AS description,
                       COALESCE(e.aliases, []) AS aliases,
                       COALESCE(e.attributes_json, '') AS attributes_json,
                       COALESCE(e.source, '') AS source, coalesce(e.sources,[e.source]) AS sources,
                       e.evidence_json AS evidence_json, degree
                """,
                **params,
            )
            nodes = []
            node_names = []
            for rec in node_rows:
                item = dict(rec)
                item["attributes"] = _parse_attrs_json(item.pop("attributes_json", ""))
                nodes.append(graph_store.public_evidence(item, source))
                node_names.append(item["name"])

            edges = []
            if node_names:
                t_a, _ = self._tenant_filter("a", tenant_id)
                t_b, _ = self._tenant_filter("b", tenant_id)
                edge_rows = session.run(
                    f"""
                    MATCH (a:Entity)-[r:RELATES]->(b:Entity)
                    WHERE ({t_a}) AND ({t_b})
                      AND a.name IN $names AND b.name IN $names {edge_guard}
                    RETURN a.name AS source,
                           b.name AS target,
                           r.type AS relation,
                           COALESCE(r.description, '') AS description,
                           COALESCE(r.confidence, 0.85) AS confidence,
                           coalesce(r.sources,[r.source]) AS sources, r.evidence_json AS evidence_json
                    LIMIT $edge_limit
                    """,
                    names=node_names,
                    edge_limit=safe_limit * 8,
                    **params,
                )
                edges = [graph_store.public_evidence(dict(rec), source, edge=True) for rec in edge_rows]

        return {
            "entities": nodes,
            "relations": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        }

    def list_sources(self, tenant_id: Optional[str] = None) -> List[dict]:
        """List distinct document sources ingested into the tenant's graph."""
        t_e, extra = self._tenant_filter("e", tenant_id)
        driver = self._get_driver()
        with driver.session() as session:
            rows = session.run(
                f"""
                MATCH (e:Entity)
                WHERE ({t_e})
                UNWIND CASE WHEN size(coalesce(e.sources, [])) > 0 THEN e.sources
                       ELSE [coalesce(e.source,'unknown')] END AS source
                WITH source, count(DISTINCT e) AS entity_count
                ORDER BY entity_count DESC, source ASC
                RETURN source, entity_count
                """,
                **extra,
            )
            return [dict(r) for r in rows]

    def delete_source(self, source: str, tenant_id: Optional[str] = None) -> dict:
        """Withdraw one source and recompute facts from remaining evidence."""
        return graph_store.remove_source(self._get_driver(), tenant_id or self.tenant_id, source)

    def clear_tenant_graph(self, tenant_id: str) -> dict:
        return graph_store.clear_graph(self._get_driver(), tenant_id)

    def revision(self, tenant_id: str) -> str:
        return graph_store.revision(self._get_driver(), tenant_id)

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
                f"MATCH (e:Entity) WHERE ({t_e}) RETURN COALESCE(e.type, 'Concept') AS type, count(*) AS cnt ORDER BY cnt DESC",
                **extra,
            )
            types = {r["type"]: r["cnt"] for r in type_counts}

        return {
            "total_entities": entity_count,
            "total_relations": relation_count,
            "entity_types": types,
        }

    # --- Entity Deduplication (Zero N+1, Strictly Tenant-Scoped) ----------

    def scan_duplicate_entities(
        self,
        tenant_id: Optional[str] = None,
        min_similarity: float = 0.78,
        max_results: int = 50,
    ) -> List[dict]:
        """Scan for potential duplicate entities using an inverted character index."""
        t_e, extra = self._tenant_filter("e", tenant_id)
        t_other, _ = self._tenant_filter("other", tenant_id)
        driver = self._get_driver()

        with driver.session() as session:
            rows = session.run(
                f"""
                MATCH (e:Entity)
                WHERE ({t_e})
                OPTIONAL MATCH (e)-[r:RELATES]-(other:Entity)
                WHERE ({t_other})
                RETURN e.name AS name,
                       COALESCE(e.type, 'Concept') AS type,
                       COALESCE(e.description, '') AS description,
                       COALESCE(e.aliases, []) AS aliases,
                       count(r) AS rel_count, collect(DISTINCT other.name) AS neighbors
                ORDER BY rel_count DESC, e.name ASC
                """,
                **extra,
            )
            entities = [dict(r) for r in rows]

        if len(entities) < 2:
            return []

        neighbors = {e["name"]: set(e.pop("neighbors", ())) for e in entities}
        exact_buckets: Dict[str, List[int]] = {}
        char_buckets: Dict[str, List[int]] = {}
        for idx, ent in enumerate(entities):
            keys = [_normalize_entity_key(ent["name"])] + [
                _normalize_entity_key(a) for a in (ent.get("aliases") or [])
                if a and a.strip().casefold() not in _GENERIC_ROLE_ALIASES
            ]
            seen_chars = set()
            for k in dict.fromkeys(keys):
                if k:
                    exact_buckets.setdefault(k, []).append(idx)
                for ch in k:
                    if ch not in seen_chars:
                        seen_chars.add(ch)
                        char_buckets.setdefault(ch, []).append(idx)

        candidate_pairs = set()
        # Preserve exact name / alias matches even when all their characters are frequent.
        for idx, ent in enumerate(entities):
            for other in exact_buckets.get(_normalize_entity_key(ent["name"]), ()):
                if idx != other:
                    candidate_pairs.add((min(idx, other), max(idx, other)))
        for idxs in char_buckets.values():
            if len(idxs) > 250:
                continue
            for pos_a in range(len(idxs)):
                i = idxs[pos_a]
                for pos_b in range(pos_a + 1, len(idxs)):
                    j = idxs[pos_b]
                    candidate_pairs.add((i, j) if i < j else (j, i))

        results: List[dict] = []
        for i, j in candidate_pairs:
            e1, e2 = entities[i], entities[j]
            # Skip pairs of incompatible entity types (e.g. Character vs Place/Event)
            if e1.get("type") and e2.get("type") and e1["type"] != e2["type"]:
                continue
            score, match_type = compute_entity_similarity(
                e1["name"], e2["name"], e1.get("aliases"), e2.get("aliases")
            )
            if score >= min_similarity:
                if e2["rel_count"] > e1["rel_count"]:
                    e1, e2 = e2, e1
                results.append({
                    "entity1": e1,
                    "entity2": e2,
                    "similarity_score": score,
                    "match_type": match_type,
                    "connected": e2["name"] in neighbors[e1["name"]],
                })

        results.sort(key=lambda item: (-item["similarity_score"], -item["entity1"]["rel_count"]))
        return results[:max_results]

    @staticmethod
    def confirm_duplicate_with_llm(entity1: dict, entity2: dict) -> dict:
        """Ask the configured model or decision service. Abstain on invalid results."""
        from azure_client import chat_completion, is_configured
        from decision_client import decide_entity_duplicate

        c1, c2 = int(entity1.get("rel_count", 0)), int(entity2.get("rel_count", 0))
        n1, n2 = str(entity1.get("name", "")), str(entity2.get("name", ""))
        suggested_default = n1 if (c1, len(n1)) >= (c2, len(n2)) else n2

        if is_configured():
            # Omit raw aliases so polluted aliases never cause circular confirmation
            prompt = f"""你是知识图谱实体消歧专家。请严格根据【名称】和【描述】判断以下两个实体是否指代完全同一个真实个体/地点/事件/组织。

实体 A：
- 名称：{n1}
- 类型：{entity1.get('type', '未知')}
- 描述：{(entity1.get('description') or '无')[:240]}
- 关联边数：{c1}

实体 B：
- 名称：{n2}
- 类型：{entity2.get('type', '未知')}
- 描述：{(entity2.get('description') or '无')[:240]}
- 关联边数：{c2}

判定规则：
1. 只有明确指代同一人/同一地点/同一事物（学名与乳名、绰号与本名、OCR错别字、同一实体的简称与全称）时，are_duplicates=true。
2. 以下情况必须判为 false：不同人物（父子、婆媳、兄弟、夫妻、师徒、上下级）、相近但不同地名（村庄 vs 附近小镇、行政县 vs 河川）、母组织与下属分支（政党 vs 游击队、团 vs 营）、或描述矛盾/证据不足的泛称。
3. 若为 true，suggested_name 优先保留更正式、无错别字且边数更高的名称。

请仅返回合法 JSON：
{{
  "are_duplicates": true/false,
  "confidence": 0.0-1.0,
  "reasoning": "简明中文判断依据",
  "suggested_name": "{suggested_default}"
}}"""
            try:
                raw = chat_completion(
                    [{"role": "user", "content": prompt}],
                    max_tokens=300,
                    temperature=0.05,
                    response_format={"type": "json_object"},
                )
                return _dedup_verdict(_parse_json_object(raw), suggested_default)
            except Exception as exc:
                logger.warning("LLM dedup confirmation unavailable (%s)", type(exc).__name__)

        fast_verdict = decide_entity_duplicate(entity1, entity2)
        return fast_verdict if fast_verdict is not None else _inconclusive(suggested_default)

    @classmethod
    def confirm_duplicates_batch_with_llm(cls, pairs: List[dict], batch_size: int = 20) -> List[dict]:
        """Batch-disambiguate candidate entity pairs in a single LLM call per batch for speed & accuracy."""
        from azure_client import chat_completion, is_configured

        if not pairs:
            return []
        if not is_configured():
            return [cls.confirm_duplicate_with_llm(p["entity1"], p["entity2"]) for p in pairs]

        verdicts: List[dict] = []
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            items = []
            for local_idx, pair in enumerate(chunk, 1):
                e1, e2 = pair["entity1"], pair["entity2"]
                items.append({
                    "id": local_idx,
                    "type": e1.get("type") or e2.get("type") or "Entity",
                    "a": {
                        "name": e1.get("name", ""),
                        "rel_count": int(e1.get("rel_count", 0)),
                        "desc": (e1.get("description") or "")[:180],
                    },
                    "b": {
                        "name": e2.get("name", ""),
                        "rel_count": int(e2.get("rel_count", 0)),
                        "desc": (e2.get("description") or "")[:180],
                    },
                })

            prompt = (
                "你是知识图谱实体消歧专家。下面给出若干组同类型候选实体对。"
                "请严格根据实体的【名称】和【描述】判断它们是否指代【完全同一个真实个体/地点/事件/组织】。\n"
                "规则：\n"
                "1. 只有明确指代同一人/同一地点/同一事物（学名与乳名、绰号与本名、OCR错别字、简称与全称）时，are_duplicates=true。\n"
                "2. 以下必须判为 false：不同人物（父子、婆媳、兄弟、夫妻、师徒、上下级）、相近但不同地名（村庄 vs 附近小镇、行政县 vs 河川）、母组织与下属分支（政党 vs 游击队、团 vs 营）、描述矛盾或证据不足的泛称。\n"
                "3. 若为 true，suggested_name 选最正式、无错别字且 rel_count 更高的规范名。\n"
                '严格输出 JSON 数组，每个元素格式：{"id": 1, "are_duplicates": true/false, "confidence": 0.0~1.0, "suggested_name": "...", "reasoning": "简短中文理由"}\n\n'
                f"候选列表：\n{json.dumps(items, ensure_ascii=False)}"
            )
            parsed_map: Dict[int, dict] = {}
            try:
                raw = chat_completion(
                    [
                        {"role": "system", "content": "只输出合法 JSON 数组，不要输出 markdown 代码块或额外解释。"},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=max(1200, len(chunk) * 110),
                    temperature=0.05,
                )
                text = (raw or "").strip()
                if text.startswith("```"):
                    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
                m = re.search(r"\[.*\]", text, flags=re.DOTALL)
                arr = json.loads(m.group(0) if m else text)
                if isinstance(arr, list):
                    for item in arr:
                        if not isinstance(item, dict) or type(item.get("id")) is not int:
                            continue
                        idx_key = item["id"]
                        if not 1 <= idx_key <= len(chunk):
                            continue
                        if idx_key in parsed_map:
                            parsed_map[idx_key] = _inconclusive()
                            continue
                        try:
                            parsed_map[idx_key] = _dedup_verdict(item)
                        except ValueError:
                            parsed_map[idx_key] = _inconclusive()
            except Exception as e:
                logger.warning("Batch LLM dedup confirmation failed for slice %d..%d: %s", start, start + len(chunk), type(e).__name__)

            # Preserve alignment. A truncated batch must not fan out into
            # dozens of new model calls or reclassify a missing verdict.
            verdicts.extend(parsed_map.get(i) or _inconclusive() for i in range(1, len(chunk) + 1))

        return verdicts

    def dismiss_false_alias(self, tenant_id: str, entity1_name: str, entity2_name: str, *, actor_id=None) -> dict:
        changed = graph_store.dismiss_alias(self._get_driver(), tenant_id, entity1_name, entity2_name, actor_id)
        return {"success": changed, "entity1": entity1_name, "entity2": entity2_name,
                "message": "已移除相互误关联的别名。"}

    def merge_entities(self, surviving_name: str, merged_name: str, tenant_id: str,
                       merge_description: bool = True, new_name: Optional[str] = None,
                       preview: bool = False, *, automatic=False, actor_id=None) -> dict:
        return graph_store.merge(self._get_driver(), tenant_id, surviving_name, merged_name,
                                 merge_description, new_name, preview, automatic=automatic, actor_id=actor_id)

    def undo_merge(self, tenant_id: str, undo_id: str, *, actor_id=None) -> dict:
        return graph_store.undo_merge(self._get_driver(), tenant_id, undo_id, actor_id=actor_id)

    def auto_resolve_duplicates(
        self,
        tenant_id: str,
        min_similarity: float = 0.80,
        min_confidence: float = 0.85,
        max_merges: int = 20,
    ) -> dict:
        """Legacy entry point now produces a read-only preview. No implicit alias edits."""
        candidates = self.scan_duplicate_entities(
            tenant_id=tenant_id, min_similarity=min_similarity, max_results=max(max_merges * 2, 100),
        )
        proposals = []
        review = []
        queue = []
        for pair in candidates:
            left, right = pair["entity1"], pair["entity2"]
            if left["name"] == right["name"] or left.get("type") != right.get("type"):
                continue
            if pair.get("connected") or min(left["rel_count"], right["rel_count"]) >= 15:
                review.append({
                    "entity1": left["name"], "entity2": right["name"],
                    "reason": "两实体之间已有直接关系" if pair.get("connected") else "双方各有至少 15 条关系",
                })
                continue
            queue.append(pair)

        def decisions():
            for offset in range(0, len(queue), 20):
                if len(proposals) >= max_merges:
                    return
                batch = queue[offset:offset + 20]
                yield from zip(batch, self.confirm_duplicates_batch_with_llm(batch, batch_size=20))

        for pair, verdict in decisions():
            if len(proposals) >= max_merges:
                break
            left, right = pair["entity1"], pair["entity2"]
            if not verdict or verdict.get("skip"):
                review.append({
                    "entity1": left["name"], "entity2": right["name"],
                    "reason": "未获得有效的模型判定，请核对原文",
                })
                continue
            confidence = verdict["confidence"]
            if verdict["are_duplicates"] and confidence >= min_confidence:
                action = "merge"
                if (left["rel_count"], len(left["name"])) < (right["rel_count"], len(right["name"])):
                    left, right = right, left
            elif (pair["match_type"] == "alias" and not verdict["are_duplicates"] and confidence >= 0.85
                  and (left["name"] in right.get("aliases", []) or right["name"] in left.get("aliases", []))):
                action = "dismiss"
            else:
                continue
            proposals.append({
                "id": len(proposals), "action": action,
                "keep": left["name"], "drop": right["name"],
                "entity1": left, "entity2": right, "similarity": pair["similarity_score"],
                "confidence": round(confidence, 3), "reason": verdict.get("reasoning", ""),
            })
        return {
            "preview": True, "scanned_candidates": len(candidates),
            "proposals": proposals, "review": review,
            "merged_count": 0, "cleaned_aliases_count": 0, "merges": [], "cleaned_aliases": [],
            "skipped_count": len(candidates),
        }

    def apply_reviewed(self, tenant_id, actor_id, revision_id, actions):
        return graph_store.apply_reviewed(self._get_driver(), tenant_id, actor_id, revision_id, actions)

    def audit_ontology(self, tenant_id: str, ontology: Optional[Ontology] = None) -> dict:
        """Audit the tenant's Neo4j graph against its active Ontology schema."""
        active_ont = ontology or load_tenant_ontology(tenant_id)
        known_entity_types = {e.name for e in active_ont.entity_types}
        rel_defs = {r.name: r for r in active_ont.relation_types}

        driver = self._get_driver()
        with driver.session() as session:
            ent_rows = [
                dict(r)
                for r in session.run(
                    """
                    MATCH (e:Entity {tenant_id: $tenant_id})
                    RETURN COALESCE(e.type, 'Unknown') AS type, count(e) AS cnt
                    """,
                    tenant_id=tenant_id,
                )
            ]
            rel_rows = [
                dict(r)
                for r in session.run(
                    """
                    MATCH (a:Entity {tenant_id: $tenant_id})-[r:RELATES]->(b:Entity {tenant_id: $tenant_id})
                    RETURN a.name AS source, COALESCE(a.type, 'Unknown') AS source_type,
                           COALESCE(r.type, 'Unknown') AS relation,
                           b.name AS target, COALESCE(b.type, 'Unknown') AS target_type
                    """,
                    tenant_id=tenant_id,
                )
            ]

        total_entities = sum(r["cnt"] for r in ent_rows)
        unmodeled_entity_types = {r["type"]: r["cnt"] for r in ent_rows if r["type"] not in known_entity_types}
        compliant_entities = total_entities - sum(unmodeled_entity_types.values())

        total_relations = len(rel_rows)
        unmodeled_relation_types: Dict[str, int] = {}
        constraint_violations: List[dict] = []
        compliant_relations = 0

        for r in rel_rows:
            rdef = rel_defs.get(r["relation"])
            if rdef is None:
                unmodeled_relation_types[r["relation"]] = unmodeled_relation_types.get(r["relation"], 0) + 1
                continue
            domain_bad = bool(rdef.source_types and r["source_type"] not in rdef.source_types)
            range_bad = bool(rdef.target_types and r["target_type"] not in rdef.target_types)
            if domain_bad or range_bad:
                if len(constraint_violations) < 30:
                    constraint_violations.append({
                        "source": r["source"],
                        "source_type": r["source_type"],
                        "relation": r["relation"],
                        "target": r["target"],
                        "target_type": r["target_type"],
                        "expected_source_types": rdef.source_types,
                        "expected_target_types": rdef.target_types,
                    })
            else:
                compliant_relations += 1

        total_items = total_entities + total_relations
        score = round(((compliant_entities + compliant_relations) / total_items) * 100, 1) if total_items else 100.0

        return {
            "ontology_name": active_ont.name,
            "ontology_version": active_ont.version,
            "compliance_score": score,
            "total_entities": total_entities,
            "compliant_entities": compliant_entities,
            "total_relations": total_relations,
            "compliant_relations": compliant_relations,
            "unmodeled_entity_types": unmodeled_entity_types,
            "unmodeled_relation_types": unmodeled_relation_types,
            "constraint_violations": constraint_violations,
        }

    # --- Legacy Graphiti One-Click Migration ------------------------------

    def migrate_legacy_graphiti_data(
        self,
        tenant_id: str,
        from_group_id: str = "",
        ontology: Optional[Ontology] = None,
    ) -> dict:
        """Import legacy Graphiti nodes (``group_id``) & ``RELATES_TO`` edges into BY_RAG_V2."""
        active_ont = ontology or load_tenant_ontology(tenant_id)
        driver = self._get_driver()

        with driver.session() as session:
            legacy_nodes = [
                dict(r)
                for r in session.run(
                    """
                    MATCH (e:Entity)
                    WHERE e.tenant_id IS NULL
                      AND COALESCE(e.group_id, '') = $group_id
                      AND e.name IS NOT NULL
                    RETURN e.name AS name,
                           COALESCE(e.type, '') AS type,
                           COALESCE(e.labels, []) AS labels,
                           COALESCE(e.summary, e.description, '') AS description
                    """,
                    group_id=from_group_id,
                )
            ]
            legacy_edges = [
                dict(r)
                for r in session.run(
                    """
                    MATCH (a:Entity)-[r:RELATES_TO|RELATES]->(b:Entity)
                    WHERE a.tenant_id IS NULL AND b.tenant_id IS NULL
                      AND COALESCE(a.group_id, '') = $group_id
                      AND COALESCE(b.group_id, '') = $group_id
                      AND a.name IS NOT NULL AND b.name IS NOT NULL
                    RETURN a.name AS source,
                           b.name AS target,
                           COALESCE(r.name, r.type, 'RELATED_TO') AS relation,
                           COALESCE(r.fact, r.description, '') AS description
                    """,
                    group_id=from_group_id,
                )
            ]

        if not legacy_nodes and not legacy_edges:
            return {
                "migrated_entities": 0,
                "migrated_relations": 0,
                "from_group_id": from_group_id,
                "message": f"未在 Neo4j 中发现 group_id='{from_group_id}' 的旧 Graphiti 数据。",
            }

        raw_entities = []
        for n in legacy_nodes:
            non_generic = [lbl for lbl in (n.get("labels") or []) if lbl != "Entity"]
            raw_type = (n.get("type") or "").strip() or (non_generic[0] if non_generic else "Concept")
            raw_entities.append({
                "name": n["name"],
                "type": raw_type,
                "description": n.get("description", ""),
            })

        norm_ents, norm_rels, warnings = active_ont.validate_and_normalize(raw_entities, legacy_edges)
        extraction = ExtractionResult(
            entities=[
                Entity(name=e["name"], type=e["type"], description=e.get("description", ""))
                for e in norm_ents
            ],
            relations=[
                Relation(
                    source=r["source"],
                    target=r["target"],
                    relation=r["relation"],
                    description=r.get("description", ""),
                    confidence=r.get("confidence", 0.85),
                )
                for r in norm_rels
            ],
        )

        builder = GraphBuilder(self.neo4j_uri, self.neo4j_user, self.neo4j_password, ontology=active_ont)
        builder._driver = self._get_driver()
        ent_cnt, rel_cnt = builder._write_to_neo4j(
            extraction,
            source=f"legacy_graphiti:{from_group_id or 'default'}",
            tenant_id=tenant_id,
            ontology=active_ont,
        )

        return {
            "migrated_entities": ent_cnt,
            "migrated_relations": rel_cnt,
            "from_group_id": from_group_id,
            "ontology_warnings": warnings[:20],
            "message": f"成功从旧 Graphiti (group_id='{from_group_id}') 迁移 {ent_cnt} 个实体、{rel_cnt} 条关系。",
        }

    def close(self):
        if self._driver and self._owns_driver:
            self._driver.close()
        self._driver = None
