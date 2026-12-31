"""FastAPI service for the multi-tenant Hybrid RAG + Knowledge Graph system.

Provides JWT authentication, strict per-tenant isolation across vector/BM25
corpora and Neo4j knowledge graphs, corpus management endpoints, Prometheus/JSON
metrics, and an integrated zero-build Web Console served at ``/``.
"""

import asyncio
import json
import os
import re
import shutil
import tempfile
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, List, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form, Query, status, Request
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dotenv import load_dotenv

# Rate limiting (optional - graceful fallback if not installed)
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    RATE_LIMITING_ENABLED = True
except ImportError:
    RATE_LIMITING_ENABLED = False

    def get_remote_address(request: Request) -> str:
        """Minimal stand-in for slowapi's helper when the package is not installed."""
        client = getattr(request, "client", None)
        return getattr(client, "host", None) or "127.0.0.1"

import auth
from auth import (
    Token,
    UserCreate,
    TenantUserCreate,
    UserPublic,
    get_current_user,
)
from core_logic import (
    handle_query_pipeline,
    handle_document_processing_pipeline,
    verify_data_consistency_core,
    get_tenant_corpus_stats,
    clear_tenant_corpus,
    get_previous_questions,
    stream_query_documents,
)
from job_queue import JobQueueFullError, job_queue, NODE_ID
from metrics import metrics, track_request_time
from ontology import (
    Ontology,
    load_tenant_ontology,
    save_tenant_ontology,
    list_ontology_presets,
    apply_preset_to_tenant,
    suggest_ontology_from_text,
)
from runtime_cache import runtime_cache

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

# File upload limits
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE_MB", "30")) * 1024 * 1024  # 30MB default
_NEO4J_DEFAULTS = lambda: (  # noqa: E731
    os.getenv("NEO4J_URI", "bolt://localhost:7687"),
    os.getenv("NEO4J_USER", "neo4j"),
    os.getenv("NEO4J_PASSWORD", "password"),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Refuse unsafe multi-worker launches before serving anything.
    from startup_guards import enforce_multi_process_safety
    enforce_multi_process_safety()

    # Ensure the auth tables exist before any request is served.
    auth.init_db()
    try:
        metrics.active_tenants.set(auth.count_tenants())
    except Exception:
        pass
    yield
    try:
        from graph_builder import close_all_neo4j_drivers
        close_all_neo4j_drivers()
    except Exception:
        pass


app = FastAPI(
    title="BY_RAG_V2 — Unified Hybrid RAG, Ontology & Knowledge Graph API",
    description="Multi-tenant Hybrid RAG (Q2Q + Vector + Bilingual BM25 + RRF) + Ontology-powered Knowledge Graph API.",
    version="2.2.0",
    lifespan=lifespan,
)

# Setup rate limiting if available (can be disabled via DISABLE_RATE_LIMIT=1)
_rate_limit_active = RATE_LIMITING_ENABLED and os.getenv("DISABLE_RATE_LIMIT", "0") != "1"
def _rate_limit_key(request: Request) -> str:
    """Rate-limit key: the authenticated tenant when a valid JWT is present, else the client IP.

    Keying by tenant avoids throttling every user behind one NAT/proxy IP, while
    unauthenticated endpoints (register / login) still fall back to the IP.
    """
    header = request.headers.get("Authorization") or ""
    if header.lower().startswith("bearer "):
        try:
            payload = auth.decode_access_token(header[7:].strip())
            tenant_id = payload.get("tenant_id")
            if tenant_id:
                return f"tenant:{tenant_id}"
        except Exception:  # noqa: BLE001 - invalid/expired token -> fall back to IP
            pass
    return f"ip:{get_remote_address(request)}"


if _rate_limit_active:
    limiter = Limiter(key_func=_rate_limit_key)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    logger.info("Rate limiting enabled")
else:
    limiter = None
    if not RATE_LIMITING_ENABLED:
        logger.warning("Rate limiting not available (slowapi not installed)")


def _rate_limit(rule: str):
    """Apply slowapi limit when active; no-op decorator otherwise."""
    if limiter is not None:
        return limiter.limit(rule)
    return lambda fn: fn


# Configure CORS
allowed_origins = os.getenv("ALLOWED_ORIGINS", "").split(",")
allowed_origins = [o.strip() for o in allowed_origins if o.strip()]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )
    logger.info("CORS enabled for origins: %s", allowed_origins)

# Mount built-in static web console assets if present
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _generate_error_id() -> str:
    """Generate a short error ID for tracking."""
    return uuid.uuid4().hex[:8]


def _safe_error_response(status_code: int, error_id: str, user_message: str) -> HTTPException:
    """Create a safe error response that doesn't leak internal details."""
    return HTTPException(
        status_code=status_code,
        detail=f"{user_message} (Reference: {error_id})"
    )


# --- Web Console root route -----------------------------------------------
@app.get("/", include_in_schema=False)
def serve_web_console():
    """Serve the integrated Web Console UI."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path)
    return PlainTextResponse("BY_RAG_V2 API is running. Visit /docs for OpenAPI documentation.")


# --- Pydantic models ------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    message: str
    core_logic_report: List[str] = []


class QueryRequest(BaseModel):
    # Unknown fields (e.g. legacy ``vectorizer_params``) are rejected outright so a
    # client can never inject embedding endpoints or API keys (SSRF / key exfiltration).
    model_config = ConfigDict(extra="forbid")

    question: str = Field(..., min_length=1, max_length=4000)
    use_bm25: Optional[bool] = False
    use_graph: Optional[bool] = False
    use_rerank: Optional[bool] = None
    auto_route: Optional[bool] = False
    check_groundedness: Optional[bool] = False
    top_k: Optional[int] = Field(default=None, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank.")
        return cleaned


class DocumentSource(BaseModel):
    id: Optional[str] = None
    text: str
    source: Optional[str] = None
    distance: Optional[float] = None
    question_distance: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    matched_via: Optional[List[str]] = None


class QueryResponse(BaseModel):
    answer: str
    source_documents: List[DocumentSource] = []
    related_questions: Optional[List[Dict]] = None
    graph_context: Optional[Dict] = None
    graph_enhanced: Optional[bool] = None
    routing_decision: Optional[Dict] = None
    groundedness: Optional[Dict] = None
    cache_hit: Optional[bool] = None
    latency_ms: Optional[float] = None
    error: Optional[str] = None


class UrlBuildRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=2048)
    chunk_sizes: str = Field(default="1000", max_length=64)
    use_bm25: bool = True
    also_build_graph: bool = False


class OntologySuggestRequest(BaseModel):
    sample_text: str = Field(..., min_length=20, max_length=20000)
    domain_hint: str = ""


class DedupConfirmRequest(BaseModel):
    entity1: Dict[str, Any]
    entity2: Dict[str, Any]


class DedupMergeRequest(BaseModel):
    surviving_name: str = Field(..., min_length=1, max_length=256)
    merged_name: str = Field(..., min_length=1, max_length=256)
    merge_description: bool = True
    new_name: Optional[str] = None


class LegacyMigrateRequest(BaseModel):
    from_group_id: str = ""


class BuildResponse(BaseModel):
    status: str
    detail: Optional[Dict] = None


class CorpusStatsResponse(BaseModel):
    tenant_id: str
    ready: bool
    files: List[str] = []
    file_count: int = 0
    total_chunks: int = 0
    total_questions: int = 0
    bm25_available: bool = False
    sample_questions: List[str] = []


class QuestionsResponse(BaseModel):
    questions: List[str] = []
    total: int = 0


class TenantMemberPublic(BaseModel):
    id: int
    username: str
    tenant_id: str
    is_active: bool
    created_at: Optional[str] = None


class TenantUsersResponse(BaseModel):
    tenant_id: str
    tenant_name: Optional[str] = None
    users: List[TenantMemberPublic] = []


# --- Default vectorizer configuration -------------------------------------
def _default_local_params() -> Dict:
    return {
        "model_type": "local",
        "model_name": os.getenv("DEFAULT_LOCAL_MODEL_NAME", "all-MiniLM-L6-v2"),
        "device": os.getenv("DEFAULT_LOCAL_DEVICE", "cpu"),
    }


def _default_azure_params() -> Dict:
    return {
        "model_type": "azure_openai",
        "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
        "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2023-05-15"),
        "embedding_model": os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002"),
    }


def _default_openai_compatible_embedding_params() -> Dict:
    return {
        "model_type": "openai_compatible",
        "api_base": os.getenv("EMBEDDING_BASE_URL"),
        "api_key": os.getenv("EMBEDDING_API_KEY", ""),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "jinaai/jina-embeddings-v5-omni-small"),
        "query_prefix": os.getenv("EMBEDDING_QUERY_PREFIX", ""),
    }


def resolve_vectorizer_params() -> Dict:
    """Returns the server-configured vectorizer params.

    Endpoint / credential fields are never accepted from clients; only the
    server's own environment configuration is used.
    """
    # Prefer explicit OpenAI-compatible remote embedding server (e.g., Jina v5)
    if os.getenv("EMBEDDING_BASE_URL"):
        return _default_openai_compatible_embedding_params()

    if os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY"):
        params = _default_azure_params()
        required = ["api_key", "api_base", "api_version", "embedding_model"]
        missing = [k for k in required if not params.get(k)]
        if missing:
            raise HTTPException(
                status_code=500,
                detail=(
                    "Default Azure OpenAI configuration is incomplete. "
                    f"Missing: {', '.join(missing)}. "
                    "Check API key, endpoint, version, and model name in environment variables."
                ),
            )
        return params

    return _default_local_params()


# --- Auth endpoints -------------------------------------------------------
@app.post("/api/auth/register", response_model=UserPublic, status_code=201)
@_rate_limit("20/minute")
def register(request: Request, payload: UserCreate):
    """Public self-registration. Always creates a brand-new tenant."""
    try:
        user = auth.create_user(
            username=payload.username,
            password=payload.password,
            tenant_id=None,  # ignore any client-supplied tenant_id
            tenant_name=payload.tenant_name,
        )
        metrics.active_tenants.set(auth.count_tenants())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return UserPublic(**user)


@app.post("/api/tenant/users", response_model=UserPublic, status_code=201)
@_rate_limit("20/minute")
def add_tenant_user(request: Request,
                    payload: TenantUserCreate,
                    current_user: UserPublic = Depends(get_current_user)):
    """Adds a new user to the authenticated caller's own tenant."""
    try:
        user = auth.create_user(
            username=payload.username,
            password=payload.password,
            tenant_id=current_user.tenant_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return UserPublic(**user)


@app.get("/api/tenant/users", response_model=TenantUsersResponse)
def list_tenant_users_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """Lists members belonging to the authenticated caller's tenant."""
    tenant_info = auth.get_tenant_info(current_user.tenant_id) or {}
    users = auth.list_tenant_users(current_user.tenant_id)
    return TenantUsersResponse(
        tenant_id=current_user.tenant_id,
        tenant_name=tenant_info.get("name"),
        users=[TenantMemberPublic(**u) for u in users],
    )


@app.post("/api/auth/token", response_model=Token)
@_rate_limit("30/minute")
def login(request: Request, form_data: OAuth2PasswordRequestForm = Depends()):
    """OAuth2 password-flow login that returns a JWT access token."""
    user = auth.authenticate_user(form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = auth.create_access_token(
        data={"sub": user["username"], "tenant_id": user["tenant_id"]}
    )
    return Token(access_token=access_token)


@app.get("/api/me", response_model=UserPublic)
def read_me(current_user: UserPublic = Depends(get_current_user)):
    """Returns the authenticated user's profile."""
    return current_user


# --- Health & Metrics -----------------------------------------------------
@app.get("/api/health", response_model=HealthResponse)
def health_check():
    """Lightweight liveness check. Does not require authentication."""
    return HealthResponse(
        status="ok",
        message="API is healthy.",
        core_logic_report=[],
    )


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics():
    """Prometheus metrics endpoint for monitoring."""
    return metrics.to_prometheus_format()


@app.get("/api/metrics")
def metrics_json():
    """JSON metrics endpoint for debugging and dashboard."""
    return metrics.to_json()


@app.get("/api/consistency", response_model=HealthResponse)
def consistency_check(current_user: UserPublic = Depends(get_current_user)):
    """Reports data-consistency for the authenticated user's tenant."""
    report = verify_data_consistency_core(current_user.tenant_id)
    if any("Warning:" in item or "Error:" in item for item in report):
        message = "Tenant data reported consistency issues."
    else:
        message = "Tenant data looks consistent."
    return HealthResponse(status="ok", message=message, core_logic_report=report)


# --- Corpus management (auth + tenant scoped) -----------------------------
@app.get("/api/corpus/stats", response_model=CorpusStatsResponse)
def corpus_stats_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """Returns indexed corpus statistics and file list for the caller's tenant."""
    return CorpusStatsResponse(**get_tenant_corpus_stats(current_user.tenant_id))


@app.get("/api/questions", response_model=QuestionsResponse)
def suggested_questions_endpoint(
    limit: int = Query(default=20, ge=1, le=200),
    current_user: UserPublic = Depends(get_current_user),
):
    """Returns auto-generated questions from the caller's indexed corpus."""
    questions = get_previous_questions(current_user.tenant_id)
    return QuestionsResponse(questions=questions[:limit], total=len(questions))


@app.delete("/api/corpus")
def clear_corpus_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """Clears the caller's indexed vectors, BM25 model, and uploaded files.

    The tenant's Ontology (``ontology.json``) and in-flight job staging are kept.
    """
    return clear_tenant_corpus(current_user.tenant_id)


# --- Query (auth + tenant scoped) -----------------------------------------
@app.post("/api/query", response_model=QueryResponse)
@_rate_limit("60/minute")
def query_endpoint(
    request: Request,
    payload: QueryRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Submits a question against the authenticated tenant's corpus."""
    q_start = time.perf_counter()
    with track_request_time("query"):
        vectorizer_params = resolve_vectorizer_params()

        pipeline_kwargs = {
            "tenant_id": current_user.tenant_id,
            "user_query_text": payload.question,
            "vectorizer_config": vectorizer_params,
            "use_bm25_flag": payload.use_bm25,
            "use_graph": payload.use_graph,
        }
        if payload.top_k is not None:
            pipeline_kwargs["top_k"] = payload.top_k
        if payload.use_rerank is not None:
            pipeline_kwargs["use_rerank"] = payload.use_rerank
        if payload.auto_route:
            pipeline_kwargs["auto_route"] = True
        if payload.check_groundedness:
            pipeline_kwargs["check_groundedness_flag"] = True

        try:
            result = handle_query_pipeline(**pipeline_kwargs)
        except Exception:  # noqa: BLE001
            error_id = _generate_error_id()
            logger.exception("[%s] Unhandled exception in query pipeline", error_id)
            # track_request_time counts the error once on raised exception.
            raise _safe_error_response(500, error_id, "An internal error occurred")

        if result.get("error"):
            error_msg = result["error"]
            if "Missing required files" in error_msg:
                raise HTTPException(status_code=400, detail=error_msg)
            error_id = _generate_error_id()
            logger.error("[%s] Query error: %s", error_id, error_msg)
            raise _safe_error_response(500, error_id, "Query processing failed")

        source_docs_api = []
        for doc_data in result.get("related_documents", []) or []:
            source_docs_api.append(
                DocumentSource(
                    id=doc_data.get("doc_id") or doc_data.get("id"),
                    text=doc_data.get("text", ""),
                    source=doc_data.get("source"),
                    distance=doc_data.get("distance"),
                    question_distance=doc_data.get("question_distance"),
                    bm25_score=doc_data.get("bm25_score"),
                    rrf_score=doc_data.get("rrf_score"),
                    rerank_score=doc_data.get("rerank_score"),
                    matched_via=doc_data.get("matched_via"),
                )
            )

        metrics.retrieval_results_count.observe(len(source_docs_api))
        latency_ms = round((time.perf_counter() - q_start) * 1000, 1)

        return QueryResponse(
            answer=result.get("answer", "No answer found."),
            source_documents=source_docs_api,
            related_questions=result.get("related_questions"),
            graph_context=result.get("graph_context"),
            graph_enhanced=result.get("graph_enhanced"),
            routing_decision=result.get("routing_decision"),
            groundedness=result.get("groundedness"),
            cache_hit=result.get("cache_hit"),
            latency_ms=latency_ms,
        )


@app.post("/api/query/stream")
@_rate_limit("60/minute")
def query_stream_endpoint(
    request: Request,
    payload: QueryRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Low-TTFT Server-Sent Events (SSE) streaming Q&A endpoint."""
    vectorizer_params = resolve_vectorizer_params()
    top_k = payload.top_k if payload.top_k is not None else 5

    def _event_generator():
        q_start = time.perf_counter()
        metrics.request_total.inc()
        metrics.active_requests.inc()
        try:
            for item in stream_query_documents(
                tenant_id=current_user.tenant_id,
                user_query=payload.question,
                vectorizer_params=vectorizer_params,
                use_bm25=bool(payload.use_bm25),
                use_graph=bool(payload.use_graph),
                top_k=top_k,
                use_rerank=payload.use_rerank,
                auto_route=bool(payload.auto_route),
                check_groundedness_flag=bool(payload.check_groundedness),
            ):
                event_name = item["event"]
                data = dict(item["data"])
                if event_name == "done":
                    data["latency_ms"] = round((time.perf_counter() - q_start) * 1000, 1)
                yield f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        except Exception:
            metrics.request_errors.inc()
            err_id = _generate_error_id()
            logger.exception("[%s] Streaming query failed", err_id)
            yield f"event: error\ndata: {json.dumps({'detail': f'Streaming failed (Reference: {err_id})'})}\n\n"
        finally:
            metrics.request_duration.observe(time.perf_counter() - q_start)
            metrics.active_requests.dec()

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# --- Build / ingest (auth + tenant scoped) --------------------------------
_SUPPORTED_EXTENSIONS = {".csv", ".pdf", ".docx", ".txt", ".md"}
# Extensions whose file size bounds the extracted text size (PDF/DOCX are compressed).
_PLAIN_TEXT_EXTENSIONS = {".csv", ".txt", ".md"}

# Chunking bounds: each size must be an ASCII integer within [MIN, MAX] and at most
# MAX_CHUNK_SIZES distinct sizes are accepted per request. The total number of new
# chunks per build (each costs one LLM question-generation call) is additionally
# capped by core_logic.MAX_CHUNKS_PER_BUILD (env: MAX_CHUNKS_PER_BUILD).
MIN_CHUNK_SIZE = 100
MAX_CHUNK_SIZE = 50000
MAX_CHUNK_SIZES = 3
_CHUNK_SIZE_RE = re.compile(r"[0-9]{1,9}")


def enforce_graph_chunk_cap(text: str, chunk_size: int) -> None:
    """Reject graph extraction requests that would fan out into too many LLM calls (422)."""
    from data_loader import enforce_graph_chunk_limit
    try:
        enforce_graph_chunk_limit(text, chunk_size)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


def enforce_chunk_estimate(text_bytes: int, chunk_sizes: List[int]) -> None:
    """Reject a build whose plain-text size alone already exceeds the chunk budget (422).

    A guaranteed lower bound on the chunk count (one LLM question-generation call per
    chunk): a character is at most 4 UTF-8 bytes, so characters >= bytes / 4 and
    chunks >= characters / chunk_size. Never over-counts (only pass bytes of
    plain-text content, never compressed PDF/DOCX files); the exact count is enforced
    by ``core_logic`` after extraction and chunking.
    """
    from core_logic import MAX_CHUNKS_PER_BUILD
    estimated_chunks = text_bytes // (4 * min(chunk_sizes))
    if estimated_chunks > MAX_CHUNKS_PER_BUILD:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Upload would create at least ~{estimated_chunks} chunks, exceeding the limit of "
                f"{MAX_CHUNKS_PER_BUILD}. Use larger chunk sizes or upload fewer/smaller files."
            ),
        )


def parse_chunk_sizes(raw: Optional[str]) -> List[int]:
    """Strictly parse a comma-separated ``chunk_sizes`` string.

    Raises ``HTTPException`` (422) for non-numeric, out-of-range, oversized or
    too many entries instead of silently dropping them or raising a 500.
    """
    parts = [part.strip() for part in (raw or "").split(",") if part.strip()]
    if not parts:
        raise HTTPException(status_code=422, detail="No valid chunk_sizes provided.")
    if len(parts) > MAX_CHUNK_SIZES:
        raise HTTPException(
            status_code=422,
            detail=f"At most {MAX_CHUNK_SIZES} chunk sizes are allowed (got {len(parts)}).",
        )

    sizes: List[int] = []
    for part in parts:
        # Length is bounded by the regex so int() can never raise (e.g. "²" or >4300 digits).
        if not _CHUNK_SIZE_RE.fullmatch(part):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid chunk size '{part[:32]}': must be a positive integer.",
            )
        size = int(part)
        if not MIN_CHUNK_SIZE <= size <= MAX_CHUNK_SIZE:
            raise HTTPException(
                status_code=422,
                detail=f"chunk size {size} is out of range [{MIN_CHUNK_SIZE}, {MAX_CHUNK_SIZE}].",
            )
        if size not in sizes:
            sizes.append(size)
    return sizes


@app.post("/api/build", response_model=BuildResponse)
@_rate_limit("15/minute")
async def build_endpoint(
    request: Request,
    files: List[UploadFile] = File(...),
    chunk_sizes: str = Form("500"),
    use_bm25: bool = Form(False),
    current_user: UserPublic = Depends(get_current_user),
):
    """Uploads documents and (re)builds the authenticated tenant's vector DB."""
    build_start = time.perf_counter()

    with track_request_time("build"):
        parsed_chunk_sizes = parse_chunk_sizes(chunk_sizes)

        tmp_dir = tempfile.mkdtemp(prefix="upload_")
        saved_paths = []
        seen_names = set()
        text_bytes = 0
        try:
            for upload in files:
                ext = os.path.splitext(upload.filename or "")[1].lower()
                if ext not in _SUPPORTED_EXTENSIONS:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Unsupported file type: {upload.filename}",
                    )
                safe_name = os.path.basename(upload.filename or "")
                if not safe_name:
                    raise HTTPException(status_code=422, detail="Empty filename.")
                if safe_name in seen_names:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Duplicate filename in upload: {safe_name}",
                    )
                seen_names.add(safe_name)

                dest = os.path.join(tmp_dir, safe_name)
                file_size = 0
                with open(dest, "wb") as out:
                    while chunk := await upload.read(65536):
                        file_size += len(chunk)
                        if file_size > MAX_FILE_SIZE:
                            raise HTTPException(
                                status_code=413,
                                detail=f"File {safe_name} exceeds {MAX_FILE_SIZE // (1024 * 1024)}MB limit",
                            )
                        out.write(chunk)
                saved_paths.append(dest)
                if ext in _PLAIN_TEXT_EXTENSIONS:
                    text_bytes += file_size
            enforce_chunk_estimate(text_bytes, parsed_chunk_sizes)

            vectorizer_params = resolve_vectorizer_params()

            # Offload heavy sync ingestion/vectorization so the asyncio event loop stays responsive.
            result = await asyncio.to_thread(
                handle_document_processing_pipeline,
                tenant_id=current_user.tenant_id,
                uploaded_file_paths_list=saved_paths,
                chunk_sizes_list=parsed_chunk_sizes,
                vectorizer_config=vectorizer_params,
                build_bm25_flag=use_bm25,
            )
        except HTTPException:
            raise
        except Exception:  # noqa: BLE001
            error_id = _generate_error_id()
            logger.exception("[%s] Error during build", error_id)
            raise _safe_error_response(500, error_id, "Build processing failed")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        if result.get("error"):
            error_msg = result["error"]
            if "exceeding the limit" in error_msg:
                raise HTTPException(status_code=422, detail=error_msg)
            if any(msg in error_msg for msg in ["dimensions do not match", "No new documents"]):
                raise HTTPException(status_code=400, detail=error_msg)
            error_id = _generate_error_id()
            logger.error("[%s] Build error: %s", error_id, error_msg)
            raise _safe_error_response(500, error_id, "Build processing failed")

        build_duration = time.perf_counter() - build_start
        metrics.build_duration.observe(build_duration)
        metrics.documents_indexed.inc(result.get("new_files_processed_count", 0))
        metrics.chunks_indexed.inc(result.get("total_documents", 0))

        logger.info(
            "Build completed for tenant=%s duration_s=%.2f files=%d chunks=%d",
            current_user.tenant_id,
            build_duration,
            result.get("new_files_processed_count", 0),
            result.get("total_documents", 0),
        )

        return BuildResponse(status=result.get("status", "unknown"), detail=result)


@app.post("/api/build-url", response_model=BuildResponse)
@_rate_limit("15/minute")
async def build_from_url_endpoint(
    request: Request,
    payload: UrlBuildRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Fetch a public web page (SSRF-protected) and ingest into corpus (+ optional graph)."""
    from data_loader import fetch_url_content

    parsed_chunk_sizes = parse_chunk_sizes(payload.chunk_sizes)

    try:
        title, extracted_text = await asyncio.to_thread(fetch_url_content, payload.url)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] URL fetch failed for %s", error_id, payload.url)
        raise _safe_error_response(400, error_id, "Failed to fetch or parse URL")

    safe_slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in title)[:48].strip("_") or "webpage"
    enforce_chunk_estimate(len(extracted_text.encode("utf-8")), parsed_chunk_sizes)
    tmp_dir = tempfile.mkdtemp(prefix="url_upload_")
    dest = os.path.join(tmp_dir, f"{safe_slug}.txt")
    try:
        with open(dest, "w", encoding="utf-8") as f:
            f.write(f"# {title}\nSource: {payload.url}\n\n{extracted_text}")

        vectorizer_params = resolve_vectorizer_params()
        result = await asyncio.to_thread(
            handle_document_processing_pipeline,
            tenant_id=current_user.tenant_id,
            uploaded_file_paths_list=[dest],
            chunk_sizes_list=parsed_chunk_sizes,
            vectorizer_config=vectorizer_params,
            build_bm25_flag=payload.use_bm25,
        )
        if result.get("error"):
            status_code = 422 if "exceeding the limit" in result["error"] else 400
            raise HTTPException(status_code=status_code, detail=result["error"])

        detail = dict(result)
        detail["title"] = title
        detail["url"] = payload.url

        if payload.also_build_graph:
            from graph_builder import GraphBuilder
            uri, user, pwd = _NEO4J_DEFAULTS()
            with GraphBuilder(uri, user, pwd, chunk_size=4000) as builder:
                gres = await builder.build_from_text(
                    text=extracted_text,
                    source=f"{current_user.tenant_id}:{safe_slug}.txt",
                    tenant_id=current_user.tenant_id,
                )
            detail["graph"] = {
                "unique_entities": gres.unique_entities,
                "unique_relations": gres.unique_relations,
                "ontology": f"{gres.ontology_name}@{gres.ontology_version}",
            }

        return BuildResponse(status=result.get("status", "ok"), detail=detail)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


# --- Distributed Async Jobs & Cluster Status ------------------------------
class GraphBuildRequest(BaseModel):
    """Request to build knowledge graph from text."""
    text: str = Field(..., min_length=1, max_length=200000)
    source: str = Field(default="unknown", max_length=256)
    chunk_size: int = Field(default=4000, ge=100, le=50000)


@app.post("/api/jobs/build", status_code=202, tags=["jobs"])
@_rate_limit("15/minute")
async def submit_async_build_job(
    request: Request,
    files: List[UploadFile] = File(...),
    chunk_sizes: str = Form("1000"),
    use_bm25: bool = Form(True),
    also_build_graph: bool = Form(False),
    current_user: UserPublic = Depends(get_current_user),
):
    """Submit a non-blocking document build (+ optional graph) job to local or Redis workers."""
    parsed_chunk_sizes = parse_chunk_sizes(chunk_sizes)

    # Store staged uploads under shared TENANT_DATA_ROOT so remote Redis workers can read them!
    from core_logic import get_tenant_paths
    staging_root = os.path.join(get_tenant_paths(current_user.tenant_id).tenant_dir, ".job_staging")
    os.makedirs(staging_root, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="job_", dir=staging_root)
    saved_paths = []
    seen_names = set()
    text_bytes = 0
    try:
        for upload in files:
            ext = os.path.splitext(upload.filename or "")[1].lower()
            if ext not in _SUPPORTED_EXTENSIONS:
                raise HTTPException(status_code=422, detail=f"Unsupported file type: {upload.filename}")
            safe_name = os.path.basename(upload.filename or "")
            if not safe_name or safe_name in seen_names:
                raise HTTPException(status_code=422, detail=f"Invalid or duplicate filename: {upload.filename}")
            seen_names.add(safe_name)
            dest = os.path.join(tmp_dir, safe_name)
            file_size = 0
            with open(dest, "wb") as out:
                while chunk := await upload.read(65536):
                    file_size += len(chunk)
                    if file_size > MAX_FILE_SIZE:
                        raise HTTPException(status_code=413, detail=f"File {safe_name} exceeds limit")
                    out.write(chunk)
            saved_paths.append(dest)
            if ext in _PLAIN_TEXT_EXTENSIONS:
                text_bytes += file_size

        enforce_chunk_estimate(text_bytes, parsed_chunk_sizes)

        vectorizer_params = resolve_vectorizer_params()
        try:
            record = job_queue.submit(
                job_type="build_corpus",
                tenant_id=current_user.tenant_id,
                payload={
                    "saved_paths": saved_paths,
                    "tmp_dir": tmp_dir,
                    "chunk_sizes": parsed_chunk_sizes,
                    "vectorizer_params": vectorizer_params,
                    "use_bm25": use_bm25,
                    "also_build_graph": also_build_graph,
                },
            )
        except JobQueueFullError as e:
            raise HTTPException(status_code=429, detail=str(e))
        return record
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


@app.post("/api/jobs/graph-build", status_code=202, tags=["jobs"])
@_rate_limit("10/minute")
async def submit_async_graph_job(
    request: Request,
    payload: GraphBuildRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Submit a non-blocking ontology-guided graph extraction job."""
    enforce_graph_chunk_cap(payload.text, payload.chunk_size)
    try:
        return job_queue.submit(
            job_type="build_graph",
            tenant_id=current_user.tenant_id,
            payload={
                "text": payload.text,
                "source": payload.source,
                "chunk_size": payload.chunk_size,
            },
        )
    except JobQueueFullError as e:
        raise HTTPException(status_code=429, detail=str(e))


@app.get("/api/jobs", tags=["jobs"])
def list_jobs_endpoint(
    limit: int = Query(default=25, ge=1, le=100),
    current_user: UserPublic = Depends(get_current_user),
):
    """List recent asynchronous build/graph jobs for the caller's tenant."""
    return {"jobs": job_queue.list_jobs(current_user.tenant_id, limit=limit)}


@app.get("/api/jobs/{job_id}", tags=["jobs"])
def get_job_status_endpoint(
    job_id: str,
    current_user: UserPublic = Depends(get_current_user),
):
    """Get status, progress, worker_id, and result of a specific job."""
    job = job_queue.get_job(job_id, current_user.tenant_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/api/cluster/status", tags=["cluster"])
async def cluster_status_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """Inspect runtime performance architecture, active AI model stack, cache hit rates & workers."""
    from azure_client import get_llm_info
    from decision_client import get_decision_info
    from graph_builder import is_neo4j_reachable
    from reranker import get_reranker_info
    import vectorizer

    uri, _, _ = _NEO4J_DEFAULTS()
    neo4j_ok, neo4j_err = await asyncio.to_thread(is_neo4j_reachable, uri, 0.8)
    vec_defaults = resolve_vectorizer_params()
    return {
        "node_id": NODE_ID,
        "node_role": os.getenv("NODE_ROLE", "hybrid"),
        "models": {
            "llm": get_llm_info(),
            "embedding": {
                "provider": vec_defaults.get("model_type"),
                "model": vec_defaults.get("embedding_model") or vec_defaults.get("model_name"),
                "base_url": vec_defaults.get("api_base"),
            },
            "reranker": get_reranker_info(),
            "decision": get_decision_info(),
        },
        "cache": runtime_cache.stats(),
        "corpus_version": runtime_cache.get_corpus_version(current_user.tenant_id),
        "job_queue_backend": job_queue.active_backend,
        "workers": job_queue.active_workers(),
        "vector_engine": {
            "faiss_hnsw_threshold": vectorizer.FAISS_HNSW_THRESHOLD,
            "embedding_batch_size": vectorizer.EMBEDDING_BATCH_SIZE,
            "embedding_max_workers": vectorizer.EMBEDDING_MAX_WORKERS,
        },
        "neo4j": {
            "uri": uri,
            "reachable": neo4j_ok,
            "error": neo4j_err,
        },
    }


# --- Ontology Management Endpoints (tenant scoped) ------------------------
@app.get("/graph/ontology", tags=["ontology"])
def get_tenant_ontology_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """Return the active Ontology schema for the caller's tenant."""
    return load_tenant_ontology(current_user.tenant_id).to_dict()


@app.put("/graph/ontology", tags=["ontology"])
@_rate_limit("30/minute")
def update_tenant_ontology_endpoint(
    request: Request,
    payload: Dict[str, Any],
    current_user: UserPublic = Depends(get_current_user),
):
    """Validate and persist a custom Ontology schema for the caller's tenant."""
    try:
        ont = Ontology.from_dict(payload)
        save_tenant_ontology(current_user.tenant_id, ont)
        return ont.to_dict()
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/graph/ontology/presets", tags=["ontology"])
def list_ontology_presets_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """List built-in domain Ontology presets (general, enterprise, literature, legal_finance)."""
    return {"presets": list_ontology_presets()}


@app.post("/graph/ontology/presets/{preset_name}", tags=["ontology"])
def apply_ontology_preset_endpoint(
    preset_name: str,
    current_user: UserPublic = Depends(get_current_user),
):
    """Apply a built-in domain Ontology preset to the caller's tenant."""
    try:
        ont = apply_preset_to_tenant(current_user.tenant_id, preset_name)
        return ont.to_dict()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/graph/ontology/suggest", tags=["ontology"])
@_rate_limit("10/minute")
async def suggest_ontology_endpoint(
    request: Request,
    payload: OntologySuggestRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Use LLM to propose a domain-tailored Ontology from sample text (preview before saving)."""
    try:
        ont = await asyncio.to_thread(
            suggest_ontology_from_text, payload.sample_text, payload.domain_hint
        )
        return ont.to_dict()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Ontology suggestion failed", error_id)
        raise _safe_error_response(500, error_id, "Ontology suggestion failed")


@app.get("/graph/ontology/audit", tags=["ontology"])
async def audit_ontology_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """Audit the caller's Neo4j knowledge graph against its active Ontology."""
    from graph_builder import GraphQuerier, is_neo4j_reachable

    uri, user, pwd = _NEO4J_DEFAULTS()
    reachable, err = await asyncio.to_thread(is_neo4j_reachable, uri, 1.0)
    if not reachable:
        raise HTTPException(status_code=503, detail=f"Neo4j is unavailable: {err}")

    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.audit_ontology(current_user.tenant_id)

        return await asyncio.to_thread(_run)
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Ontology audit failed", error_id)
        raise _safe_error_response(500, error_id, "Ontology audit failed")


# --- Graph Building & Query Endpoints (auth + tenant scoped) --------------

class GraphBuildResponse(BaseModel):
    """Response from graph building."""
    status: str
    total_entities: int
    total_relations: int
    unique_entities: int
    unique_relations: int
    chunks_processed: int
    duration_seconds: float
    ontology_name: Optional[str] = None
    ontology_version: Optional[str] = None
    ontology_warnings: List[str] = []
    errors: List[str] = []


@app.get("/graph/health", tags=["graph"])
async def graph_health_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """Fast TCP probe for Neo4j availability."""
    from graph_builder import is_neo4j_reachable
    uri, _, _ = _NEO4J_DEFAULTS()
    ok, err = await asyncio.to_thread(is_neo4j_reachable, uri, 1.0)
    return {"neo4j_available": ok, "uri": uri, "error": err}


@app.post("/graph/build", response_model=GraphBuildResponse, tags=["graph"])
@_rate_limit("10/minute")
async def build_graph_from_text(
    request: Request,
    payload: GraphBuildRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Build a tenant-scoped, ontology-validated knowledge graph from text."""
    enforce_graph_chunk_cap(payload.text, payload.chunk_size)
    try:
        from graph_builder import GraphBuilder
        uri, user, pwd = _NEO4J_DEFAULTS()

        with GraphBuilder(
            neo4j_uri=uri,
            neo4j_user=user,
            neo4j_password=pwd,
            chunk_size=payload.chunk_size,
        ) as builder:
            result = await builder.build_from_text(
                text=payload.text,
                source=f"{current_user.tenant_id}:{payload.source}",
                tenant_id=current_user.tenant_id,
            )

        return GraphBuildResponse(
            status="success" if not result.errors else "partial_success",
            total_entities=result.total_entities,
            total_relations=result.total_relations,
            unique_entities=result.unique_entities,
            unique_relations=result.unique_relations,
            chunks_processed=result.chunks_processed,
            duration_seconds=result.duration_seconds,
            ontology_name=result.ontology_name,
            ontology_version=result.ontology_version,
            ontology_warnings=result.ontology_warnings,
            errors=result.errors,
        )
    except HTTPException:
        raise
    except ImportError as e:
        raise HTTPException(status_code=500, detail=f"Graph module not available: {e}")
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Graph build failed", error_id)
        raise _safe_error_response(500, error_id, "Graph build failed")


@app.post("/graph/build-file", response_model=GraphBuildResponse, tags=["graph"])
@_rate_limit("10/minute")
async def build_graph_from_file(
    request: Request,
    file: UploadFile = File(...),
    chunk_size: int = Form(default=4000),
    current_user: UserPublic = Depends(get_current_user),
):
    """Build a tenant-scoped knowledge graph from an uploaded txt/md/pdf/docx file."""
    if chunk_size < 100 or chunk_size > 50000:
        raise HTTPException(status_code=422, detail="chunk_size must be between 100 and 50000.")

    try:
        from graph_builder import GraphBuilder

        chunks = []
        total_size = 0
        while block := await file.read(65536):
            total_size += len(block)
            if total_size > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds {MAX_FILE_SIZE // (1024 * 1024)}MB limit",
                )
            chunks.append(block)
        content = b"".join(chunks)

        safe_name = os.path.basename(file.filename or "uploaded.txt")
        ext = os.path.splitext(safe_name)[1].lower()

        text = None
        if ext == ".pdf":
            import io
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(content))
            text = "\n\n".join(
                p.extract_text().strip() for p in reader.pages
                if p.extract_text() and p.extract_text().strip()
            )
        elif ext == ".docx":
            import io
            from docx import Document as DocxDocument
            doc = DocxDocument(io.BytesIO(content))
            blocks = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                    if cells:
                        blocks.append(" | ".join(cells))
            text = "\n\n".join(blocks)
        else:
            for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1"):
                try:
                    text = content.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue

        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Unable to extract readable text from file.")
        enforce_graph_chunk_cap(text, chunk_size)

        uri, user, pwd = _NEO4J_DEFAULTS()
        with GraphBuilder(
            neo4j_uri=uri,
            neo4j_user=user,
            neo4j_password=pwd,
            chunk_size=chunk_size,
        ) as builder:
            result = await builder.build_from_text(
                text=text,
                source=f"{current_user.tenant_id}:{safe_name}",
                tenant_id=current_user.tenant_id,
            )

        return GraphBuildResponse(
            status="success" if not result.errors else "partial_success",
            total_entities=result.total_entities,
            total_relations=result.total_relations,
            unique_entities=result.unique_entities,
            unique_relations=result.unique_relations,
            chunks_processed=result.chunks_processed,
            duration_seconds=result.duration_seconds,
            ontology_name=result.ontology_name,
            ontology_version=result.ontology_version,
            ontology_warnings=result.ontology_warnings,
            errors=result.errors,
        )
    except HTTPException:
        raise
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Graph build from file failed", error_id)
        raise _safe_error_response(500, error_id, "Graph build from file failed")


@app.get("/graph/data", tags=["graph"])
async def get_graph_data_endpoint(
    limit: int = Query(default=120, ge=1, le=500),
    source: Optional[str] = Query(default=None),
    entity_type: Optional[str] = Query(default=None),
    current_user: UserPublic = Depends(get_current_user),
):
    """Fetch full tenant graph payload for interactive visualization (graceful Neo4j fallback)."""
    from graph_builder import GraphQuerier, is_neo4j_reachable

    uri, user, pwd = _NEO4J_DEFAULTS()
    ont = load_tenant_ontology(current_user.tenant_id)
    reachable, err = await asyncio.to_thread(is_neo4j_reachable, uri, 0.9)
    if not reachable:
        return {
            "neo4j_available": False,
            "error": err,
            "entities": [],
            "relations": [],
            "node_count": 0,
            "edge_count": 0,
            "color_map": ont.get_entity_color_map(),
        }

    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.get_graph_data(
                    limit=limit,
                    source=source,
                    entity_type=entity_type,
                    tenant_id=current_user.tenant_id,
                )

        data = await asyncio.to_thread(_run)
        data["neo4j_available"] = True
        data["color_map"] = ont.get_entity_color_map()
        return data
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Get graph data failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to retrieve graph data")


@app.get("/graph/documents", tags=["graph"])
async def list_graph_documents_endpoint(current_user: UserPublic = Depends(get_current_user)):
    """List distinct document sources ingested into the caller's knowledge graph."""
    from graph_builder import GraphQuerier, is_neo4j_reachable

    uri, user, pwd = _NEO4J_DEFAULTS()
    reachable, _ = await asyncio.to_thread(is_neo4j_reachable, uri, 0.9)
    if not reachable:
        return {"neo4j_available": False, "sources": []}

    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.list_sources(tenant_id=current_user.tenant_id)

        sources = await asyncio.to_thread(_run)
        return {"neo4j_available": True, "sources": sources}
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] List graph documents failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to list graph documents")


@app.delete("/graph/documents/{source:path}", tags=["graph"])
@_rate_limit("30/minute")
async def delete_graph_document_endpoint(
    request: Request,
    source: str,
    current_user: UserPublic = Depends(get_current_user),
):
    """Remove relations and orphan entities belonging exclusively to ``source``."""
    from graph_builder import GraphQuerier

    uri, user, pwd = _NEO4J_DEFAULTS()
    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.delete_source(source, tenant_id=current_user.tenant_id)

        return await asyncio.to_thread(_run)
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Delete graph source failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to delete graph source")


@app.delete("/graph", tags=["graph"])
@_rate_limit("10/minute")
async def clear_graph_endpoint(request: Request,
                               current_user: UserPublic = Depends(get_current_user)):
    """Clear all knowledge graph entities and relations for the caller's tenant."""
    from graph_builder import GraphQuerier

    uri, user, pwd = _NEO4J_DEFAULTS()
    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.clear_tenant_graph(current_user.tenant_id)

        return await asyncio.to_thread(_run)
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Clear tenant graph failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to clear tenant graph")


# --- Entity Deduplication & Legacy Migration Endpoints --------------------
@app.get("/graph/dedup/candidates", tags=["deduplication"])
@_rate_limit("10/minute")
async def scan_dedup_candidates_endpoint(
    request: Request,
    min_similarity: float = Query(default=0.78, ge=0.5, le=1.0),
    max_results: int = Query(default=50, ge=1, le=200),
    current_user: UserPublic = Depends(get_current_user),
):
    """Scan the caller's tenant graph for duplicate entity candidates."""
    from graph_builder import GraphQuerier, is_neo4j_reachable

    uri, user, pwd = _NEO4J_DEFAULTS()
    reachable, err = await asyncio.to_thread(is_neo4j_reachable, uri, 0.9)
    if not reachable:
        return {"neo4j_available": False, "error": err, "candidates": [], "count": 0}

    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.scan_duplicate_entities(
                    tenant_id=current_user.tenant_id,
                    min_similarity=min_similarity,
                    max_results=max_results,
                )

        candidates = await asyncio.to_thread(_run)
        return {"neo4j_available": True, "candidates": candidates, "count": len(candidates)}
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Dedup scan failed", error_id)
        raise _safe_error_response(500, error_id, "Duplicate entity scan failed")


@app.post("/graph/dedup/confirm", tags=["deduplication"])
@_rate_limit("20/minute")
async def confirm_dedup_endpoint(
    request: Request,
    payload: DedupConfirmRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Use LLM to confirm whether two candidate entities are duplicates."""
    from graph_builder import GraphQuerier

    try:
        return await asyncio.to_thread(
            GraphQuerier.confirm_duplicate_with_llm, payload.entity1, payload.entity2
        )
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Dedup LLM confirmation failed", error_id)
        raise _safe_error_response(500, error_id, "LLM duplicate confirmation failed")


@app.post("/graph/dedup/merge", tags=["deduplication"])
@_rate_limit("20/minute")
async def merge_dedup_endpoint(
    request: Request,
    payload: DedupMergeRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Atomically merge two entities within the caller's tenant."""
    from graph_builder import GraphQuerier

    uri, user, pwd = _NEO4J_DEFAULTS()
    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.merge_entities(
                    surviving_name=payload.surviving_name,
                    merged_name=payload.merged_name,
                    tenant_id=current_user.tenant_id,
                    merge_description=payload.merge_description,
                    new_name=payload.new_name,
                )

        result = await asyncio.to_thread(_run)
        if not result.get("success"):
            raise HTTPException(status_code=404, detail=result.get("message", "Merge failed"))
        return result
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except HTTPException:
        raise
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Entity merge failed", error_id)
        raise _safe_error_response(500, error_id, "Entity merge failed")


@app.post("/graph/migrate-legacy", tags=["graph"])
@_rate_limit("5/minute")
async def migrate_legacy_graph_endpoint(
    request: Request,
    payload: LegacyMigrateRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """One-click import of legacy Graphiti (group_id + RELATES_TO) data."""
    from graph_builder import GraphQuerier

    uri, user, pwd = _NEO4J_DEFAULTS()
    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.migrate_legacy_graphiti_data(
                    tenant_id=current_user.tenant_id,
                    from_group_id=payload.from_group_id,
                )

        return await asyncio.to_thread(_run)
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Legacy Graphiti migration failed", error_id)
        raise _safe_error_response(500, error_id, "Legacy graph migration failed")


class EntitySearchResponse(BaseModel):
    entities: List[Dict]


class EntityRelationsResponse(BaseModel):
    relations: List[Dict]


class PathResponse(BaseModel):
    found: bool
    path: Optional[Dict] = None


class NeighborhoodResponse(BaseModel):
    entities: List[Dict]
    relations: List[Dict]


class GraphStatsResponse(BaseModel):
    total_entities: int
    total_relations: int
    entity_types: Dict[str, int]
    neo4j_available: bool = True


@app.get("/graph/search", response_model=EntitySearchResponse, tags=["graph"])
async def search_entities(
    keyword: str = Query(..., min_length=1, max_length=200),
    limit: int = Query(default=20, ge=1, le=200),
    current_user: UserPublic = Depends(get_current_user),
):
    """Search entities by keyword within the caller's tenant."""
    try:
        from graph_builder import GraphQuerier
        uri, user, pwd = _NEO4J_DEFAULTS()

        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.search_entities(keyword, limit, tenant_id=current_user.tenant_id)

        entities = await asyncio.to_thread(_run)
        return EntitySearchResponse(entities=entities)
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Entity search failed", error_id)
        raise _safe_error_response(500, error_id, "Entity search failed")


@app.get("/graph/entity/{name}/relations", response_model=EntityRelationsResponse, tags=["graph"])
async def get_entity_relations(
    name: str,
    current_user: UserPublic = Depends(get_current_user),
):
    """Get all relations for an entity within the caller's tenant."""
    try:
        from graph_builder import GraphQuerier
        uri, user, pwd = _NEO4J_DEFAULTS()

        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.get_entity_relations(name, tenant_id=current_user.tenant_id)

        result = await asyncio.to_thread(_run)
        return EntityRelationsResponse(relations=result.relations)
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Get entity relations failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to retrieve entity relations")


@app.get("/graph/path", response_model=PathResponse, tags=["graph"])
async def find_path(
    from_entity: str = Query(..., min_length=1, max_length=200),
    to_entity: str = Query(..., min_length=1, max_length=200),
    max_depth: int = Query(default=4, ge=1, le=6),
    current_user: UserPublic = Depends(get_current_user),
):
    """Find shortest path between two entities within the caller's tenant."""
    try:
        from graph_builder import GraphQuerier
        uri, user, pwd = _NEO4J_DEFAULTS()

        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.find_path(
                    from_entity, to_entity, max_depth, tenant_id=current_user.tenant_id
                )

        result = await asyncio.to_thread(_run)
        if result.paths:
            return PathResponse(found=True, path=result.paths[0])
        return PathResponse(found=False)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Find path failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to find path between entities")


@app.get("/graph/entity/{name}/neighbors", response_model=NeighborhoodResponse, tags=["graph"])
async def get_neighbors(
    name: str,
    depth: int = Query(default=1, ge=1, le=4),
    current_user: UserPublic = Depends(get_current_user),
):
    """Get entity neighborhood within the caller's tenant (for visualization)."""
    try:
        from graph_builder import GraphQuerier
        uri, user, pwd = _NEO4J_DEFAULTS()

        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.get_neighbors(name, depth, tenant_id=current_user.tenant_id)

        result = await asyncio.to_thread(_run)
        return NeighborhoodResponse(entities=result.entities, relations=result.relations)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Get neighbors failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to retrieve entity neighborhood")


@app.get("/graph/stats", response_model=GraphStatsResponse, tags=["graph"])
async def get_graph_stats(
    current_user: UserPublic = Depends(get_current_user),
):
    """Get graph statistics for the caller's tenant (with graceful offline fallback)."""
    from graph_builder import GraphQuerier, is_neo4j_reachable

    uri, user, pwd = _NEO4J_DEFAULTS()
    reachable, _ = await asyncio.to_thread(is_neo4j_reachable, uri, 0.9)
    if not reachable:
        return GraphStatsResponse(
            total_entities=0,
            total_relations=0,
            entity_types={},
            neo4j_available=False,
        )

    try:
        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.get_stats(tenant_id=current_user.tenant_id)

        stats = await asyncio.to_thread(_run)
        return GraphStatsResponse(**stats, neo4j_available=True)
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Get graph stats failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to retrieve graph statistics")


# --- Main -----------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"Starting Uvicorn server on 0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
