"""FastAPI service for the multi-tenant Hybrid RAG + Knowledge Graph system.

Provides JWT authentication, strict per-tenant isolation across vector/BM25
corpora and Neo4j knowledge graphs, corpus management endpoints, Prometheus/JSON
metrics, and an integrated zero-build Web Console served at ``/``.
"""

import asyncio
import os
import shutil
import tempfile
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form, Query, status, Request
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from dotenv import load_dotenv

# Rate limiting (optional - graceful fallback if not installed)
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    RATE_LIMITING_ENABLED = True
except ImportError:
    RATE_LIMITING_ENABLED = False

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
)
from metrics import metrics, track_request_time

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
    # Ensure the auth tables exist before any request is served.
    auth.init_db()
    try:
        metrics.active_tenants.set(auth.count_tenants())
    except Exception:
        pass
    yield


app = FastAPI(
    title="BY_RAG_V2 — Hybrid RAG & Knowledge Graph API",
    description="Multi-tenant Hybrid RAG (Q2Q + Vector + Bilingual BM25 + Knowledge Graph) API.",
    version="2.1.0",
    lifespan=lifespan,
)

# Setup rate limiting if available (can be disabled via DISABLE_RATE_LIMIT=1)
_rate_limit_active = RATE_LIMITING_ENABLED and os.getenv("DISABLE_RATE_LIMIT", "0") != "1"
if _rate_limit_active:
    limiter = Limiter(key_func=get_remote_address)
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
        allow_methods=["GET", "POST", "DELETE"],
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
    question: str = Field(..., min_length=1, max_length=4000)
    vectorizer_params: Optional[Dict] = None
    use_bm25: Optional[bool] = False
    use_graph: Optional[bool] = False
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
    matched_via: Optional[List[str]] = None


class QueryResponse(BaseModel):
    answer: str
    source_documents: List[DocumentSource] = []
    related_questions: Optional[List[Dict]] = None
    graph_context: Optional[Dict] = None
    graph_enhanced: Optional[bool] = None
    latency_ms: Optional[float] = None
    error: Optional[str] = None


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


def resolve_vectorizer_params(requested: Optional[Dict]) -> Dict:
    """Returns the vectorizer params to use, applying defaults when omitted."""
    if requested:
        return requested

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
def add_tenant_user(payload: TenantUserCreate,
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
    """Clears all indexed vectors, BM25 models, and uploaded files for the caller's tenant."""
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
        vectorizer_params = resolve_vectorizer_params(payload.vectorizer_params)

        pipeline_kwargs = {
            "tenant_id": current_user.tenant_id,
            "user_query_text": payload.question,
            "vectorizer_config": vectorizer_params,
            "use_bm25_flag": payload.use_bm25,
            "use_graph": payload.use_graph,
        }
        if payload.top_k is not None:
            pipeline_kwargs["top_k"] = payload.top_k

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
            latency_ms=latency_ms,
        )


# --- Build / ingest (auth + tenant scoped) --------------------------------
_SUPPORTED_EXTENSIONS = {".csv", ".pdf", ".txt", ".md"}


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
        parsed_chunk_sizes = [
            int(s.strip()) for s in chunk_sizes.split(",")
            if s.strip().isdigit() and int(s.strip()) > 0
        ]
        if not parsed_chunk_sizes:
            raise HTTPException(status_code=422, detail="No valid chunk_sizes provided.")

        tmp_dir = tempfile.mkdtemp(prefix="upload_")
        saved_paths = []
        seen_names = set()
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

            vectorizer_params = resolve_vectorizer_params(None)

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


# --- Graph Building & Query Endpoints (auth + tenant scoped) --------------

class GraphBuildRequest(BaseModel):
    """Request to build knowledge graph from text."""
    text: str = Field(..., min_length=1)
    source: str = "unknown"
    chunk_size: int = Field(default=4000, ge=100, le=50000)


class GraphBuildResponse(BaseModel):
    """Response from graph building."""
    status: str
    total_entities: int
    total_relations: int
    unique_entities: int
    unique_relations: int
    chunks_processed: int
    duration_seconds: float
    errors: List[str] = []


@app.post("/graph/build", response_model=GraphBuildResponse, tags=["graph"])
async def build_graph_from_text(
    payload: GraphBuildRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Build a tenant-scoped lightweight knowledge graph from text."""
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
async def build_graph_from_file(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=4000),
    current_user: UserPublic = Depends(get_current_user),
):
    """Build a tenant-scoped knowledge graph from an uploaded text/markdown/PDF file."""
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
        else:
            for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1"):
                try:
                    text = content.decode(encoding)
                    break
                except UnicodeDecodeError:
                    continue

        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Unable to extract readable text from file.")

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
            errors=result.errors,
        )
    except HTTPException:
        raise
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Graph build from file failed", error_id)
        raise _safe_error_response(500, error_id, "Graph build from file failed")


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
    """Get graph statistics for the caller's tenant."""
    try:
        from graph_builder import GraphQuerier
        uri, user, pwd = _NEO4J_DEFAULTS()

        def _run():
            with GraphQuerier(uri, user, pwd, tenant_id=current_user.tenant_id) as querier:
                return querier.get_stats(tenant_id=current_user.tenant_id)

        stats = await asyncio.to_thread(_run)
        return GraphStatsResponse(**stats)
    except Exception:
        error_id = _generate_error_id()
        logger.exception("[%s] Get graph stats failed", error_id)
        raise _safe_error_response(500, error_id, "Failed to retrieve graph statistics")


# --- Main -----------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"Starting Uvicorn server on 0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
