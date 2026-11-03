"""FastAPI service for the document QA system.

Adds authentication (JWT bearer tokens) and multi-tenancy on top of the core
RAG pipeline. Every data operation is scoped to the authenticated user's
tenant, so tenants cannot read or modify each other's corpora.
"""

import os
import shutil
import tempfile
import logging
import uuid
from contextlib import asynccontextmanager
from typing import List, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form, status, Request
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.responses import PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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
)
from metrics import metrics, track_request_time

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

load_dotenv()

# File upload limits
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE_MB", "30")) * 1024 * 1024  # 30MB default


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure the auth tables exist before any request is served.
    auth.init_db()
    yield


app = FastAPI(
    title="Question Answering API",
    description="Multi-tenant API for querying documents and getting answers.",
    version="2.0.0",
    lifespan=lifespan,
)

# Setup rate limiting if available
if RATE_LIMITING_ENABLED:
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    logger.info("Rate limiting enabled")
else:
    limiter = None
    logger.warning("Rate limiting not available (slowapi not installed)")

# Configure CORS
allowed_origins = os.getenv("ALLOWED_ORIGINS", "").split(",")
allowed_origins = [o.strip() for o in allowed_origins if o.strip()]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )
    logger.info(f"CORS enabled for origins: {allowed_origins}")


def _generate_error_id() -> str:
    """Generate a short error ID for tracking."""
    return uuid.uuid4().hex[:8]


def _safe_error_response(status_code: int, error_id: str, user_message: str) -> HTTPException:
    """Create a safe error response that doesn't leak internal details."""
    return HTTPException(
        status_code=status_code,
        detail=f"{user_message} (Reference: {error_id})"
    )


# --- Pydantic models ------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    message: str
    core_logic_report: List[str] = []


class QueryRequest(BaseModel):
    question: str
    vectorizer_params: Optional[Dict] = None
    use_bm25: Optional[bool] = False
    use_graph: Optional[bool] = False  # Enable knowledge graph enhancement


class DocumentSource(BaseModel):
    id: Optional[str] = None
    text: str
    source: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    source_documents: List[DocumentSource] = []
    related_questions: Optional[List[Dict]] = None
    graph_context: Optional[Dict] = None  # Knowledge graph context if use_graph=True
    graph_enhanced: Optional[bool] = None
    error: Optional[str] = None


class BuildResponse(BaseModel):
    status: str
    detail: Optional[Dict] = None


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
    """Returns the vectorizer params to use, applying defaults when omitted.

    Raises ``HTTPException(500)`` if Azure defaults are selected but incompletely
    configured via environment variables.
    """
    if requested:
        return requested

    # No params supplied: prefer Azure if its endpoint + key are present.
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
def register(payload: UserCreate):
    """Public self-registration. Always creates a brand-new tenant.

    Joining an *existing* tenant is intentionally not possible here: it would let
    anyone attach themselves to another tenant by id. Use the authenticated
    ``POST /api/tenant/users`` endpoint to add members to your own tenant.
    """
    try:
        user = auth.create_user(
            username=payload.username,
            password=payload.password,
            tenant_id=None,  # ignore any client-supplied tenant_id
            tenant_name=payload.tenant_name,
        )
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


@app.post("/api/auth/token", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends()):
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


# --- Health (public) ------------------------------------------------------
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
    """JSON metrics endpoint for debugging."""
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


# --- Query (auth + tenant scoped) -----------------------------------------
@app.post("/api/query", response_model=QueryResponse)
def query_endpoint(request: QueryRequest,
                   current_user: UserPublic = Depends(get_current_user)):
    """Submits a question against the authenticated tenant's corpus."""
    with track_request_time("query"):
        vectorizer_params = resolve_vectorizer_params(request.vectorizer_params)

        try:
            result = handle_query_pipeline(
                tenant_id=current_user.tenant_id,
                user_query_text=request.question,
                vectorizer_config=vectorizer_params,
                use_bm25_flag=request.use_bm25,
                use_graph=request.use_graph,
            )
        except Exception as e:  # noqa: BLE001
            error_id = _generate_error_id()
            logger.exception(f"[{error_id}] Unhandled exception in query pipeline")
            metrics.request_errors.inc()
            raise _safe_error_response(500, error_id, "An internal error occurred")

        if result.get("error"):
            metrics.request_errors.inc()
            error_msg = result["error"]
            # Only expose specific user-actionable errors
            if "Missing required files" in error_msg:
                raise HTTPException(status_code=400, detail=error_msg)
            else:
                error_id = _generate_error_id()
                logger.error(f"[{error_id}] Query error: {error_msg}")
                raise _safe_error_response(500, error_id, "Query processing failed")

        source_docs_api = []
        for doc_data in result.get("related_documents", []) or []:
            source_docs_api.append(
                DocumentSource(
                    id=doc_data.get("doc_id") or doc_data.get("id"),
                    text=doc_data.get("text", ""),
                    source=doc_data.get("source"),
                )
            )

        # Track retrieval results
        metrics.retrieval_results_count.observe(len(source_docs_api))

        return QueryResponse(
            answer=result.get("answer", "No answer found."),
            source_documents=source_docs_api,
            related_questions=result.get("related_questions"),
            graph_context=result.get("graph_context"),
            graph_enhanced=result.get("graph_enhanced"),
        )


# --- Build / ingest (auth + tenant scoped) --------------------------------
_SUPPORTED_EXTENSIONS = {".csv", ".pdf", ".txt"}


@app.post("/api/build", response_model=BuildResponse)
async def build_endpoint(
    files: List[UploadFile] = File(...),
    chunk_sizes: str = Form("500"),
    use_bm25: bool = Form(False),
    current_user: UserPublic = Depends(get_current_user),
):
    """Uploads documents and (re)builds the authenticated tenant's vector DB."""
    import time
    build_start = time.perf_counter()

    with track_request_time("build"):
        # Only accept strictly positive integers (chunk_size=0 would break chunking).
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
                # Use only the basename to avoid path traversal from client filenames.
                safe_name = os.path.basename(upload.filename or "")
                if not safe_name:
                    raise HTTPException(status_code=422, detail="Empty filename.")
                # Reject duplicate basenames
                if safe_name in seen_names:
                    raise HTTPException(
                        status_code=422,
                        detail=f"Duplicate filename in upload: {safe_name}",
                    )
                seen_names.add(safe_name)

                # Read file with size limit check
                dest = os.path.join(tmp_dir, safe_name)
                file_size = 0
                with open(dest, "wb") as out:
                    while chunk := await upload.read(8192):
                        file_size += len(chunk)
                        if file_size > MAX_FILE_SIZE:
                            raise HTTPException(
                                status_code=413,
                                detail=f"File {safe_name} exceeds {MAX_FILE_SIZE // (1024*1024)}MB limit"
                            )
                        out.write(chunk)
                saved_paths.append(dest)

            vectorizer_params = resolve_vectorizer_params(None)

            result = handle_document_processing_pipeline(
                tenant_id=current_user.tenant_id,
                uploaded_file_paths_list=saved_paths,
                chunk_sizes_list=parsed_chunk_sizes,
                vectorizer_config=vectorizer_params,
                build_bm25_flag=use_bm25,
            )
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            error_id = _generate_error_id()
            logger.exception(f"[{error_id}] Error during build")
            metrics.request_errors.inc()
            raise _safe_error_response(500, error_id, "Build processing failed")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        if result.get("error"):
            metrics.request_errors.inc()
            error_msg = result["error"]
            # Expose specific user-actionable errors
            if any(msg in error_msg for msg in ["dimensions do not match", "No new documents"]):
                raise HTTPException(status_code=400, detail=error_msg)
            else:
                error_id = _generate_error_id()
                logger.error(f"[{error_id}] Build error: {error_msg}")
                raise _safe_error_response(500, error_id, "Build processing failed")

        # Track build metrics
        build_duration = time.perf_counter() - build_start
        metrics.build_duration.observe(build_duration)
        metrics.documents_indexed.inc(result.get("new_files_processed_count", 0))
        metrics.chunks_indexed.inc(result.get("total_documents", 0))

        logger.info(
            f"Build completed for tenant {current_user.tenant_id}",
            extra={
                "duration_s": round(build_duration, 2),
                "files_processed": result.get("new_files_processed_count", 0),
                "total_chunks": result.get("total_documents", 0),
            }
        )

        return BuildResponse(status=result.get("status", "unknown"), detail=result)


# --- Graph Building Endpoints ------------------------------------------------

class GraphBuildRequest(BaseModel):
    """Request to build knowledge graph from text."""
    text: str
    source: str = "unknown"
    chunk_size: int = 4000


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
    request: GraphBuildRequest,
    current_user: UserPublic = Depends(get_current_user),
):
    """Build a lightweight knowledge graph from text.

    Uses single LLM call per chunk for fast extraction (5-10x faster than Graphiti).
    Requires Neo4j to be running.
    """
    try:
        from graph_builder import GraphBuilder

        builder = GraphBuilder(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
            chunk_size=request.chunk_size,
        )

        result = await builder.build_from_text(
            text=request.text,
            source=f"{current_user.tenant_id}:{request.source}",
        )
        builder.close()

        return GraphBuildResponse(
            status="success",
            total_entities=result.total_entities,
            total_relations=result.total_relations,
            unique_entities=result.unique_entities,
            unique_relations=result.unique_relations,
            chunks_processed=result.chunks_processed,
            duration_seconds=result.duration_seconds,
            errors=result.errors,
        )
    except ImportError as e:
        raise HTTPException(status_code=500, detail=f"Graph module not available: {e}")
    except Exception as e:
        logger.exception("Graph build failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/graph/build-file", response_model=GraphBuildResponse, tags=["graph"])
async def build_graph_from_file(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=4000),
    current_user: UserPublic = Depends(get_current_user),
):
    """Build knowledge graph from uploaded file."""
    try:
        from graph_builder import GraphBuilder

        # Read file content
        content = await file.read()

        # Try different encodings
        text = None
        for encoding in ["utf-8", "gbk", "gb2312", "latin-1"]:
            try:
                text = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue

        if text is None:
            raise HTTPException(status_code=400, detail="Unable to decode file")

        builder = GraphBuilder(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
            chunk_size=chunk_size,
        )

        result = await builder.build_from_text(
            text=text,
            source=f"{current_user.tenant_id}:{file.filename}",
        )
        builder.close()

        return GraphBuildResponse(
            status="success",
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
    except Exception as e:
        logger.exception("Graph build from file failed")
        raise HTTPException(status_code=500, detail=str(e))


class EntitySearchResponse(BaseModel):
    """Response from entity search."""
    entities: List[Dict]


class EntityRelationsResponse(BaseModel):
    """Response with entity relations."""
    relations: List[Dict]


class PathResponse(BaseModel):
    """Response with path between entities."""
    found: bool
    path: Optional[Dict] = None


class NeighborhoodResponse(BaseModel):
    """Response with entity neighborhood."""
    entities: List[Dict]
    relations: List[Dict]


class GraphStatsResponse(BaseModel):
    """Graph statistics."""
    total_entities: int
    total_relations: int
    entity_types: Dict[str, int]


@app.get("/graph/search", response_model=EntitySearchResponse, tags=["graph"])
async def search_entities(
    keyword: str,
    limit: int = 20,
    current_user: UserPublic = Depends(get_current_user),
):
    """Search entities by keyword."""
    try:
        from graph_builder import GraphQuerier
        querier = GraphQuerier(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        )
        entities = querier.search_entities(keyword, limit)
        querier.close()
        return EntitySearchResponse(entities=entities)
    except Exception as e:
        logger.exception("Entity search failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/entity/{name}/relations", response_model=EntityRelationsResponse, tags=["graph"])
async def get_entity_relations(
    name: str,
    current_user: UserPublic = Depends(get_current_user),
):
    """Get all relations for an entity."""
    try:
        from graph_builder import GraphQuerier
        querier = GraphQuerier(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        )
        result = querier.get_entity_relations(name)
        querier.close()
        return EntityRelationsResponse(relations=result.relations)
    except Exception as e:
        logger.exception("Get entity relations failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/path", response_model=PathResponse, tags=["graph"])
async def find_path(
    from_entity: str,
    to_entity: str,
    max_depth: int = 4,
    current_user: UserPublic = Depends(get_current_user),
):
    """Find shortest path between two entities."""
    try:
        from graph_builder import GraphQuerier
        querier = GraphQuerier(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        )
        result = querier.find_path(from_entity, to_entity, max_depth)
        querier.close()
        if result.paths:
            return PathResponse(found=True, path=result.paths[0])
        return PathResponse(found=False)
    except Exception as e:
        logger.exception("Find path failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/entity/{name}/neighbors", response_model=NeighborhoodResponse, tags=["graph"])
async def get_neighbors(
    name: str,
    depth: int = 1,
    current_user: UserPublic = Depends(get_current_user),
):
    """Get entity neighborhood (for visualization)."""
    try:
        from graph_builder import GraphQuerier
        querier = GraphQuerier(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        )
        result = querier.get_neighbors(name, depth)
        querier.close()
        return NeighborhoodResponse(entities=result.entities, relations=result.relations)
    except Exception as e:
        logger.exception("Get neighbors failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/stats", response_model=GraphStatsResponse, tags=["graph"])
async def get_graph_stats(
    current_user: UserPublic = Depends(get_current_user),
):
    """Get graph statistics."""
    try:
        from graph_builder import GraphQuerier
        querier = GraphQuerier(
            neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.getenv("NEO4J_USER", "neo4j"),
            neo4j_password=os.getenv("NEO4J_PASSWORD", "password"),
        )
        stats = querier.get_stats()
        querier.close()
        return GraphStatsResponse(**stats)
    except Exception as e:
        logger.exception("Get graph stats failed")
        raise HTTPException(status_code=500, detail=str(e))


# --- Main -----------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"Starting Uvicorn server on 0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
