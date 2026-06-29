"""FastAPI service for the document QA system.

Adds authentication (JWT bearer tokens) and multi-tenancy on top of the core
RAG pipeline. Every data operation is scoped to the authenticated user's
tenant, so tenants cannot read or modify each other's corpora.
"""

import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from typing import List, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File, Form, status
from fastapi.security import OAuth2PasswordRequestForm
from pydantic import BaseModel

from dotenv import load_dotenv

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

load_dotenv()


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


# --- Pydantic models ------------------------------------------------------
class HealthResponse(BaseModel):
    status: str
    message: str
    core_logic_report: List[str] = []


class QueryRequest(BaseModel):
    question: str
    vectorizer_params: Optional[Dict] = None
    use_bm25: Optional[bool] = False


class DocumentSource(BaseModel):
    id: Optional[str] = None
    text: str
    source: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    source_documents: List[DocumentSource] = []
    related_questions: Optional[List[Dict]] = None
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
    vectorizer_params = resolve_vectorizer_params(request.vectorizer_params)

    try:
        result = handle_query_pipeline(
            tenant_id=current_user.tenant_id,
            user_query_text=request.question,
            vectorizer_config=vectorizer_params,
            use_bm25_flag=request.use_bm25,
        )
    except Exception as e:  # noqa: BLE001
        print(f"Unhandled exception in handle_query_pipeline: {e}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")

    if result.get("error"):
        status_code = 400 if "Missing required files" in result["error"] else 500
        raise HTTPException(status_code=status_code, detail=result["error"])

    source_docs_api = []
    for doc_data in result.get("related_documents", []) or []:
        source_docs_api.append(
            DocumentSource(
                id=doc_data.get("doc_id") or doc_data.get("id"),
                text=doc_data.get("text", ""),
                source=doc_data.get("source"),
            )
        )

    return QueryResponse(
        answer=result.get("answer", "No answer found."),
        source_documents=source_docs_api,
        related_questions=result.get("related_questions"),
    )


# --- Build / ingest (auth + tenant scoped) --------------------------------
_SUPPORTED_EXTENSIONS = {".csv", ".pdf", ".txt"}


@app.post("/api/build", response_model=BuildResponse)
def build_endpoint(
    files: List[UploadFile] = File(...),
    chunk_sizes: str = Form("500"),
    use_bm25: bool = Form(False),
    current_user: UserPublic = Depends(get_current_user),
):
    """Uploads documents and (re)builds the authenticated tenant's vector DB."""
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
            # Reject duplicate basenames: they would overwrite each other and
            # collide once copied into the tenant's documents directory.
            if safe_name in seen_names:
                raise HTTPException(
                    status_code=422,
                    detail=f"Duplicate filename in upload: {safe_name}",
                )
            seen_names.add(safe_name)
            dest = os.path.join(tmp_dir, safe_name)
            with open(dest, "wb") as out:
                shutil.copyfileobj(upload.file, out)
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
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if result.get("error"):
        raise HTTPException(status_code=400, detail=result["error"])

    return BuildResponse(status=result.get("status", "unknown"), detail=result)


# --- Main -----------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"Starting Uvicorn server on 0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
