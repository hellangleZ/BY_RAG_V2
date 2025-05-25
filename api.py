import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import os

# Import functions from core_logic
from core_logic import (
    handle_query_pipeline,
    verify_data_consistency_core,
    # Needed for default vectorizer_params if not passed in request
    # Or, define default_vectorizer_params directly in api.py
    # For now, let's assume core_logic handles its defaults or we define one here.
    get_previous_questions # Example, if health check wanted to show num questions
)

# Load environment variables, if core_logic relies on them being loaded by the app
from dotenv import load_dotenv
load_dotenv()

print(f"AZURE_OPENAI_ENDPOINT in api.py: {os.getenv('AZURE_OPENAI_ENDPOINT')}")

# Initialize FastAPI app
app = FastAPI(
    title="Question Answering API",
    description="API for querying documents and getting answers.",
    version="1.0.0"
)

# --- Pydantic Models ---
class HealthResponse(BaseModel):
    status: str
    message: str
    core_logic_report: List[str] = []

class QueryRequest(BaseModel):
    question: str
    # Making vectorizer_params optional. If not provided, a default will be used.
    vectorizer_params: Optional[Dict] = None 
    use_bm25: Optional[bool] = False

class DocumentSource(BaseModel):
    id: Optional[str] = None
    text: str
    source: Optional[str] = None
    # Add any other relevant fields from your document structure in core_logic

class QueryResponse(BaseModel):
    answer: str
    source_documents: List[DocumentSource] = []
    related_questions: Optional[List[Dict]] = None # From core_logic retrieval_results
    error: Optional[str] = None


# --- Default Configuration ---
# Define default vectorizer parameters if not provided in the request
# This should align with how core_logic expects them or a common setup
DEFAULT_VECTORIZER_PARAMS_LOCAL = {
    "model_type": "local",
    "model_name": os.getenv("DEFAULT_LOCAL_MODEL_NAME", "all-MiniLM-L6-v2"),
    "device": os.getenv("DEFAULT_LOCAL_DEVICE", "cpu")
}

DEFAULT_VECTORIZER_PARAMS_AZURE = {
    "model_type": "azure_openai",
    "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
    "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
    "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2023-05-15"),
    "embedding_model": os.getenv("AZURE_OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002")
}

# --- API Endpoints ---

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """
    Checks the health of the API and core components.
    """
    consistency_report = verify_data_consistency_core()
    # Check if any warnings or errors are in the report
    if any("Warning:" in item or "Error:" in item for item in consistency_report):
        status_message = "API is running, but core logic reported issues."
    else:
        status_message = "API is healthy and core logic components seem okay."
        
    return HealthResponse(
        status="ok", 
        message=status_message,
        core_logic_report=consistency_report
    )

@app.post("/api/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    """
    Receives a question, processes it using the core logic, and returns an answer.
    """
    print(f"Received query: {request.question}")
    
    vectorizer_params_to_use = request.vectorizer_params
    if not vectorizer_params_to_use:
        # Simple default logic: try Azure if endpoint is set, else local.
        # This could be made more sophisticated (e.g., based on an env var for default type)
        if os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY"):
            print("Using default Azure OpenAI vectorizer parameters for query.")
            vectorizer_params_to_use = DEFAULT_VECTORIZER_PARAMS_AZURE
            # Ensure all required Azure params are present
            if not all(vectorizer_params_to_use.values()):
                raise HTTPException(status_code=500, detail="Default Azure OpenAI configuration is incomplete. Check API key, endpoint, version, and model name in environment variables.")
        else:
            print("Using default local vectorizer parameters for query.")
            vectorizer_params_to_use = DEFAULT_VECTORIZER_PARAMS_LOCAL
    
    print(f"Vectorizer params for query: {vectorizer_params_to_use}")

    try:
        result = handle_query_pipeline(
            user_query_text=request.question,
            vectorizer_config=vectorizer_params_to_use,
            use_bm25_flag=request.use_bm25
        )
    except Exception as e:
        # Catch any unexpected errors from the pipeline
        print(f"Unhandled exception in handle_query_pipeline: {e}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")

    if "error" in result and result["error"]:
        # Using 400 for client-side correctable errors (e.g. bad query, missing files that can be rebuilt)
        # Using 500 if it's a server-side unrecoverable issue from core_logic
        status_code = 400 if "Missing required files" in result["error"] else 500
        raise HTTPException(status_code=status_code, detail=result["error"])

    # Adapt core_logic's Document structure to Pydantic's DocumentSource
    source_docs_api = []
    if "related_documents" in result and result["related_documents"]:
        for doc_data in result["related_documents"]:
            source_docs_api.append(DocumentSource(
                id=doc_data.get("id"),
                text=doc_data.get("text", ""),
                source=doc_data.get("source")
                # Map other fields if necessary
            ))
            
    return QueryResponse(
        answer=result.get("answer", "No answer found."),
        source_documents=source_docs_api,
        related_questions=result.get("related_questions")
    )

# --- Main Block for Uvicorn ---
if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000)) # Allow port to be set by environment variable
    # It's good practice to configure logging for Uvicorn in a real app
    # For example, uvicorn.run("api:app", host="0.0.0.0", port=port, reload=True, log_level="info")
    # Note: `reload=True` is great for development but should be False in production.
    print(f"Starting Uvicorn server on 0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)

# Example of how to run this from the command line:
# python api.py
# or using uvicorn directly for more options (e.g. workers):
# uvicorn api:app --host 0.0.0.0 --port 8000 --reload
