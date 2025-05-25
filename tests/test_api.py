import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
import os

# Ensure the app can find core_logic and other modules
import sys
# Add the parent directory to sys.path to allow imports from the root project folder
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from api import app # Import the FastAPI app instance

# Initialize TestClient
client = TestClient(app)

# --- Test for /api/health ---
@patch("api.verify_data_consistency_core") # Mocking to isolate API test
def test_health_check(mock_verify_consistency):
    mock_verify_consistency.return_value = ["Mocked: Core logic check passed."]
    response = client.get("/api/health")
    assert response.status_code == 200
    json_response = response.json()
    assert "status" in json_response
    assert "message" in json_response
    assert "core_logic_report" in json_response
    assert json_response["status"] == "ok"
    assert "Mocked: Core logic check passed." in json_response["core_logic_report"]

# --- Tests for /api/query ---

# 1. Success Case
@patch("api.handle_query_pipeline") 
def test_query_success(mock_handle_query):
    mock_core_response = {
        "answer": "This is a test answer.",
        "related_documents": [
            {"id": "doc1", "text": "Test document 1 text", "source": "TestSource1"}
        ],
        "related_questions": [
            {"question_text": "Related Q1?", "similarity": 0.9}
        ]
    }
    mock_handle_query.return_value = mock_core_response

    payload = {
        "question": "What is a test?",
        "vectorizer_params": {"model_type": "local", "model_name": "all-MiniLM-L6-v2", "device": "cpu"},
        "use_bm25": False
    }
    response = client.post("/api/query", json=payload)

    assert response.status_code == 200
    json_response = response.json()
    
    assert json_response["answer"] == mock_core_response["answer"]
    assert len(json_response["source_documents"]) == 1
    assert json_response["source_documents"][0]["text"] == mock_core_response["related_documents"][0]["text"]
    assert json_response["related_questions"][0]["question_text"] == mock_core_response["related_questions"][0]["question_text"]
    assert json_response.get("error") is None
    
    mock_handle_query.assert_called_once_with(
        user_query_text=payload["question"],
        vectorizer_config=payload["vectorizer_params"],
        use_bm25_flag=payload["use_bm25"]
    )

# 2.a. Error Case from Core Logic (400 type)
@patch("api.handle_query_pipeline")
def test_query_core_logic_error_400(mock_handle_query):
    mock_error_message = "Test error from core logic due to Missing required files"
    mock_handle_query.return_value = {"error": mock_error_message}
    payload = {"question": "This will cause a 400 error"} # Default vectorizer_params and use_bm25
    response = client.post("/api/query", json=payload)
    assert response.status_code == 400
    json_response = response.json()
    assert "detail" in json_response
    assert json_response["detail"] == mock_error_message

# 2.b. Error Case from Core Logic (500 type)
@patch("api.handle_query_pipeline")
def test_query_core_logic_error_500(mock_handle_query):
    mock_error_message = "Some other internal server error in core logic"
    mock_handle_query.return_value = {"error": mock_error_message}
    payload = {"question": "This will cause a 500 error"} # Default vectorizer_params and use_bm25
    response = client.post("/api/query", json=payload)
    assert response.status_code == 500
    json_response = response.json()
    assert "detail" in json_response
    assert json_response["detail"] == mock_error_message
    
# 3. Validation Error Case (Invalid Payload)
def test_query_validation_error_missing_question():
    payload = {"not_question": "This is not the question field"} 
    response = client.post("/api/query", json=payload)
    assert response.status_code == 422 

def test_query_validation_error_wrong_type():
    payload = {"question": 12345, "use_bm25": "not_a_boolean"} 
    response = client.post("/api/query", json=payload)
    assert response.status_code == 422

# --- Test for default vectorizer_params logic in /api/query ---
@patch("api.handle_query_pipeline")
def test_query_default_vectorizer_params_local(mock_handle_query):
    mock_handle_query.return_value = {"answer": "Default local works"}
    
    original_azure_endpoint = os.environ.pop("AZURE_OPENAI_ENDPOINT", None)
    original_azure_key = os.environ.pop("AZURE_OPENAI_API_KEY", None)

    try:
        response = client.post("/api/query", json={"question": "Test local default"})
        assert response.status_code == 200
        mock_handle_query.assert_called_once_with(
            user_query_text="Test local default",
            vectorizer_config={
                "model_type": "local",
                "model_name": os.getenv("DEFAULT_LOCAL_MODEL_NAME", "all-MiniLM-L6-v2"),
                "device": os.getenv("DEFAULT_LOCAL_DEVICE", "cpu")
            },
            use_bm25_flag=False 
        )
    finally:
        if original_azure_endpoint is not None:
            os.environ["AZURE_OPENAI_ENDPOINT"] = original_azure_endpoint
        if original_azure_key is not None:
            os.environ["AZURE_OPENAI_API_KEY"] = original_azure_key


@patch("api.handle_query_pipeline")
def test_query_default_vectorizer_params_azure_success(mock_handle_query):
    """Tests Azure default params when all AZURE env vars are correctly set."""
    mock_handle_query.return_value = {"answer": "Default Azure works"}
    
    temp_azure_vars = {
        "AZURE_OPENAI_ENDPOINT": "https://test-endpoint.openai.azure.com/",
        "AZURE_OPENAI_API_KEY": "test-azure-key-for-default-success",
        "AZURE_OPENAI_API_VERSION": "2023-05-15", # Assuming this is the default in api.py or from env
        "AZURE_OPENAI_EMBEDDING_MODEL": "text-embedding-ada-002" # Assuming this is default
    }
    original_env_vars = {}
    for k,v_test in temp_azure_vars.items():
        original_env_vars[k] = os.environ.get(k)
        os.environ[k] = v_test
        
    try:
        response = client.post("/api/query", json={"question": "Test Azure default success"})
        assert response.status_code == 200 
        json_response = response.json()
        assert json_response["answer"] == "Default Azure works"
        
        mock_handle_query.assert_called_once_with(
            user_query_text="Test Azure default success",
            vectorizer_config={
                "model_type": "azure_openai",
                "api_key": temp_azure_vars["AZURE_OPENAI_API_KEY"],
                "api_base": temp_azure_vars["AZURE_OPENAI_ENDPOINT"],
                "api_version": temp_azure_vars["AZURE_OPENAI_API_VERSION"],
                "embedding_model": temp_azure_vars["AZURE_OPENAI_EMBEDDING_MODEL"]
            },
            use_bm25_flag=False
        )
    finally:
        for k,v_orig in original_env_vars.items():
            if v_orig is None: os.environ.pop(k, None)
            else: os.environ[k] = v_orig

@patch("api.handle_query_pipeline")
def test_query_default_vectorizer_params_azure_fail_incomplete_env(mock_handle_query):
    """Tests that an error is raised if Azure default is chosen but env vars are incomplete."""
    # Ensure AZURE_OPENAI_ENDPOINT is set to trigger Azure default path, but API_KEY is missing
    original_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
    original_key = os.environ.get("AZURE_OPENAI_API_KEY")

    os.environ["AZURE_OPENAI_ENDPOINT"] = "https://test-endpoint.openai.azure.com/"
    if "AZURE_OPENAI_API_KEY" in os.environ:
        del os.environ["AZURE_OPENAI_API_KEY"] # Ensure key is missing

    try:
        response = client.post("/api/query", json={"question": "Test Azure default incomplete"})
        # Expecting 500 based on api.py logic:
        # `if not all(k in vectorizer_params_to_use and vectorizer_params_to_use[k] for k in [...]`
        # `raise HTTPException(status_code=500, detail=f"Default Azure OpenAI configuration is incomplete. Missing: {', '.join(missing_params)}")`
        assert response.status_code == 500
        json_response = response.json()
        assert "Default Azure OpenAI configuration is incomplete" in json_response.get("detail", "")
        assert "api_key" in json_response.get("detail", "").lower() # Check if "api_key" is mentioned as missing
        mock_handle_query.assert_not_called() # Pipeline should not be called if config fails
    finally:
        # Restore original environment variables
        if original_endpoint is None: os.environ.pop("AZURE_OPENAI_ENDPOINT", None)
        else: os.environ["AZURE_OPENAI_ENDPOINT"] = original_endpoint
        if original_key is None: os.environ.pop("AZURE_OPENAI_API_KEY", None)
        else: os.environ["AZURE_OPENAI_API_KEY"] = original_key

# Additional test for use_bm25 default value
@patch("api.handle_query_pipeline") 
def test_query_default_use_bm25(mock_handle_query):
    mock_handle_query.return_value = {"answer": "BM25 default test"}
    payload = {
        "question": "Test use_bm25 default",
        # use_bm25 is omitted, should default to False as per api.py
    }
    response = client.post("/api/query", json=payload)
    assert response.status_code == 200
    # Default vectorizer params will be used, check based on env
    expected_default_vectorizer_params = {
        "model_type": "local",
        "model_name": os.getenv("DEFAULT_LOCAL_MODEL_NAME", "all-MiniLM-L6-v2"),
        "device": os.getenv("DEFAULT_LOCAL_DEVICE", "cpu")
    }
    if os.getenv("AZURE_OPENAI_ENDPOINT") and os.getenv("AZURE_OPENAI_API_KEY") and \
       os.getenv("AZURE_OPENAI_API_VERSION") and os.getenv("AZURE_OPENAI_EMBEDDING_MODEL"):
         expected_default_vectorizer_params = {
            "model_type": "azure_openai",
            "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
            "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
            "api_version": os.getenv("AZURE_OPENAI_API_VERSION"),
            "embedding_model": os.getenv("AZURE_OPENAI_EMBEDDING_MODEL")
        }
    
    mock_handle_query.assert_called_once_with(
        user_query_text=payload["question"],
        vectorizer_config=expected_default_vectorizer_params,
        use_bm25_flag=False # This is the key assertion for this test
    )
