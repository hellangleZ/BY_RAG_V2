import os
import pickle
import faiss
import hashlib
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi

# Functions from local modules - these will be called by functions in this file
from data_loader import load_documents
from vectorizer import vectorize_questions, vectorize_documents, get_vector_model
from retriever import retrieve_documents
from answer_generator import generate_final_answer
from question_generator import generate_questions as imported_generate_questions

# Load environment variables
load_dotenv()

# Define constants for file paths
# It's generally better to pass these as parameters or configure them externally
# For now, we define them here, assuming a certain directory structure.
# Consider making these configurable if the app structure changes.
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 

INDEX_FILE_QUESTIONS = os.path.join(BASE_DIR, "vector_index_questions.faiss")
INDEX_FILE_DOCUMENTS = os.path.join(BASE_DIR, "vector_index_documents.faiss")
MAPPING_FILE = os.path.join(BASE_DIR, "question_to_doc_mapping.pkl")
PREVIOUS_QUESTIONS_FILE = os.path.join(BASE_DIR, "previous_questions.pkl")
QUESTIONS_FILE = os.path.join(BASE_DIR, "questions.pkl")
DOCUMENTS_FILE = os.path.join(BASE_DIR, "documents.pkl")
BM25_MODEL_FILE = os.path.join(BASE_DIR, 'bm25_model.pkl')
DOCUMENTS_DIR = os.path.join(BASE_DIR, "documents")
PROCESSED_FILES_PATH = os.path.join(DOCUMENTS_DIR, "processed_files.txt")
PROCESSED_HASHES_PATH = os.path.join(DOCUMENTS_DIR, "processed_hashes.txt")


def get_generate_questions_func():
    """Returns the imported generate_questions function."""
    return imported_generate_questions

def process_documents_and_questions(documents_list, generate_questions_func):
    """
    Processes documents and generates questions.
    """
    print("Starting document processing and question generation...")
    print(f"Number of documents: {len(documents_list)}")
    
    questions = []
    question_to_doc_mapping = {}
    
    for doc in documents_list:
        generated_qs = generate_questions_func([doc])
        questions.extend(generated_qs)
        question_to_doc_mapping.update({q: doc["id"] for q in generated_qs})
    
    print("Document processing finished.")
    return questions, question_to_doc_mapping

def generate_file_hash(file_path):
    """Generates the SHA256 hash of a file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def build_or_update_database(uploaded_file_paths, chunk_sizes, vectorizer_params, use_bm25=False):
    """
    Builds or updates the vector database and related files.
    Manages file processing, vectorization, and saving of indexes and mappings.
    Args:
        uploaded_file_paths (list): List of paths to newly uploaded files.
        chunk_sizes (list): List of integers for chunking documents.
        vectorizer_params (dict): Parameters for the vectorizer.
        use_bm25 (bool): Whether to build/update the BM25 model.
    Returns:
        dict: A status message and any relevant statistics.
    """
    os.makedirs(DOCUMENTS_DIR, exist_ok=True)

    # Load records of previously processed files
    if os.path.exists(PROCESSED_FILES_PATH):
        with open(PROCESSED_FILES_PATH, "r") as pf:
            processed_files_names = set(line.strip() for line in pf.readlines())
    else:
        processed_files_names = set()

    if os.path.exists(PROCESSED_HASHES_PATH):
        with open(PROCESSED_HASHES_PATH, "r") as ph:
            processed_hashes = set(line.strip() for line in ph.readlines())
    else:
        processed_hashes = set()

    new_files_to_process_info = [] # Store (original_path, dest_path, hash)

    for uploaded_file_path in uploaded_file_paths:
        file_name = os.path.basename(uploaded_file_path)
        dest_path = os.path.join(DOCUMENTS_DIR, file_name)
        
        # Copy uploaded file to documents_dir for hashing and potential processing
        # This assumes uploaded_file_path is temporary or outside DOCUMENTS_DIR
        if uploaded_file_path != dest_path: # Avoid copying if already in place
             with open(uploaded_file_path, "rb") as src, open(dest_path, "wb") as dst:
                dst.write(src.read())

        file_hash = generate_file_hash(dest_path)

        if file_hash not in processed_hashes:
            new_files_to_process_info.append({"name": file_name, "path": dest_path, "hash": file_hash})
        else:
            print(f"File {file_name} (hash: {file_hash}) has already been processed. Skipping.")
            # Optionally remove the copied file if it's a duplicate and not needed
            if uploaded_file_path != dest_path:
                 os.remove(dest_path)


    if not new_files_to_process_info:
        return {"status": "No new documents to process."}

    # Load existing data if available
    try:
        with open(QUESTIONS_FILE, "rb") as f: existing_questions = pickle.load(f)
    except FileNotFoundError: existing_questions = []
    try:
        with open(DOCUMENTS_FILE, "rb") as f: existing_documents = pickle.load(f)
    except FileNotFoundError: existing_documents = []
    try:
        with open(MAPPING_FILE, "rb") as f: existing_mapping = pickle.load(f)
    except FileNotFoundError: existing_mapping = {}

    # Process only new files
    # Note: load_documents expects a directory, so we pass DOCUMENTS_DIR
    # and it should internally only process files not yet processed if designed that way,
    # or we rely on our new_files_to_process_info to guide it.
    # For simplicity, we assume load_documents can take a list of specific file paths to load.
    # If load_documents processes a directory, it needs modification or careful handling.
    
    # Assuming load_documents is adapted to take a list of file paths
    # For now, let's assume it still scans DOCUMENTS_DIR but we only add new files to it.
    
    # The current load_documents seems to scan the entire directory.
    # This means we need to ensure only the *new* files are present if we don't want to re-process everything.
    # Or, modify load_documents to accept a list of file paths.
    # For this refactoring, we'll assume load_documents processes what's in DOCUMENTS_DIR
    # and we've only added new files there.

    newly_loaded_documents = load_documents(DOCUMENTS_DIR, chunk_sizes=chunk_sizes, specific_files=[info["path"] for info in new_files_to_process_info])

    if not newly_loaded_documents:
        # Clean up files that were copied but didn't result in loaded docs (e.g. empty or wrong format)
        for info in new_files_to_process_info:
            if info["path"] != uploaded_file_paths[new_files_to_process_info.index(info)]: # if it was a copy
                os.remove(info["path"])
        return {"status": "No new documents were successfully loaded or extracted."}

    # Generate questions for new documents
    generate_questions_fn = get_generate_questions_func()
    new_questions, new_question_to_doc_mapping = process_documents_and_questions(newly_loaded_documents, generate_questions_fn)

    if not new_questions:
        # Clean up
        for info in new_files_to_process_info:
             if info["path"] != uploaded_file_paths[new_files_to_process_info.index(info)]:
                os.remove(info["path"])
        return {"status": "No new questions generated from the new documents."}

    all_documents = existing_documents + newly_loaded_documents
    all_questions = existing_questions + new_questions
    all_question_to_doc_mapping = {**existing_mapping, **new_question_to_doc_mapping}

    print("Vectorizing all questions...")
    question_vectors = vectorize_questions(all_questions, **vectorizer_params)
    if question_vectors.size == 0:
        return {"status": "Error: No question vectors were generated."}

    print("Vectorizing all documents...")
    document_vectors = vectorize_documents(all_documents, **vectorizer_params)
    if document_vectors.size == 0:
        return {"status": "Error: No document vectors were generated."}

    if question_vectors.shape[1] != document_vectors.shape[1]:
        return {"status": "Error: Question and document vector dimensions do not match."}

    indices = build_vector_db(question_vectors, document_vectors)
    
    faiss.write_index(indices['questions'], INDEX_FILE_QUESTIONS)
    faiss.write_index(indices['documents'], INDEX_FILE_DOCUMENTS)

    with open(MAPPING_FILE, "wb") as f: pickle.dump(all_question_to_doc_mapping, f)
    with open(QUESTIONS_FILE, "wb") as f: pickle.dump(all_questions, f)
    with open(DOCUMENTS_FILE, "wb") as f: pickle.dump(all_documents, f)
    with open(PREVIOUS_QUESTIONS_FILE, "wb") as f: pickle.dump(all_questions, f) # Legacy?

    # Update processed files tracking
    for info in new_files_to_process_info:
        processed_files_names.add(info["name"])
        processed_hashes.add(info["hash"])
        # Do not delete the source file from DOCUMENTS_DIR here as it's part of the corpus

    with open(PROCESSED_FILES_PATH, "w") as pf:
        for fname in processed_files_names: pf.write(f"{fname}\n")
    with open(PROCESSED_HASHES_PATH, "w") as ph:
        for fhash in processed_hashes: ph.write(f"{fhash}\n")

    if use_bm25:
        print("Building BM25 model...")
        tokenized_corpus = [doc['text'].split() for doc in all_documents]
        bm25_model = BM25Okapi(tokenized_corpus)
        with open(BM25_MODEL_FILE, 'wb') as f: pickle.dump(bm25_model, f)
        print("BM25 model built and saved.")
    elif os.path.exists(BM25_MODEL_FILE):
        os.remove(BM25_MODEL_FILE)
        print("BM25 model file removed as per 'use_bm25=False'.")

    return {
        "status": "Vector database built/updated successfully.",
        "total_questions": len(all_questions),
        "total_documents": len(all_documents),
        "faiss_questions_count": indices['questions'].ntotal,
        "faiss_documents_count": indices['documents'].ntotal,
        "new_files_processed_count": len(new_files_to_process_info)
    }

def query_documents(user_query, vectorizer_params, use_bm25=False):
    """
    Queries the vector database and returns relevant documents and answers.
    Args:
        user_query (str): The user's question.
        vectorizer_params (dict): Parameters for the vectorizer.
        use_bm25 (bool): Whether to use BM25 for retrieval.
    Returns:
        dict: Contains the answer and related documents, or an error message.
    """
    required_files = [
        INDEX_FILE_QUESTIONS, INDEX_FILE_DOCUMENTS, MAPPING_FILE,
        QUESTIONS_FILE, DOCUMENTS_FILE
    ]
    if use_bm25:
        required_files.append(BM25_MODEL_FILE)

    missing_files_list = [f for f in required_files if not os.path.exists(f)]
    if missing_files_list:
        return {"error": f"Missing required files: {', '.join(missing_files_list)}. Please rebuild the database."}

    try:
        index_questions = faiss.read_index(INDEX_FILE_QUESTIONS)
        index_documents = faiss.read_index(INDEX_FILE_DOCUMENTS)
        with open(MAPPING_FILE, "rb") as f: question_to_doc_mapping = pickle.load(f)
        with open(QUESTIONS_FILE, "rb") as f: questions = pickle.load(f)
        with open(DOCUMENTS_FILE, "rb") as f: documents = pickle.load(f)
        
        bm25_model = None
        if use_bm25:
            with open(BM25_MODEL_FILE, 'rb') as f: bm25_model = pickle.load(f)

    except Exception as e:
        return {"error": f"Error loading database files: {str(e)}"}

    if index_questions.ntotal != len(questions):
        return {"error": "Mismatch between FAISS question index size and questions list length."}
    if index_documents.ntotal != len(documents):
        return {"error": "Mismatch between FAISS document index size and documents list length."}

    try:
        retrieval_results = retrieve_documents(
            user_query=user_query,
            index_questions=index_questions,
            index_documents=index_documents,
            questions=questions,
            question_to_doc_mapping=question_to_doc_mapping,
            documents=documents,
            vectorizer_params=vectorizer_params,
            bm25_model=bm25_model
        )
    except Exception as e:
        return {"error": f"Error during document retrieval: {str(e)}"}

    if not retrieval_results["related_questions"] and not retrieval_results["related_documents"]:
        return {"answer": "No relevant documents found for your query."}

    try:
        relevant_docs_text = [res["text"] for res in retrieval_results["related_documents"]]
        context = "\n\n".join(relevant_docs_text)
        final_answer = generate_final_answer(context, user_query)
        return {
            "answer": final_answer,
            "related_documents": retrieval_results["related_documents"],
            "related_questions": retrieval_results["related_questions"]
        }
    except Exception as e:
        return {"error": f"Error generating final answer: {str(e)}"}

def get_previous_questions():
    """Loads and returns the list of previously generated questions."""
    if os.path.exists(PREVIOUS_QUESTIONS_FILE):
        with open(PREVIOUS_QUESTIONS_FILE, "rb") as f:
            return pickle.load(f)
    return []

def verify_data_consistency_core():
    """Verifies data consistency for core files and returns a list of issues."""
    issues = []
    files_to_check = {
        QUESTIONS_FILE: (list, "Questions list"),
        DOCUMENTS_FILE: (list, "Documents list"),
        MAPPING_FILE: (dict, "Question-document mapping"),
        INDEX_FILE_QUESTIONS: (None, "FAISS Question Index"),
        INDEX_FILE_DOCUMENTS: (None, "FAISS Document Index")
    }
    
    for filepath, (expected_type, desc) in files_to_check.items():
        if not os.path.exists(filepath):
            issues.append(f"Warning: {desc} file does not exist: {filepath}")
            continue
            
        if expected_type: # For pickle files
            try:
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                if not isinstance(data, expected_type):
                    issues.append(f"Warning: {desc} type incorrect. Expected {expected_type}, got {type(data)}.")
                issues.append(f"Info: {desc} size: {len(data)}")
            except Exception as e:
                issues.append(f"Error loading {desc} from {filepath}: {str(e)}")
        else: # For FAISS indexes or other non-pickle files
             issues.append(f"Info: {desc} file exists: {filepath}")
             if filepath == INDEX_FILE_QUESTIONS and os.path.exists(QUESTIONS_FILE):
                try:
                    idx = faiss.read_index(filepath)
                    with open(QUESTIONS_FILE, "rb") as f_q: q_list = pickle.load(f_q)
                    if idx.ntotal != len(q_list):
                        issues.append(f"Warning: {desc} count ({idx.ntotal}) != questions list count ({len(q_list)})")
                except Exception as e:
                    issues.append(f"Error comparing {desc} and questions list: {str(e)}")

             if filepath == INDEX_FILE_DOCUMENTS and os.path.exists(DOCUMENTS_FILE):
                try:
                    idx = faiss.read_index(filepath)
                    with open(DOCUMENTS_FILE, "rb") as f_d: d_list = pickle.load(f_d)
                    if idx.ntotal != len(d_list):
                        issues.append(f"Warning: {desc} count ({idx.ntotal}) != documents list count ({len(d_list)})")
                except Exception as e:
                    issues.append(f"Error comparing {desc} and documents list: {str(e)}")
    return issues

# Example of how vectorizer_params would look:
# vectorizer_params_local = {
#     "model_type": "local",
#     "model_name": "all-mpnet-base-v2", # or another SentenceTransformer model
#     "device": "cpu" # or "cuda"
# }
# vectorizer_params_azure = {
#     "model_type": "azure_openai",
#     "api_key": os.getenv("AZURE_OPENAI_API_KEY"),
#     "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
#     "api_version": "2023-05-15", # or your specific version
#     "embedding_model": "text-embedding-ada-002" # or your model deployment name
# }
# Note: actual API keys and endpoints should be loaded from .env or other secure config
print(f"AZURE_OPENAI_ENDPOINT in core_logic.py: {os.getenv('AZURE_OPENAI_ENDPOINT')}")
print(f"BASE_DIR in core_logic.py: {BASE_DIR}")
print(f"INDEX_FILE_QUESTIONS in core_logic.py: {INDEX_FILE_QUESTIONS}")

# A function to simulate the main logic that was in app.py's build tab
# This would be called by an API endpoint eventually.
def handle_document_processing_pipeline(uploaded_file_paths_list, chunk_sizes_list, vectorizer_config, build_bm25_flag):
    """
    Orchestrates the document processing pipeline.
    This function is a placeholder for the logic that would be triggered by an API call.
    """
    print(f"Received request to process documents: {uploaded_file_paths_list}")
    print(f"Chunk sizes: {chunk_sizes_list}, Vectorizer: {vectorizer_config['model_type']}, BM25: {build_bm25_flag}")

    # Make sure vectorizer_config contains necessary Azure details if model_type is azure_openai
    if vectorizer_config.get("model_type") == "azure_openai":
        if not all(k in vectorizer_config for k in ["api_key", "api_base", "api_version", "embedding_model"]):
            return {"error": "Missing Azure OpenAI configuration details in vectorizer_params."}
        # Ensure environment variables are loaded if they are used for defaults
        vectorizer_config["api_key"] = vectorizer_config.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY")
        vectorizer_config["api_base"] = vectorizer_config.get("api_base") or os.getenv("AZURE_OPENAI_ENDPOINT")
        # api_version and embedding_model usually don't have defaults from .env in the same way

    # The `uploaded_file_paths_list` should be paths to files stored temporarily by the API server.
    # These files will be copied to the `DOCUMENTS_DIR` by `build_or_update_database`.
    
    result = build_or_update_database(
        uploaded_file_paths=uploaded_file_paths_list,
        chunk_sizes=chunk_sizes_list,
        vectorizer_params=vectorizer_config,
        use_bm25=build_bm25_flag
    )
    
    print(f"Processing result: {result}")
    return result

# A function to simulate the main logic that was in app.py's query tab
# This would be called by an API endpoint eventually.
def handle_query_pipeline(user_query_text, vectorizer_config, use_bm25_flag):
    """
    Orchestrates the query pipeline.
    This function is a placeholder for the logic that would be triggered by an API call.
    """
    print(f"Received query: {user_query_text}")
    print(f"Vectorizer: {vectorizer_config['model_type']}, BM25: {use_bm25_flag}")

    # Similar configuration check as in document processing
    if vectorizer_config.get("model_type") == "azure_openai":
        if not all(k in vectorizer_config for k in ["api_key", "api_base", "api_version", "embedding_model"]):
            return {"error": "Missing Azure OpenAI configuration details in vectorizer_params."}
        vectorizer_config["api_key"] = vectorizer_config.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY")
        vectorizer_config["api_base"] = vectorizer_config.get("api_base") or os.getenv("AZURE_OPENAI_ENDPOINT")

    result = query_documents(
        user_query=user_query_text,
        vectorizer_params=vectorizer_config,
        use_bm25=use_bm25_flag
    )
    
    print(f"Query result: {result}")
    return result

if __name__ == '__main__':
    # Example Usage (for testing core_logic.py directly)
    print("Testing core_logic.py...")

    # Create dummy files and directories for testing
    os.makedirs(DOCUMENTS_DIR, exist_ok=True)
    
    # Dummy file 1
    with open(os.path.join(DOCUMENTS_DIR, "test_doc1.txt"), "w") as f:
        f.write("This is the first test document about apples.\nApples are a type of fruit.")
    # Dummy file 2
    with open(os.path.join(DOCUMENTS_DIR, "test_doc2.txt"), "w") as f:
        f.write("This is the second test document about bananas.\nBananas are yellow and curved.")

    # These paths would be provided by the API layer after saving uploaded files
    test_uploaded_files = [
        os.path.join(DOCUMENTS_DIR, "test_doc1.txt"),
        os.path.join(DOCUMENTS_DIR, "test_doc2.txt")
    ]

    # Define vectorizer parameters (using local for simplicity in testing)
    test_vectorizer_params = {
        "model_type": "local",
        "model_name": "all-MiniLM-L6-v2", # A smaller, faster model for testing
        "device": "cpu"
    }
    # For Azure:
    # test_vectorizer_params = {
    #     "model_type": "azure_openai",
    #     "api_key": os.getenv("AZURE_OPENAI_API_KEY"), # Make sure .env is populated
    #     "api_base": os.getenv("AZURE_OPENAI_ENDPOINT"),
    #     "api_version": "2023-05-15", 
    #     "embedding_model": "text-embedding-ada-002" 
    # }
    # if not test_vectorizer_params["api_key"] or not test_vectorizer_params["api_base"]:
    #     print("Skipping Azure OpenAI tests as API key/endpoint not set in .env")
    # else:
    #     # Potentially run Azure tests if configured

    print("\n--- Testing Document Processing Pipeline ---")
    processing_result = handle_document_processing_pipeline(
        uploaded_file_paths_list=test_uploaded_files,
        chunk_sizes_list=[100, 200], # Example chunk sizes
        vectorizer_config=test_vectorizer_params,
        build_bm25_flag=True
    )
    print(f"Processing pipeline result: {processing_result}")

    if "error" not in processing_result.get("status", "").lower():
        print("\n--- Testing Query Pipeline ---")
        query_result = handle_query_pipeline(
            user_query_text="What are apples?",
            vectorizer_config=test_vectorizer_params,
            use_bm25_flag=True
        )
        print(f"Query pipeline result: {query_result}")

        print("\n--- Testing Data Consistency Check ---")
        consistency_issues = verify_data_consistency_core()
        if consistency_issues:
            print("Consistency Issues Found:")
            for issue in consistency_issues:
                print(f"- {issue}")
        else:
            print("No consistency issues found.")
    else:
        print("Skipping query pipeline and consistency check due to processing error.")
    
    # Clean up dummy files (optional, good for rerunning tests)
    # for f_path in test_uploaded_files:
    #     if os.path.exists(f_path): os.remove(f_path)
    # if os.path.exists(INDEX_FILE_QUESTIONS): os.remove(INDEX_FILE_QUESTIONS)
    # if os.path.exists(INDEX_FILE_DOCUMENTS): os.remove(INDEX_FILE_DOCUMENTS)
    # if os.path.exists(MAPPING_FILE): os.remove(MAPPING_FILE)
    # if os.path.exists(QUESTIONS_FILE): os.remove(QUESTIONS_FILE)
    # if os.path.exists(DOCUMENTS_FILE): os.remove(DOCUMENTS_FILE)
    # if os.path.exists(BM25_MODEL_FILE): os.remove(BM25_MODEL_FILE)
    # if os.path.exists(PREVIOUS_QUESTIONS_FILE): os.remove(PREVIOUS_QUESTIONS_FILE)
    # if os.path.exists(PROCESSED_FILES_PATH): os.remove(PROCESSED_FILES_PATH)
    # if os.path.exists(PROCESSED_HASHES_PATH): os.remove(PROCESSED_HASHES_PATH)
    # if os.path.exists(DOCUMENTS_DIR): os.rmdir(DOCUMENTS_DIR) # only if empty

    print("\nCore logic testing finished.")
