"""Core business logic for the document QA system.

This module is intentionally free of any web-framework code so it can be reused
by both the Streamlit UI and the FastAPI service, and unit-tested in isolation.

Multi-tenancy
-------------
All persistent artefacts (FAISS indexes, pickled question/document lists, the
BM25 model and the uploaded source documents) are stored *per tenant* under
``<BASE_DIR>/tenant_data/<tenant_id>/``.  Every public function therefore takes a
``tenant_id`` argument and operates only on that tenant's data, giving complete
data isolation between tenants.

Heavy/optional dependencies
---------------------------
``faiss``, ``sentence_transformers`` and ``rank_bm25`` are only imported inside
the functions that actually need them.  This keeps the module importable (e.g.
for the auth/API layer and its tests) in environments where the ML stack is not
installed.
"""

import os
import re
import pickle
import hashlib

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- Base locations -------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Root directory under which every tenant gets its own isolated sub-directory.
# Overridable via the TENANT_DATA_ROOT env var (useful for tests / deployments).
TENANTS_ROOT = os.path.join(BASE_DIR, "tenant_data")

# A tenant id must be a safe path component (no separators / traversal).
_VALID_TENANT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _tenants_root():
    """Returns the active tenant-data root (env override wins, read lazily)."""
    return os.getenv("TENANT_DATA_ROOT") or TENANTS_ROOT


class TenantPaths:
    """Resolves and holds every file path used for a single tenant."""

    __slots__ = (
        "tenant_id",
        "tenant_dir",
        "documents_dir",
        "index_questions",
        "index_documents",
        "mapping_file",
        "previous_questions_file",
        "questions_file",
        "documents_file",
        "bm25_model_file",
        "processed_files_path",
        "processed_hashes_path",
    )

    def __init__(self, tenant_id):
        self.tenant_id = tenant_id
        self.tenant_dir = os.path.join(_tenants_root(), tenant_id)
        self.documents_dir = os.path.join(self.tenant_dir, "documents")
        self.index_questions = os.path.join(self.tenant_dir, "vector_index_questions.faiss")
        self.index_documents = os.path.join(self.tenant_dir, "vector_index_documents.faiss")
        self.mapping_file = os.path.join(self.tenant_dir, "question_to_doc_mapping.pkl")
        self.previous_questions_file = os.path.join(self.tenant_dir, "previous_questions.pkl")
        self.questions_file = os.path.join(self.tenant_dir, "questions.pkl")
        self.documents_file = os.path.join(self.tenant_dir, "documents.pkl")
        self.bm25_model_file = os.path.join(self.tenant_dir, "bm25_model.pkl")
        self.processed_files_path = os.path.join(self.documents_dir, "processed_files.txt")
        self.processed_hashes_path = os.path.join(self.documents_dir, "processed_hashes.txt")


def get_tenant_paths(tenant_id):
    """Validate ``tenant_id`` and return its :class:`TenantPaths`.

    Raises ``ValueError`` for ids that are empty or contain characters that
    could be used for path traversal (e.g. ``..`` or ``/``).
    """
    if not isinstance(tenant_id, str) or not _VALID_TENANT_ID.match(tenant_id):
        raise ValueError(
            "Invalid tenant_id. Must be 1-64 chars of [A-Za-z0-9_-]."
        )
    return TenantPaths(tenant_id)


# --- Small helpers --------------------------------------------------------

def get_generate_questions_func():
    """Returns the imported generate_questions function (lazy import)."""
    from question_generator import generate_questions as imported_generate_questions
    return imported_generate_questions


def process_documents_and_questions(documents_list, generate_questions_func):
    """Processes documents and generates questions for each of them."""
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


# --- Build / update pipeline ---------------------------------------------

def build_or_update_database(tenant_id, uploaded_file_paths, chunk_sizes,
                             vectorizer_params, use_bm25=False):
    """Builds or updates the vector database for a single tenant.

    Args:
        tenant_id (str): The tenant whose corpus is being built.
        uploaded_file_paths (list): Paths to newly uploaded files.
        chunk_sizes (list): Integers used for chunking documents.
        vectorizer_params (dict): Parameters for the vectorizer.
        use_bm25 (bool): Whether to build/update the BM25 model.

    Returns:
        dict: A status message and any relevant statistics.
    """
    # Lazy heavy imports
    import faiss
    from data_loader import load_documents
    from vectorizer import vectorize_questions, vectorize_documents, build_vector_db
    from rank_bm25 import BM25Okapi

    paths = get_tenant_paths(tenant_id)
    os.makedirs(paths.documents_dir, exist_ok=True)

    # Load records of previously processed files
    if os.path.exists(paths.processed_files_path):
        with open(paths.processed_files_path, "r") as pf:
            processed_files_names = set(line.strip() for line in pf.readlines())
    else:
        processed_files_names = set()

    if os.path.exists(paths.processed_hashes_path):
        with open(paths.processed_hashes_path, "r") as ph:
            processed_hashes = set(line.strip() for line in ph.readlines())
    else:
        processed_hashes = set()

    new_files_to_process_info = []  # list of {name, path, hash}

    for uploaded_file_path in uploaded_file_paths:
        file_name = os.path.basename(uploaded_file_path)
        dest_path = os.path.join(paths.documents_dir, file_name)

        # Copy uploaded file into the tenant's documents dir for hashing/processing.
        if os.path.abspath(uploaded_file_path) != os.path.abspath(dest_path):
            with open(uploaded_file_path, "rb") as src, open(dest_path, "wb") as dst:
                dst.write(src.read())

        file_hash = generate_file_hash(dest_path)

        if file_hash not in processed_hashes:
            new_files_to_process_info.append(
                {"name": file_name, "path": dest_path, "hash": file_hash}
            )
        else:
            print(f"File {file_name} (hash: {file_hash}) already processed. Skipping.")
            # Remove the freshly-copied duplicate (only if we copied it in).
            if os.path.abspath(uploaded_file_path) != os.path.abspath(dest_path):
                os.remove(dest_path)

    if not new_files_to_process_info:
        return {"status": "No new documents to process."}

    # Load existing data if available
    try:
        with open(paths.questions_file, "rb") as f:
            existing_questions = pickle.load(f)
    except FileNotFoundError:
        existing_questions = []
    try:
        with open(paths.documents_file, "rb") as f:
            existing_documents = pickle.load(f)
    except FileNotFoundError:
        existing_documents = []
    try:
        with open(paths.mapping_file, "rb") as f:
            existing_mapping = pickle.load(f)
    except FileNotFoundError:
        existing_mapping = {}

    newly_loaded_documents = load_documents(
        paths.documents_dir,
        chunk_sizes=chunk_sizes,
        specific_files=[info["path"] for info in new_files_to_process_info],
    )

    if not newly_loaded_documents:
        return {"status": "No new documents were successfully loaded or extracted."}

    # Generate questions for new documents
    generate_questions_fn = get_generate_questions_func()
    new_questions, new_question_to_doc_mapping = process_documents_and_questions(
        newly_loaded_documents, generate_questions_fn
    )

    if not new_questions:
        return {"status": "No new questions generated from the new documents."}

    all_documents = existing_documents + newly_loaded_documents
    all_questions = existing_questions + new_questions
    all_question_to_doc_mapping = {**existing_mapping, **new_question_to_doc_mapping}

    print("Vectorizing all questions...")
    question_vectors = vectorize_questions(all_questions, **vectorizer_params)
    if question_vectors.size == 0:
        return {"error": "No question vectors were generated."}

    print("Vectorizing all documents...")
    document_vectors = vectorize_documents(all_documents, **vectorizer_params)
    if document_vectors.size == 0:
        return {"error": "No document vectors were generated."}

    if question_vectors.shape[1] != document_vectors.shape[1]:
        return {"error": "Question and document vector dimensions do not match."}

    indices = build_vector_db(question_vectors, document_vectors)

    faiss.write_index(indices["questions"], paths.index_questions)
    faiss.write_index(indices["documents"], paths.index_documents)

    with open(paths.mapping_file, "wb") as f:
        pickle.dump(all_question_to_doc_mapping, f)
    with open(paths.questions_file, "wb") as f:
        pickle.dump(all_questions, f)
    with open(paths.documents_file, "wb") as f:
        pickle.dump(all_documents, f)
    with open(paths.previous_questions_file, "wb") as f:
        pickle.dump(all_questions, f)

    # Update processed-files tracking
    for info in new_files_to_process_info:
        processed_files_names.add(info["name"])
        processed_hashes.add(info["hash"])

    with open(paths.processed_files_path, "w") as pf:
        for fname in processed_files_names:
            pf.write(f"{fname}\n")
    with open(paths.processed_hashes_path, "w") as ph:
        for fhash in processed_hashes:
            ph.write(f"{fhash}\n")

    if use_bm25:
        print("Building BM25 model...")
        tokenized_corpus = [doc["text"].split() for doc in all_documents]
        bm25_model = BM25Okapi(tokenized_corpus)
        with open(paths.bm25_model_file, "wb") as f:
            pickle.dump(bm25_model, f)
        print("BM25 model built and saved.")
    elif os.path.exists(paths.bm25_model_file):
        os.remove(paths.bm25_model_file)
        print("BM25 model file removed as per 'use_bm25=False'.")

    return {
        "status": "Vector database built/updated successfully.",
        "total_questions": len(all_questions),
        "total_documents": len(all_documents),
        "faiss_questions_count": indices["questions"].ntotal,
        "faiss_documents_count": indices["documents"].ntotal,
        "new_files_processed_count": len(new_files_to_process_info),
    }


# --- Query pipeline -------------------------------------------------------

def query_documents(tenant_id, user_query, vectorizer_params, use_bm25=False):
    """Queries a tenant's vector database and returns an answer + sources.

    Returns a dict with either an ``answer`` (and ``related_*``) or an ``error``.
    """
    # Lazy heavy imports
    import faiss
    from retriever import retrieve_documents
    from answer_generator import generate_final_answer

    paths = get_tenant_paths(tenant_id)

    required_files = [
        paths.index_questions,
        paths.index_documents,
        paths.mapping_file,
        paths.questions_file,
        paths.documents_file,
    ]
    if use_bm25:
        required_files.append(paths.bm25_model_file)

    missing_files_list = [f for f in required_files if not os.path.exists(f)]
    if missing_files_list:
        # Report basenames only; absolute server paths are not exposed to clients.
        missing_names = ", ".join(os.path.basename(f) for f in missing_files_list)
        return {
            "error": f"Missing required files: {missing_names}. "
                     f"Please rebuild the database."
        }

    try:
        index_questions = faiss.read_index(paths.index_questions)
        index_documents = faiss.read_index(paths.index_documents)
        with open(paths.mapping_file, "rb") as f:
            question_to_doc_mapping = pickle.load(f)
        with open(paths.questions_file, "rb") as f:
            questions = pickle.load(f)
        with open(paths.documents_file, "rb") as f:
            documents = pickle.load(f)

        bm25_model = None
        if use_bm25:
            with open(paths.bm25_model_file, "rb") as f:
                bm25_model = pickle.load(f)
    except Exception as e:  # noqa: BLE001 - surfaced to caller as an error string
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
            bm25_model=bm25_model,
        )
    except Exception as e:  # noqa: BLE001
        return {"error": f"Error during document retrieval: {str(e)}"}

    # retrieve_documents may return None on internal error (it swallows exceptions).
    if not retrieval_results:
        return {"error": "Retrieval failed to produce results."}

    if not retrieval_results.get("related_questions") and not retrieval_results.get("related_documents"):
        return {"answer": "No relevant documents found for your query.",
                "related_documents": [], "related_questions": []}

    try:
        relevant_docs_text = [res["text"] for res in retrieval_results["related_documents"]]
        context = "\n\n".join(relevant_docs_text)
        final_answer = generate_final_answer(context, user_query)
        return {
            "answer": final_answer,
            "related_documents": retrieval_results["related_documents"],
            "related_questions": retrieval_results["related_questions"],
        }
    except Exception as e:  # noqa: BLE001
        return {"error": f"Error generating final answer: {str(e)}"}


def get_previous_questions(tenant_id):
    """Loads and returns a tenant's list of previously generated questions."""
    paths = get_tenant_paths(tenant_id)
    if os.path.exists(paths.previous_questions_file):
        with open(paths.previous_questions_file, "rb") as f:
            return pickle.load(f)
    return []


def verify_data_consistency_core(tenant_id):
    """Verifies data consistency for a tenant's core files.

    Returns a list of human-readable issue/info strings.
    """
    import faiss  # lazy

    paths = get_tenant_paths(tenant_id)
    issues = []
    files_to_check = {
        paths.questions_file: (list, "Questions list"),
        paths.documents_file: (list, "Documents list"),
        paths.mapping_file: (dict, "Question-document mapping"),
        paths.index_questions: (None, "FAISS Question Index"),
        paths.index_documents: (None, "FAISS Document Index"),
    }

    for filepath, (expected_type, desc) in files_to_check.items():
        if not os.path.exists(filepath):
            issues.append(f"Warning: {desc} file does not exist: {filepath}")
            continue

        if expected_type:  # pickle files
            try:
                with open(filepath, "rb") as f:
                    data = pickle.load(f)
                if not isinstance(data, expected_type):
                    issues.append(
                        f"Warning: {desc} type incorrect. Expected {expected_type}, got {type(data)}."
                    )
                issues.append(f"Info: {desc} size: {len(data)}")
            except Exception as e:  # noqa: BLE001
                issues.append(f"Error loading {desc} from {filepath}: {str(e)}")
        else:  # FAISS indexes
            issues.append(f"Info: {desc} file exists: {filepath}")
            if filepath == paths.index_questions and os.path.exists(paths.questions_file):
                try:
                    idx = faiss.read_index(filepath)
                    with open(paths.questions_file, "rb") as f_q:
                        q_list = pickle.load(f_q)
                    if idx.ntotal != len(q_list):
                        issues.append(
                            f"Warning: {desc} count ({idx.ntotal}) != questions list count ({len(q_list)})"
                        )
                except Exception as e:  # noqa: BLE001
                    issues.append(f"Error comparing {desc} and questions list: {str(e)}")

            if filepath == paths.index_documents and os.path.exists(paths.documents_file):
                try:
                    idx = faiss.read_index(filepath)
                    with open(paths.documents_file, "rb") as f_d:
                        d_list = pickle.load(f_d)
                    if idx.ntotal != len(d_list):
                        issues.append(
                            f"Warning: {desc} count ({idx.ntotal}) != documents list count ({len(d_list)})"
                        )
                except Exception as e:  # noqa: BLE001
                    issues.append(f"Error comparing {desc} and documents list: {str(e)}")
    return issues


# --- Orchestration helpers (thin wrappers used by the API layer) ----------

def handle_document_processing_pipeline(tenant_id, uploaded_file_paths_list,
                                        chunk_sizes_list, vectorizer_config,
                                        build_bm25_flag):
    """Orchestrates the document processing pipeline for a tenant."""
    print(f"[tenant={tenant_id}] Process documents: {uploaded_file_paths_list}")

    if vectorizer_config.get("model_type") == "azure_openai":
        vectorizer_config = dict(vectorizer_config)  # avoid mutating caller's dict
        vectorizer_config["api_key"] = vectorizer_config.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY")
        vectorizer_config["api_base"] = vectorizer_config.get("api_base") or os.getenv("AZURE_OPENAI_ENDPOINT")
        if not all(vectorizer_config.get(k) for k in ["api_key", "api_base", "api_version", "embedding_model"]):
            return {"error": "Missing Azure OpenAI configuration details in vectorizer_params."}

    result = build_or_update_database(
        tenant_id=tenant_id,
        uploaded_file_paths=uploaded_file_paths_list,
        chunk_sizes=chunk_sizes_list,
        vectorizer_params=vectorizer_config,
        use_bm25=build_bm25_flag,
    )
    print(f"Processing result: {result}")
    return result


def handle_query_pipeline(tenant_id, user_query_text, vectorizer_config, use_bm25_flag):
    """Orchestrates the query pipeline for a tenant."""
    print(f"[tenant={tenant_id}] Query: {user_query_text}")

    if vectorizer_config.get("model_type") == "azure_openai":
        vectorizer_config = dict(vectorizer_config)  # avoid mutating caller's dict
        vectorizer_config["api_key"] = vectorizer_config.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY")
        vectorizer_config["api_base"] = vectorizer_config.get("api_base") or os.getenv("AZURE_OPENAI_ENDPOINT")
        if not all(vectorizer_config.get(k) for k in ["api_key", "api_base", "api_version", "embedding_model"]):
            return {"error": "Missing Azure OpenAI configuration details in vectorizer_params."}

    result = query_documents(
        tenant_id=tenant_id,
        user_query=user_query_text,
        vectorizer_params=vectorizer_config,
        use_bm25=use_bm25_flag,
    )
    print(f"Query result keys: {list(result.keys())}")
    return result
