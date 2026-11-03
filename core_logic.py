"""Core business logic for the document QA system.

This module is intentionally free of any web-framework code so it can be reused
by the FastAPI service, and unit-tested in isolation.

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
import hashlib
import logging

from dotenv import load_dotenv

from secure_pickle import secure_pickle_dump, secure_pickle_load

# Load environment variables
load_dotenv()

# Configure logging
logger = logging.getLogger(__name__)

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
    logger.info("Starting document processing and question generation...")
    logger.info(f"Number of documents: {len(documents_list)}")

    questions = []
    question_to_doc_mapping = {}

    for doc in documents_list:
        generated_qs = generate_questions_func([doc])
        questions.extend(generated_qs)
        question_to_doc_mapping.update({q: doc["id"] for q in generated_qs})

    logger.info("Document processing finished.")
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
            logger.info(f"File {file_name} (hash: {file_hash}) already processed. Skipping.")
            # Remove the freshly-copied duplicate (only if we copied it in).
            if os.path.abspath(uploaded_file_path) != os.path.abspath(dest_path):
                os.remove(dest_path)

    if not new_files_to_process_info:
        return {"status": "No new documents to process."}

    # Load existing data if available
    try:
        existing_questions = secure_pickle_load(paths.questions_file)
    except FileNotFoundError:
        existing_questions = []
    except ValueError as e:
        logger.warning(f"Questions file integrity check failed, starting fresh: {e}")
        existing_questions = []
    try:
        existing_documents = secure_pickle_load(paths.documents_file)
    except FileNotFoundError:
        existing_documents = []
    except ValueError as e:
        logger.warning(f"Documents file integrity check failed, starting fresh: {e}")
        existing_documents = []
    try:
        existing_mapping = secure_pickle_load(paths.mapping_file)
    except FileNotFoundError:
        existing_mapping = {}
    except ValueError as e:
        logger.warning(f"Mapping file integrity check failed, starting fresh: {e}")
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

    logger.info("Vectorizing all questions...")
    question_vectors = vectorize_questions(all_questions, **vectorizer_params)
    if question_vectors.size == 0:
        return {"error": "No question vectors were generated."}

    logger.info("Vectorizing all documents...")
    document_vectors = vectorize_documents(all_documents, **vectorizer_params)
    if document_vectors.size == 0:
        return {"error": "No document vectors were generated."}

    if question_vectors.shape[1] != document_vectors.shape[1]:
        return {"error": "Question and document vector dimensions do not match."}

    indices = build_vector_db(question_vectors, document_vectors)

    faiss.write_index(indices["questions"], paths.index_questions)
    faiss.write_index(indices["documents"], paths.index_documents)

    secure_pickle_dump(all_question_to_doc_mapping, paths.mapping_file)
    secure_pickle_dump(all_questions, paths.questions_file)
    secure_pickle_dump(all_documents, paths.documents_file)
    secure_pickle_dump(all_questions, paths.previous_questions_file)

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
        logger.info("Building BM25 model...")
        tokenized_corpus = [doc["text"].split() for doc in all_documents]
        bm25_model = BM25Okapi(tokenized_corpus)
        secure_pickle_dump(bm25_model, paths.bm25_model_file)
        logger.info("BM25 model built and saved.")
    elif os.path.exists(paths.bm25_model_file):
        os.remove(paths.bm25_model_file)
        logger.info("BM25 model file removed as per 'use_bm25=False'.")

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
        question_to_doc_mapping = secure_pickle_load(paths.mapping_file)
        questions = secure_pickle_load(paths.questions_file)
        documents = secure_pickle_load(paths.documents_file)

        bm25_model = None
        if use_bm25:
            bm25_model = secure_pickle_load(paths.bm25_model_file)
    except ValueError as e:
        return {"error": f"Data integrity check failed: {str(e)}"}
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
        try:
            return secure_pickle_load(paths.previous_questions_file)
        except ValueError as e:
            logger.warning(f"Previous questions file integrity check failed: {e}")
            return []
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
                data = secure_pickle_load(filepath)
                if not isinstance(data, expected_type):
                    issues.append(
                        f"Warning: {desc} type incorrect. Expected {expected_type}, got {type(data)}."
                    )
                issues.append(f"Info: {desc} size: {len(data)}")
            except ValueError as e:
                issues.append(f"Error: {desc} integrity check failed: {str(e)}")
            except Exception as e:  # noqa: BLE001
                issues.append(f"Error loading {desc} from {filepath}: {str(e)}")
        else:  # FAISS indexes
            issues.append(f"Info: {desc} file exists: {filepath}")
            if filepath == paths.index_questions and os.path.exists(paths.questions_file):
                try:
                    idx = faiss.read_index(filepath)
                    q_list = secure_pickle_load(paths.questions_file)
                    if idx.ntotal != len(q_list):
                        issues.append(
                            f"Warning: {desc} count ({idx.ntotal}) != questions list count ({len(q_list)})"
                        )
                except Exception as e:  # noqa: BLE001
                    issues.append(f"Error comparing {desc} and questions list: {str(e)}")

            if filepath == paths.index_documents and os.path.exists(paths.documents_file):
                try:
                    idx = faiss.read_index(filepath)
                    d_list = secure_pickle_load(paths.documents_file)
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
    logger.info(f"[tenant={tenant_id}] Process documents: {uploaded_file_paths_list}")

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
    logger.info(f"Processing result: {result}")
    return result


def handle_query_pipeline(tenant_id, user_query_text, vectorizer_config, use_bm25_flag, use_graph=False):
    """Orchestrates the query pipeline for a tenant.

    Args:
        tenant_id: Tenant identifier
        user_query_text: User's query
        vectorizer_config: Vectorizer configuration
        use_bm25_flag: Whether to use BM25
        use_graph: Whether to enhance with knowledge graph context
    """
    logger.info(f"[tenant={tenant_id}] Query: {user_query_text}")

    if vectorizer_config.get("model_type") == "azure_openai":
        vectorizer_config = dict(vectorizer_config)  # avoid mutating caller's dict
        vectorizer_config["api_key"] = vectorizer_config.get("api_key") or os.getenv("AZURE_OPENAI_API_KEY")
        vectorizer_config["api_base"] = vectorizer_config.get("api_base") or os.getenv("AZURE_OPENAI_ENDPOINT")
        if not all(vectorizer_config.get(k) for k in ["api_key", "api_base", "api_version", "embedding_model"]):
            return {"error": "Missing Azure OpenAI configuration details in vectorizer_params."}

    # Get vector/BM25 results
    result = query_documents(
        tenant_id=tenant_id,
        user_query=user_query_text,
        vectorizer_params=vectorizer_config,
        use_bm25=use_bm25_flag,
    )

    # Enhance with graph context if enabled
    if use_graph:
        graph_context = _get_graph_context(user_query_text)
        if graph_context:
            result["graph_context"] = graph_context
            # Prepend graph context to the answer generation
            if "final_answer" in result and graph_context.get("summary"):
                result["graph_enhanced"] = True
                logger.info(f"Graph context added: {len(graph_context.get('entities', []))} entities")

    logger.info(f"Query result keys: {list(result.keys())}")
    return result


def _get_graph_context(query: str) -> dict:
    """Extract relevant graph context for a query.

    Searches for entities mentioned in the query and retrieves their relations.
    """
    try:
        from graph_builder import GraphQuerier

        neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        neo4j_user = os.getenv("NEO4J_USER", "neo4j")
        neo4j_password = os.getenv("NEO4J_PASSWORD", "password")

        querier = GraphQuerier(
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
        )

        # Extract keywords from query (simple: split by common delimiters)
        keywords = _extract_keywords(query)

        all_entities = []
        all_relations = []

        for keyword in keywords[:5]:  # Limit to top 5 keywords
            # Search entities
            entities = querier.search_entities(keyword, limit=5)
            all_entities.extend(entities)

            # Get relations for found entities
            for entity in entities[:2]:  # Top 2 per keyword
                relations = querier.get_entity_relations(entity["name"])
                all_relations.extend(relations.relations[:10])

        querier.close()

        # Deduplicate
        seen_entities = set()
        unique_entities = []
        for e in all_entities:
            if e["name"] not in seen_entities:
                seen_entities.add(e["name"])
                unique_entities.append(e)

        seen_relations = set()
        unique_relations = []
        for r in all_relations:
            key = (r.get("source"), r.get("relation"), r.get("target"))
            if key not in seen_relations:
                seen_relations.add(key)
                unique_relations.append(r)

        # Build summary for LLM context
        summary = ""
        if unique_entities:
            summary += "相关实体：\n"
            for e in unique_entities[:10]:
                summary += f"- {e['name']} ({e.get('type', '未知')}): {e.get('description', '')}\n"

        if unique_relations:
            summary += "\n相关关系：\n"
            for r in unique_relations[:15]:
                summary += f"- {r.get('source')} --[{r.get('relation')}]--> {r.get('target')}\n"

        return {
            "entities": unique_entities[:10],
            "relations": unique_relations[:15],
            "summary": summary if summary else None,
        }

    except Exception as e:
        logger.warning(f"Graph context extraction failed: {e}")
        return {}


def _extract_keywords(text: str) -> list:
    """Extract potential entity keywords from text."""
    import re

    # Remove common question words
    stop_words = {"什么", "怎么", "如何", "为什么", "哪里", "谁", "是", "的", "了", "吗", "呢", "啊", "吧"}

    # Split by punctuation and whitespace (use raw string properly)
    words = re.split(r'[\s,，。！？、；：""\'\'（）\[\]【】]+', text)

    # Filter
    keywords = [w for w in words if len(w) >= 2 and w not in stop_words]

    return keywords
