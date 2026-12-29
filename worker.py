"""Standalone distributed ingestion & graph extraction worker node.

Run one or more copies of this script on dedicated CPU/GPU machines in a
multi-node cluster to horizontally scale document chunking, Q2Q LLM generation,
batch embeddings, and Neo4j ontology-guided knowledge graph extraction.

Example:
    JOB_BACKEND=redis REDIS_URL=redis://redis-host:6379/0 \
    TENANT_DATA_ROOT=/mnt/shared/tenant_data \
    NEO4J_URI=bolt://neo4j-host:7687 \
    python worker.py
"""

import logging
import os
import signal
import threading

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("byrag.worker")


def main() -> None:
    os.environ.setdefault("JOB_BACKEND", "redis")
    from model_config import embedding_params, llm_config
    llm_config()
    embedding_params()
    from job_queue import job_queue, NODE_ID
    from graph_builder import close_all_neo4j_drivers

    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        logger.info("Worker %s received signal %s; shutting down gracefully...", NODE_ID, signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        job_queue.run_redis_worker_loop(stop_event=stop_event)
    finally:
        close_all_neo4j_drivers()
        from service_http import close_service_pool
        close_service_pool()
        logger.info("Worker %s exited cleanly.", NODE_ID)


if __name__ == "__main__":
    main()
