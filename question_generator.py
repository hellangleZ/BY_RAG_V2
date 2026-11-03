"""Question generation using Azure OpenAI.

This module generates questions from document chunks to enable
question-to-question retrieval in the RAG system.
"""

import logging
from typing import List

from azure_client import chat_completion, is_configured

# Configure logging
logger = logging.getLogger(__name__)


def generate_questions(document_chunks: List[dict]) -> List[str]:
    """Generate questions from document chunks.

    For each document chunk, generates 3 related questions that could
    be answered by the content in that chunk.

    Args:
        document_chunks: List of dicts with 'text' field containing document content.

    Returns:
        List of generated questions.

    Raises:
        Exception: If the LLM call fails.
    """
    if not document_chunks:
        logger.warning("No document chunks provided for question generation")
        return []

    if not is_configured():
        logger.warning("Azure OpenAI not configured, returning empty questions")
        return []

    questions = []

    for chunk in document_chunks:
        text = chunk.get("text", "")
        if not text:
            continue

        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": f"根据以下内容生成3个相关问题：\n{text}",
            },
        ]

        try:
            response_text = chat_completion(messages, max_tokens=100, temperature=0.7)

            # Parse questions (assumes newline-separated)
            chunk_questions = response_text.strip().split("\n")
            cleaned_questions = [q.strip() for q in chunk_questions if q.strip()]

            questions.extend(cleaned_questions)
            logger.debug(f"Generated {len(cleaned_questions)} questions from chunk")

        except Exception as e:
            logger.error(f"Failed to generate questions for chunk: {e}")
            raise

    logger.info(f"Generated total of {len(questions)} questions from {len(document_chunks)} chunks")
    return questions
