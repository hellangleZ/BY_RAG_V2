"""Answer generation using Azure OpenAI.

This module generates final answers to user questions based on
retrieved document context.
"""

import logging

from azure_client import chat_completion, is_configured

# Configure logging
logger = logging.getLogger(__name__)


def generate_final_answer(context: str, user_question: str) -> str:
    """Generate an answer to the user's question based on document context.

    Args:
        context: Concatenated text from relevant documents.
        user_question: The user's question.

    Returns:
        The generated answer.

    Raises:
        ValueError: If context or user_question is empty.
        Exception: If the LLM call fails.
    """
    if not context or not user_question:
        raise ValueError("Context and user question must be provided")

    if not is_configured():
        logger.warning("Azure OpenAI not configured, returning placeholder")
        return "Azure OpenAI is not configured. Please set the required environment variables."

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": (
                f"根据以下内容回答用户的问题。\n\n"
                f"用户问题：{user_question}\n\n"
                f"相关文档：\n{context}\n\n"
                f"答案："
            ),
        },
    ]

    try:
        answer = chat_completion(messages, max_tokens=300, temperature=0.7)
        logger.info(f"Generated answer for question: {user_question[:50]}...")
        return answer
    except Exception as e:
        logger.error(f"Failed to generate answer: {e}")
        raise
