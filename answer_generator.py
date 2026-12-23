"""Answer generation using Azure OpenAI.

Generates grounded answers to user questions based on retrieved document
context and optional knowledge graph context.
"""

import logging
import os
from typing import Optional

from azure_client import chat_completion, is_configured

logger = logging.getLogger(__name__)


def generate_final_answer(
    context: str,
    user_question: str,
    graph_context: Optional[str] = None,
) -> str:
    """Generate a grounded answer based on document and optional graph context.

    Args:
        context: Concatenated text from relevant documents.
        user_question: The user's question.
        graph_context: Optional formatted knowledge graph entities & relations.

    Returns:
        The generated answer.
    """
    if (not context and not graph_context) or not user_question:
        raise ValueError("Context and user question must be provided")

    if not is_configured():
        logger.warning("Azure OpenAI not configured, returning placeholder")
        return "Azure OpenAI is not configured. Please set the required environment variables."

    max_tokens = int(os.getenv("ANSWER_MAX_TOKENS", "1024"))

    sections = [f"用户问题：{user_question}"]
    if graph_context:
        sections.append(f"知识图谱上下文：\n{graph_context}")
    if context:
        sections.append(f"相关文档片段：\n{context}")

    user_prompt = "\n\n".join(sections) + "\n\n请基于以上资料给出准确、清晰、结构化的回答："

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个严谨的知识库问答助手。请严格基于提供的相关文档片段和知识图谱上下文回答用户问题：\n"
                "1. 优先整合多段证据给出完整、准确的回答；\n"
                "2. 不要编造资料中未提及的事实，如资料不足请明确说明；\n"
                "3. 使用与用户问题相同的语言回复，条理清晰、重点突出。"
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    try:
        answer = chat_completion(messages, max_tokens=max_tokens, temperature=0.3)
        logger.info("Generated answer for question: %s...", user_question[:50])
        return answer
    except Exception as e:
        logger.error("Failed to generate answer: %s", e)
        raise
