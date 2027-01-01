"""Question generation using the configured LLM provider.

This module generates questions from document chunks to enable
question-to-question (doc2q2q) retrieval in the RAG system.
"""

import logging
import os
import re
from typing import List

from azure_client import chat_completion, is_configured

logger = logging.getLogger(__name__)

_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+\s*[.、)）:：]|Q\d+\s*[:：.])\s*", re.IGNORECASE)
_META_LINE_RE = re.compile(r"^(?:以下是|下面|相关问题|问题如下|Here are|Questions)", re.IGNORECASE)


def _parse_questions(response_text: str, max_per_chunk: int = 3) -> List[str]:
    """Clean numbered/bulleted LLM output into standalone questions."""
    parsed: List[str] = []
    seen = set()
    for raw_line in response_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _META_LINE_RE.match(line) and (line.endswith(":") or line.endswith("：")):
            continue
        cleaned = _PREFIX_RE.sub("", line).strip()
        if len(cleaned) < 4 or cleaned in seen:
            continue
        seen.add(cleaned)
        parsed.append(cleaned)
        if len(parsed) >= max_per_chunk:
            break
    return parsed


def generate_questions(document_chunks: List[dict]) -> List[str]:
    """Generate up to 3 concise questions per document chunk."""
    if not document_chunks:
        logger.warning("No document chunks provided for question generation")
        return []

    if not is_configured():
        logger.warning("No LLM provider configured, returning empty questions")
        return []

    max_tokens = int(os.getenv("QUESTION_GEN_MAX_TOKENS", "300"))
    questions: List[str] = []

    for chunk in document_chunks:
        text = (chunk.get("text") or "").strip()
        if not text:
            continue

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个精准的问答数据生成助手。根据给定文本片段，生成3个用户可能会提出的高质量问题。"
                    "每行输出一个问题，不要输出序号、前缀或解释性文字。"
                ),
            },
            {
                "role": "user",
                "content": f"请根据以下内容生成3个最核心的问题：\n\n{text}",
            },
        ]

        try:
            response_text = chat_completion(messages, max_tokens=max_tokens, temperature=0.5)
            cleaned_questions = _parse_questions(response_text, max_per_chunk=3)
            questions.extend(cleaned_questions)
            logger.debug("Generated %d questions from chunk", len(cleaned_questions))
        except Exception as e:
            logger.error("Failed to generate questions for chunk: %s", e)
            raise

    logger.info("Generated total of %d questions from %d chunks", len(questions), len(document_chunks))
    return questions
