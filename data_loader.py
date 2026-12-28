import os
import re
import csv
import io
import socket
import ipaddress
import logging
from typing import Tuple
from urllib.parse import urlparse

import pypdf

logger = logging.getLogger(__name__)

_ENCODINGS_TO_TRY = ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1")
_SENTENCE_SEPARATORS = ("\n\n", "。", "！", "？", "\n", ". ", "! ", "? ")
_SECTION_BOUNDARY_RE = re.compile(
    r"\n(?=\s*(?:#{1,6}\s+|第[一二三四五六七八九十百千0-9]+[章节条款回]|Chapter\s+\d+|Section\s+\d+))",
    re.IGNORECASE,
)
_SECTION_HEADING_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s+.+|第[一二三四五六七八九十百千0-9]+[章节条款回][^\n]{0,40}|Chapter\s+\d+[^\n]{0,60}|Section\s+\d+[^\n]{0,60})\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def _read_text_with_fallback(file_path: str) -> str:
    """Read a text file trying common UTF-8 / Chinese encodings."""
    last_err = None
    for encoding in _ENCODINGS_TO_TRY:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError as e:
            last_err = e
            continue
    raise ValueError(f"Unable to decode text file {os.path.basename(file_path)}: {last_err}")


def load_documents_from_csv(file_path):
    """Load documents from a CSV file.

    Supports both standard ``id,text`` schemas and arbitrary CSV tables
    (falling back to auto-generated row IDs and formatted column values).
    """
    documents = []
    basename = os.path.basename(file_path)

    content = _read_text_with_fallback(file_path)
    reader = csv.DictReader(io.StringIO(content, newline=""))
    if not reader.fieldnames:
        return documents

    for row_idx, raw_row in enumerate(reader):
        row = {
            (k.strip() if isinstance(k, str) else str(k)): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
            if k is not None
        }
        if not any(row.values()):
            continue

        doc_id = f"{basename}_row_{row_idx}"  # external CSV ids are not globally unique
        if "text" in row and row["text"]:
            text = row["text"]
        else:
            parts = [f"{k}: {v}" for k, v in row.items() if k != "id" and v]
            text = " | ".join(parts)

        if text.strip():
            documents.append({"id": str(doc_id), "text": text, "source": basename})
    return documents


def load_documents_from_pdf(file_path):
    """Load documents from a PDF file, joining pages with paragraph breaks."""
    documents = []
    basename = os.path.basename(file_path)
    with open(file_path, "rb") as pdf_file:
        reader = pypdf.PdfReader(pdf_file)
        pages = []
        for page in reader.pages:
            extracted_text = page.extract_text()
            if extracted_text and extracted_text.strip():
                pages.append(extracted_text.strip())
        text = "\n\n".join(pages)
        if text.strip():
            documents.append({"id": basename, "text": text, "source": basename})
    return documents


def load_documents_from_docx(file_path):
    """Load documents from a DOCX file, extracting both paragraphs and tables."""
    try:
        from docx import Document as DocxDocument
    except ImportError as e:
        raise ValueError("DOCX support requires python-docx (`pip install python-docx`).") from e

    documents = []
    basename = os.path.basename(file_path)
    doc = DocxDocument(file_path)

    blocks = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            blocks.append(para.text.strip())

    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))

    text = "\n\n".join(blocks)
    if text.strip():
        documents.append({"id": basename, "text": text, "source": basename})
    return documents


def load_documents_from_txt(file_path):
    """Load documents from a plain text or Markdown file."""
    documents = []
    basename = os.path.basename(file_path)
    text = _read_text_with_fallback(file_path)
    if text.strip():
        documents.append({"id": basename, "text": text, "source": basename})
    return documents


def _validate_public_url(url: str) -> str:
    """Validate URL scheme and block private/loopback/link-local SSRF targets."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("URL must start with http:// or https:// and include a valid hostname.")

    host = parsed.hostname.lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ValueError("Localhost / private network URLs are not allowed.")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as e:
        raise ValueError(f"Unable to resolve host '{host}': {e}") from e

    for _, _, _, _, sockaddr in infos:
        ip_str = sockaddr[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"Refusing to fetch non-public IP address ({ip_str}).")

    return cleaned


def fetch_url_content(url: str, timeout: float = 15.0, max_bytes: int = 5 * 1024 * 1024) -> Tuple[str, str]:
    """Fetch a public web page and extract clean article text.

    Returns ``(title, extracted_text)``. Uses ``trafilatura`` when available,
    falling back to ``BeautifulSoup`` or plain-text response decoding.
    """
    import httpx

    safe_url = _validate_public_url(url)
    headers = {"User-Agent": "BY_RAG_V2/2.2 (+KnowledgeBaseFetcher)"}

    with httpx.Client(timeout=timeout, follow_redirects=True, max_redirects=5) as client:
        resp = client.get(safe_url, headers=headers)
        resp.raise_for_status()
        # Re-validate final redirected host against SSRF
        _validate_public_url(str(resp.url))
        raw_bytes = resp.content[:max_bytes]
        content_type = (resp.headers.get("content-type") or "").lower()
        html = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")

    title = urlparse(safe_url).hostname or "web_page"

    if "text/plain" in content_type or "text/markdown" in content_type:
        text = html.strip()
        if not text:
            raise ValueError("Fetched page contained no readable text.")
        return title, text

    # Prefer trafilatura for main-content extraction (strips nav/ads)
    extracted = None
    try:
        import trafilatura
        extracted = trafilatura.extract(html, include_comments=False, include_tables=True)
        meta = trafilatura.extract_metadata(html)
        if meta and getattr(meta, "title", None):
            title = meta.title.strip()
    except Exception:
        extracted = None

    if not extracted:
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            if soup.title and soup.title.string:
                title = soup.title.string.strip()
            for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
                tag.decompose()
            extracted = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
        except Exception:
            extracted = re.sub(r"<[^>]+>", " ", html).strip()

    if not extracted or not extracted.strip():
        raise ValueError("Unable to extract readable text from the provided URL.")

    return title, extracted.strip()


def split_into_sections(text: str):
    """Split a long document into ``(section_title, section_body)`` pairs.

    Detects Chinese chapters (``第X章/回/节``), Markdown headings (``# ...``),
    and English ``Chapter N / Section N`` headings so chunks never bleed across
    chapter boundaries.
    """
    if not text or not text.strip():
        return []

    matches = list(_SECTION_HEADING_LINE_RE.finditer(text))
    if not matches:
        return [("", text.strip())]

    sections = []
    # Keep any meaningful preface before the first heading
    preface = text[:matches[0].start()].strip()
    if preface:
        sections.append(("序言/前言", preface))

    for i, m in enumerate(matches):
        title = m.group(0).strip().lstrip("#").strip()
        body_start = m.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        if body:
            sections.append((title, body))
    return sections or [("", text.strip())]


def _chunk_plain_block(text: str, chunk_size: int, overlap: int):
    if not text or not text.strip():
        return []
    if len(text) <= chunk_size:
        stripped = text.strip()
        return [stripped] if stripped else []

    chunks = []
    text_len = len(text)
    start = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            window = text[start:end]
            half = chunk_size // 2
            for sep in _SENTENCE_SEPARATORS:
                pos = window.rfind(sep)
                if pos > half:
                    end = start + pos + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = end - overlap
        start = next_start if next_start > start else end

    return chunks


def chunk_text(text, chunk_size=2000, overlap=None, source_name=None):
    """Split text into section-aware contextual chunks with overlap.

    When chapter/section headings are detected, splits cleanly within each
    section and prepends a concise contextual header ``[source | section]`` so
    every chunk retains structural provenance for vector, BM25, and KG extraction.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not text or not text.strip():
        return []

    if overlap is None:
        overlap = min(chunk_size // 10, 200) if chunk_size >= 100 else 0
    overlap = max(0, min(int(overlap), chunk_size // 2))

    sections = split_into_sections(text)
    has_sections = len(sections) > 1 or (len(sections) == 1 and bool(sections[0][0]))

    if not has_sections:
        return _chunk_plain_block(text, chunk_size, overlap)

    chunks = []
    for sec_title, sec_body in sections:
        header = ""
        if sec_title:
            header = f"[{source_name} | {sec_title}]\n" if source_name else f"[{sec_title}]\n"
        effective_size = max(80, chunk_size - len(header))
        effective_overlap = min(overlap, effective_size // 2)
        for piece in _chunk_plain_block(sec_body, effective_size, effective_overlap):
            chunks.append(f"{header}{piece}" if header else piece)
    return chunks


def load_documents(directory, chunk_sizes=None, specific_files=None):
    """Load documents from ``directory`` and chunk them across ``chunk_sizes``.

    Supports ``.csv``, ``.pdf``, ``.docx``, ``.txt``, and ``.md`` (case-insensitive).
    """
    if chunk_sizes is None:
        chunk_sizes = [500]

    documents = []
    meta_files = {"processed_files.txt", "processed_hashes.txt"}

    if specific_files is not None:
        filenames = [os.path.basename(fp) for fp in specific_files]
    else:
        filenames = sorted(os.listdir(directory))

    for filename in filenames:
        if filename in meta_files:
            continue

        file_path = os.path.join(directory, filename)
        if not os.path.isfile(file_path):
            continue

        ext = os.path.splitext(filename)[1].lower()
        if ext == ".csv":
            docs = load_documents_from_csv(file_path)
        elif ext == ".pdf":
            docs = load_documents_from_pdf(file_path)
        elif ext == ".docx":
            docs = load_documents_from_docx(file_path)
        elif ext in (".txt", ".md"):
            docs = load_documents_from_txt(file_path)
        else:
            continue

        for doc in docs:
            source = doc.get("source") or filename
            for chunk_size in dict.fromkeys(chunk_sizes):
                chunks = chunk_text(doc["text"], chunk_size, source_name=source)
                for idx, chunk in enumerate(chunks):
                    documents.append({
                        "id": f"{doc['id']}_size_{chunk_size}_chunk_{idx}",
                        "chunk_size": chunk_size,
                        "text": chunk,
                        "source": source,
                    })
    return documents
