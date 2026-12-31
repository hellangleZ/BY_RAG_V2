import os
import re
import csv
import socket
import ipaddress
import logging
from typing import Optional, Tuple
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_ENCODINGS_TO_TRY = ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1")
_SENTENCE_SEPARATORS = ("\n\n", "。", "！", "？", "\n", ". ", "! ", "? ")
_SECTION_BOUNDARY_RE = re.compile(
    r"\n(?=\s*(?:#{1,6}\s+|第[一二三四五六七八九十百千0-9]+[章节条款回]|Chapter\s+\d+|Section\s+\d+))",
    re.IGNORECASE,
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
    reader = csv.DictReader(content.splitlines())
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

        doc_id = row.get("id") or f"{basename}_row_{row_idx}"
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
    try:
        import pypdf  # optional: imported lazily so text/CSV ingestion works without it
    except ImportError as e:
        raise ValueError("PDF support requires pypdf (`pip install pypdf`).") from e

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


# Upper bound on chunks per knowledge-graph extraction request (one LLM call per chunk).
MAX_GRAPH_CHUNKS = int(os.getenv("MAX_GRAPH_CHUNKS", "500"))


def enforce_graph_chunk_limit(text: str, chunk_size: int, limit: Optional[int] = None) -> int:
    """Return the number of chunks ``text`` yields; raise ``ValueError`` above ``limit``.

    Graph extraction issues one LLM call (up to 4000 output tokens) per chunk, so
    tiny ``chunk_size`` values on large texts must be rejected before any call is made.
    The count mirrors ``GraphBuilder``'s default overlap (200).
    """
    effective_limit = MAX_GRAPH_CHUNKS if limit is None else int(limit)
    # Text is bounded to 200000 characters and chunk_size >= 100, so this is at most
    # a few thousand chunks: cheap enough to count exactly (never estimate).
    count = len(chunk_text(text, chunk_size, overlap=200))
    if count > effective_limit:
        raise ValueError(
            f"Graph build would create {count} chunks, exceeding the limit of {effective_limit}. "
            "Use a larger chunk_size or shorter text."
        )
    return count


def chunk_text(text, chunk_size=2000, overlap=None):
    """Split text into section- and sentence-boundary-aware chunks with overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if not text or not text.strip():
        return []

    if len(text) <= chunk_size:
        stripped = text.strip()
        return [stripped] if stripped else []

    if overlap is None:
        overlap = min(chunk_size // 10, 200) if chunk_size >= 100 else 0
    overlap = max(0, min(int(overlap), chunk_size // 2))

    chunks = []
    text_len = len(text)
    start = 0

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            window = text[start:end]
            half = chunk_size // 2
            snapped = False

            # First prefer major section headings (# Heading, 第X章, Chapter N)
            sec_matches = list(_SECTION_BOUNDARY_RE.finditer(window))
            for m in reversed(sec_matches):
                if m.start() > half:
                    end = start + m.start()
                    snapped = True
                    break

            # Otherwise fall back to paragraph / sentence boundaries
            if not snapped:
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
            for chunk_size in chunk_sizes:
                chunks = chunk_text(doc["text"], chunk_size)
                for idx, chunk in enumerate(chunks):
                    documents.append({
                        "id": f"{doc['id']}_size_{chunk_size}_chunk_{idx}",
                        "chunk_size": chunk_size,
                        "text": chunk,
                        "source": source,
                    })
    return documents
