import os
import csv
import logging
import pypdf

logger = logging.getLogger(__name__)

_ENCODINGS_TO_TRY = ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1")
_SENTENCE_SEPARATORS = ("\n\n", "。", "！", "？", "\n", ". ", "! ", "? ")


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

    # Normalize header keys once (strip whitespace) while preserving access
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


def load_documents_from_txt(file_path):
    """Load documents from a plain text or Markdown file."""
    documents = []
    basename = os.path.basename(file_path)
    text = _read_text_with_fallback(file_path)
    if text.strip():
        documents.append({"id": basename, "text": text, "source": basename})
    return documents


def chunk_text(text, chunk_size=2000, overlap=None):
    """Split text into sentence-boundary-aware chunks with optional overlap.

    Args:
        text (str): Text to split.
        chunk_size (int): Maximum characters per chunk (must be > 0).
        overlap (int, optional): Characters of overlap between adjacent chunks.
            Defaults to ~10% of chunk_size (capped at 200) when chunk_size >= 100.

    Returns:
        list of str: Non-empty text chunks.
    """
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

        # Snap to a natural boundary in the second half of the chunk to avoid
        # cutting sentences mid-thought.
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


def load_documents(directory, chunk_sizes=None, specific_files=None):
    """Load documents from ``directory`` and chunk them across ``chunk_sizes``.

    Supports ``.csv``, ``.pdf``, ``.txt``, and ``.md`` (case-insensitive).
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
