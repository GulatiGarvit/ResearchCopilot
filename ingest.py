import os
import re
import json
from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader

from chunkers.simple_chunker import SimpleChunker
from embeddings import is_doc_indexed
from logger import log    # <-- NEW

# Default chunker
DEFAULT_CHUNKER = SimpleChunker(chunk_size=200, overlap=40)


# ---------- Detect arXiv ID -------------
ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE)

def extract_arxiv_id(filename: str) -> str:
    m = ARXIV_RE.search(filename)
    return m.group(1) if m else None


# ----------- Load optional arXiv metadata sidecar JSON ------------
def load_arxiv_json(path: str):
    p = Path(path)
    json_path = p.with_suffix(".json")
    if json_path.exists():
        log(f"Found sidecar metadata: {json_path.name}")
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            log(f"Failed to parse metadata {json_path.name}: {e}")
            return None
    return None


# -------------- Extract fallback metadata from PDF text -------------------
def pdf_metadata_from_text(text: str):
    log("Extracting fallback metadata from PDF text...")

    lines = text.split("\n")
    lines = [l.strip() for l in lines if l.strip()]

    title = lines[0] if lines else ""
    authors = []
    year = None

    # try detecting year
    m = re.search(r"(19|20)\d{2}", text)
    if m:
        year = m.group(0)

    # author
    if len(lines) > 1 and len(lines[1].split()) <= 10:
        authors = [lines[1]]

    return title, authors, year


# ------------------- PDF reader ---------------------
def read_pdf(path: str) -> str:
    log(f"Reading PDF: {os.path.basename(path)}")
    reader = PdfReader(path)
    text = []
    for i, p in enumerate(reader.pages):
        page_text = p.extract_text() or ""
        text.append(page_text)
    log(f"Extracted text from {len(reader.pages)} pages")
    return "\n".join(text)


def read_text(path: str) -> str:
    log(f"Reading text file: {os.path.basename(path)}")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# --------------------- Ingestion + 
def ingest_document(path: str, chunker=DEFAULT_CHUNKER):
    file_name = os.path.basename(path)
    ext = Path(path).suffix.lower()

    log(f"Starting ingestion of '{file_name}'")

    # Read raw content
    if ext == ".pdf":
        raw = read_pdf(path)
    else:
        raw = read_text(path)

    # Normalize whitespace
    clean = re.sub(r"\s+", " ", raw).strip()

    # Extract metadata
    arxiv_id = extract_arxiv_id(file_name)
    if arxiv_id:
        log(f"Extracted arXiv ID: {arxiv_id}")

    meta_json = load_arxiv_json(path)

    if meta_json:
        log("Using metadata from sidecar JSON")
        paper_title = meta_json.get("title")
        authors = meta_json.get("authors", [])
        year = meta_json.get("year")
    else:
        log("No sidecar JSON → extracting metadata from PDF text")
        paper_title, authors, year = pdf_metadata_from_text(raw)

    if not paper_title:
        paper_title = file_name
    if not authors:
        authors = ["Unknown"]
    if not year:
        year = None

    # unique stable ID for dedupe
    doc_id = arxiv_id or file_name
    log(f"Document ID resolved as: {doc_id}")

    # --------------------DEDUPE CHECK --------------------
    if is_doc_indexed(doc_id):
        log(f"[DEDUPE] Document '{doc_id}' already indexed - skipping ingestion")
        return {"already_ingested": True, "doc_id": doc_id}

    # -------------------- CHUNKING --------------------
    log("Splitting into chunks...")
    chunks = chunker.chunk(clean)
    log(f"Created {len(chunks)} chunks")

    # Build structured chunk objects
    result_chunks = []
    for i, c in enumerate(chunks):
        result_chunks.append({
            "id": f"{doc_id}__{i}",
            "doc_id": doc_id,
            "text": c,
            "doc_name": file_name,
            "chunk_index": i,
            "arxiv_id": arxiv_id,
            "title": paper_title,
            "authors": authors,
            "year": year,
        })

    log(f"Ingestion complete → {len(result_chunks)} chunks prepared")

    return {
        "already_ingested": False,
        "chunks": result_chunks,
        "doc_id": doc_id
    }
