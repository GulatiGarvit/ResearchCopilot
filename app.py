import dotenv
dotenv.load_dotenv()

import os
import shutil
import json
import tempfile
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi import UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from pydantic import BaseModel

# local modules
from logger import log
from arxiv_client import search_arxiv, download_pdf
from ingest import ingest_document
from embeddings import embed_chunks
from agent import extract_atomic_claims
from agent import answer_query_with_context

from fastapi.responses import StreamingResponse
from logger import log_stream

from contradiction_detector import detect_contradictions_from_paper


app = FastAPI(title="Research Copilot (arXiv flow)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    query: str
    top_k: int = 5


@app.get("/logs")
async def logs_endpoint():
    return StreamingResponse(
        log_stream.stream(),
        media_type="text/event-stream"
    )


@app.post("/research")
def research_endpoint(payload: dict):

    query = payload.get("query")
    max_claims_per_chunk = int(payload.get("max_claims_per_chunk", 2))
    if not query:
        raise HTTPException(status_code=400, detail="Missing 'query' in payload")

    max_results = int(payload.get("max_results", 100))
    top_k = int(payload.get("top_k", 150))
    download_dir = payload.get("download_dir")

    log(f"Starting research pipeline for query: '{query}'")
    log(f"Searching arXiv (max_results={max_results})...")

    # Step 1: search
    hits = search_arxiv(query, max_results=max_results)
    log(f"Found {len(hits)} matching papers from arXiv")

    if not hits:
        return {"query": query, "num_hits": 0, "claims": [], "documents": []}

    # Step 2: create download directory
    temp_dir = None
    if download_dir:
        dest_dir = Path(download_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        keep_files = True
    else:
        temp_dir = tempfile.TemporaryDirectory(prefix="arxiv_dl_")
        dest_dir = Path(temp_dir.name)
        keep_files = False

    log("Downloading PDFs...")

    downloaded = []
    for h in hits:
        aid = h["id"]
        try:
            # PASS METADATA HERE ↓↓↓↓↓
            path = download_pdf(aid, str(dest_dir), meta=h)
            if path:
                downloaded.append({
                    "arxiv_id": aid,
                    "path": path,
                    "title": h.get("title"),
                    "authors": h.get("authors"),
                    "published": h.get("published")
                })
        except Exception:
            continue

    log(f"Successfully downloaded {len(downloaded)} PDFs")

    if not downloaded:
        if temp_dir:
            temp_dir.cleanup()
        return {"query": query, "num_hits": 0, "claims": [], "documents": []}

    # Step 3: ingest + chunk
    log("Ingesting + chunking documents...")
    all_chunks = []
    already_ingested_count = 0

    for doc in downloaded:
        log(f"Ingesting {doc['arxiv_id']}...")
        r = ingest_document(doc["path"])

        if r.get("already_ingested"):
            already_ingested_count += 1
            log(f"Already ingested. Skipping.")
            continue

        chunks = r["chunks"]
        log(f"Created {len(chunks)} chunks")
        # add metadata
        for c in chunks:
            c.setdefault("arxiv_id", doc["arxiv_id"])
            c.setdefault("title", doc.get("title"))
            c.setdefault("authors", doc.get("authors"))
            c.setdefault("year", doc.get("published"))

        all_chunks.extend(chunks)

    # Step 4: embed
    if all_chunks:
        log(f"Embedding {len(all_chunks)} new chunks...")
        embed_chunks(all_chunks)
        log("Embedding complete")
    else:
        log("No new documents to embed; using existing vectorstore only")

    # Step 5: claim extraction
    log("Extracting atomic claims across retrieved documents...")
    result = extract_atomic_claims(query, top_k=top_k, max_claims_per_chunk=max_claims_per_chunk)
    log(f"Extracted {len(result['claims'])} claims")

    # Cleanup
    if temp_dir and not keep_files:
        temp_dir.cleanup()

    log("Research pipeline complete")

    # Pack response
    result["downloaded_documents"] = downloaded
    result["num_hits"] = len(hits)
    result["num_downloaded"] = len(downloaded)
    result["num_chunks_indexed"] = len(all_chunks)

    return result


@app.post("/chat")
def chat_endpoint(body: ChatRequest):
    log(f"Chat request: '{body.query}' (top_k={body.top_k})")
    return answer_query_with_context(body.query, top_k=body.top_k)


@app.post("/contradictions")
async def contradictions_endpoint(
    file: UploadFile = File(...),
    similarity_k: int = Form(15)
):
    """
    User uploads a research paper (PDF or TXT).
    We extract claims from their text and compare with similar claims
    from indexed papers using top-K semantic similarity.
    """

    contents = await file.read()

    # Save temp
    import tempfile, os
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=file.filename)
    tmp.write(contents)
    tmp.close()

    result = detect_contradictions_from_paper(
        tmp.name,
        similarity_k=similarity_k
    )

    os.unlink(tmp.name)
    return result


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
