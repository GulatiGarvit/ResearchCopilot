import os
import json
from typing import List
from chromadb import PersistentClient
from fastembed import TextEmbedding
import numpy as np

from logger import log  

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-large-en-v1.5")
PERSIST_DIR = "vectorstore"

log(f"Loading embedding model: {EMBED_MODEL}")
embedder = TextEmbedding(model_name=EMBED_MODEL)
log("Embedding model ready")

# Persistent ChromaDB
log(f"Connecting to ChromaDB at '{PERSIST_DIR}'")
chroma = PersistentClient(path=PERSIST_DIR)
collection = chroma.get_or_create_collection("papers")
log("ChromaDB collection loaded")


# ------------ Metadata flattening to make Chroma-safe -------------
def _flatten_metadata(meta: dict) -> dict:
    flat = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            flat[k] = v
        elif isinstance(v, list):
            flat[k] = "; ".join(map(str, v))
        elif isinstance(v, dict):
            flat[k] = json.dumps(v)
        else:
            flat[k] = str(v)
    return flat


# --------------- Check if a document was already indexed --------------------------
def is_doc_indexed(doc_id: str) -> bool:
    try:
        res = collection.get(ids=[f"{doc_id}__0"])
        exists = len(res.get("ids", [])) > 0
        if exists:
            log(f"[DEDUPE] Document already indexed: {doc_id}")
        return exists
    except Exception as e:
        log(f"Error checking index state for {doc_id}: {e}")
        return False


# ------------------- Insert new chunks into Chroma (batched) ------------------------------
def embed_chunks(chunks: List[dict], batch_size: int = 32):
    """
    Embed chunks using FastEmbed + insert into Chroma.
    Duplicate IDs are skipped automatically.
    """

    if not chunks:
        log("embed_chunks() called with 0 chunks - nothing to do.")
        return

    log(f"Preparing to embed {len(chunks)} chunks")

    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]

    # flatten metadata
    metas = []
    for c in chunks:
        meta = _flatten_metadata({
            "doc_name": c["doc_name"],
            "chunk_index": c["chunk_index"],
            "arxiv_id": c.get("arxiv_id"),
            "title": c.get("title"),
            "authors": c.get("authors"),
            "year": c.get("year"),
        })
        metas.append(meta)

    log(f"Generating embeddings (batch={batch_size})...")

    embeddings = []
    batch_index = 0

    for emb in embedder.embed(texts, batch_size=batch_size):
        embeddings.append(np.array(emb).tolist())
        batch_index += 1

    log(f"Generated {len(embeddings)} embeddings")

    if len(embeddings) != len(texts):
        log("MISMATCH: embedding count != text count")
        raise RuntimeError("Embedding count mismatch")

    # -------------------- Avoid duplicate IDs, only insert new ones -------------------------
    existing_ids = set(collection.get(ids=ids).get("ids", []))
    if existing_ids:
        log(f"Skipping {len(existing_ids)} already-indexed chunks")

    new_ids, new_texts, new_metas, new_embs = [], [], [], []

    for i, cid in enumerate(ids):
        if cid not in existing_ids:
            new_ids.append(cid)
            new_texts.append(texts[i])
            new_metas.append(metas[i])
            new_embs.append(embeddings[i])

    if not new_ids:
        log("No new chunks to add (all duplicates)")
        return

    # Insert
    log(f"Adding {len(new_ids)} new chunks to vectorstore...")
    collection.add(
        ids=new_ids,
        documents=new_texts,
        metadatas=new_metas,
        embeddings=new_embs,
    )

    log(f"FINISHED embedding stage - added {len(new_ids)} chunks.")
