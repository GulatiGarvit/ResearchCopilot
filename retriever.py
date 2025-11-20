import os
from typing import List, Dict
from chromadb import PersistentClient
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from collections import defaultdict
import numpy as np

from logger import log

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-large-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
PERSIST_DIR = "vectorstore"

log(f"Initializing embedder: {EMBED_MODEL}")
embedder = TextEmbedding(model_name=EMBED_MODEL)

log(f"Initializing reranker: {RERANK_MODEL}")
reranker = TextCrossEncoder(model_name=RERANK_MODEL)

log(f"Loading ChromaDB at '{PERSIST_DIR}'")
chroma = PersistentClient(path=PERSIST_DIR)
collection = chroma.get_or_create_collection("papers")


def _unflatten_metadata(m):
    def split_or_none(x):
        return [s.strip() for s in x.split(";")] if isinstance(x, str) and ";" in x else x

    return {
        "doc_name": m.get("doc_name"),
        "chunk_index": m.get("chunk_index"),
        "title": m.get("title"),
        "year": m.get("year"),
        "arxiv_id": m.get("arxiv_id"),
        "authors": split_or_none(m.get("authors")),
    }


# ------------- STEP 1 - Dense retrieval -------------------
def retrieve_raw(query: str, k=80) -> List[Dict]:
    log(f"Dense retrieval for query: '{query}' (top {k})")

    # Embed query
    qemb = np.array(next(embedder.embed([query]))).tolist()

    # Query vectorstore
    res = collection.query(
        query_embeddings=[qemb],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    out = []
    for text, m, dist in zip(docs, metas, dists):
        out.append({
            "text": text,
            **_unflatten_metadata(m),
            "distance": dist,
            "score": 1 / (1 + dist),
        })

    log(f"→ Dense retrieval returned {len(out)} chunks")
    return out


# ------------------ STEP 2 - Cross-Encoder Reranking ---------------------------
def rerank(query: str, chunks: List[Dict], top_k=40):
    if not chunks:
        log("No chunks to rerank")
        return chunks

    log(f"Reranking {len(chunks)} chunks -> selecting top {top_k}")

    texts = [c["text"] for c in chunks]
    scores = list(reranker.rerank(query, texts))

    for c, s in zip(chunks, scores):
        c["rerank_score"] = float(s)

    # Sort in descending order
    chunks.sort(key=lambda x: -x["rerank_score"])

    log("Reranking complete")
    return chunks[:top_k]


# -------------------- STEP 3 - Group reranked chunks by document -------------------------------
def retrieve_grouped(query: str, k=80, rerank_top_k=40) -> List[Dict]:
    log(f"Starting full retrieval pipeline for: '{query}'")

    # Step 1: Dense retrieval
    raw = retrieve_raw(query, k=k)

    # Step 2: Reranking
    ranked = rerank(query, raw, top_k=rerank_top_k)
    log(f"After reranking, keeping {len(ranked)} chunks")

    # Step 3: Grouping
    grouped = defaultdict(list)
    docmeta = {}

    for ch in ranked:
        doc_name = ch["doc_name"]
        grouped[doc_name].append(ch)
        docmeta[doc_name] = {
            "title": ch.get("title"),
            "authors": ch.get("authors"),
            "year": ch.get("year"),
            "arxiv_id": ch.get("arxiv_id"),
        }

    log(f"Grouped into {len(grouped)} documents")

    docs = []
    for doc_name, chunks in grouped.items():
        scores = [c["rerank_score"] for c in chunks]
        doc_score = (
            max(scores)
            + 0.4 * (sum(scores) / len(scores))
            + 0.1 * len(chunks)
        )

        docs.append({
            "doc_name": doc_name,
            **docmeta[doc_name],
            "doc_score": float(doc_score),
            "chunks": chunks
        })

    # Final ranking
    docs.sort(key=lambda x: -x["doc_score"])

    log(f"Retrieval complete -> {len(docs)} docs")
    return docs

def retrieve_similar_chunks(text: str, k=20):
    """
    Retrieve top-k chunks most semantically similar to the given text.
    Used for contradiction checking.
    """
    qemb = np.array(next(embedder.embed([text]))).tolist()

    res = collection.query(
        query_embeddings=[qemb],
        n_results=k,
        include=["documents", "metadatas", "distances"]
    )

    docs = res["documents"][0]
    metas = res["metadatas"][0]
    dists = res["distances"][0]

    out = []
    for t, m, d in zip(docs, metas, dists):
        out.append({
            "text": t,
            **_unflatten_metadata(m),
            "distance": float(d)
        })
    return out
