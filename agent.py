import os
import re
import json
import numpy as np
from typing import List, Dict
from openai import OpenAI
from fastembed import TextEmbedding
from logger import log
from retriever import retrieve_grouped

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

LLM_MODEL = "openai/gpt-4o-mini"
MAX_CLAIMS_PER_CHUNK = 2

embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")


# ----------------- LLM Wrappers --------------------
def llm(prompt: str, max_tokens=2048):
    """Low-level LLM call"""
    log("Calling LLM…")
    r = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        stream=False
    )
    text = r.choices[0].message.content
    log("LLM response received")
    return text


def llm_json(prompt: str):
    """Parse JSON from LLM robustly."""
    raw = llm(prompt)
    try:
        return json.loads(raw)
    except:
        m = re.search(r'(\[[\s\S]*\]|\{[\s\S]*\})', raw)
        if m:
            return json.loads(m.group(0))
    log("LLM JSON parsing failed")
    raise ValueError("Invalid JSON from LLM:\n" + raw)


# ------------- Chat RAG ------------------
# TODO: Integrate later

CHAT_PROMPT = """
You are a research assistant.

Answer the user's question strictly based on the factual content in the retrieved papers.

If the answer cannot be found, say:
"I cannot find this information in the available research papers."

Cite sources using (arXiv:ID).

User question:
"{query}"

Relevant research text:
\"\"\"{context}\"\"\"

Answer:
"""


def answer_query_with_context(query: str, top_k=5):
    log(f"Starting RAG chat for: {query}")

    docs = retrieve_grouped(query, k=top_k*2, rerank_top_k=top_k)
    log(f"Retrieved {len(docs)} docs")

    chunk_texts = []
    for d in docs:
        for ch in d["chunks"]:
            chunk_texts.append({
                "text": ch["text"],
                "arxiv_id": d["arxiv_id"]
            })

    chunk_texts = chunk_texts[:15]
    log(f"Using {len(chunk_texts)} chunks as context")

    context = ""
    for c in chunk_texts:
        context += f"(arXiv:{c['arxiv_id']}) {c['text']}\n\n"

    answer = llm(CHAT_PROMPT.format(query=query, context=context), max_tokens=1024)

    return {
        "query": query,
        "answer": answer,
        "sources": list({c["arxiv_id"] for c in chunk_texts}),
        "num_docs": len(docs),
        "num_chunks_used": len(chunk_texts)
    }


# ------------- Chunk-Level Claim Extraction ------------------

CLAIM_PROMPT = """
Extract ONLY atomic scientific claims from the text below.
Atomic claims MUST be:
- verifiable / falsifiable
- express a relation (A improves B, X outperforms Y)
- specific and meaningful
- NOT citations, references, definitions, or survey boilerplate

Return STRICT JSON array of at most {max_claims} items:
[
  {{ "claim": "...", "confidence": "low|medium|high" }}
]

TEXT:
\"\"\"{text}\"\"\"
"""


def extract_claims(text: str):
    log("Extracting chunk-level claims...")
    prompt = CLAIM_PROMPT.format(text=text, max_claims=MAX_CLAIMS_PER_CHUNK)

    out = llm_json(prompt)

    cleaned = []
    for o in out:
        if isinstance(o, dict):
            cleaned.append({
                "claim": o.get("claim", "").strip(),
                "confidence": o.get("confidence", "medium")
            })
        elif isinstance(o, str):
            cleaned.append({"claim": o.strip(), "confidence": "medium"})

    log(f"Extracted {len(cleaned)} claims")
    return cleaned


# ------------ Document-level consolidation (Multi-pass step) -----------------

DOC_CLEAN_PROMPT = """
You are merging and cleaning scientific claims extracted from one research paper.

Remove:
- duplicates
- vague statements
- generic observations
- paraphrases expressing the same idea

Keep only atomic, precise, verifiable claims.

Return STRICT JSON list:
[
  {{ "claim": "...", "confidence": "low|medium|high" }}
]

Claims:
{claims_json}
"""


def consolidate_document_claims(claims: List[dict]):
    """Consolidate repeated/paraphrased claims inside one doc."""
    if not claims:
        return []

    log("Running document-level claim consolidation (multi-pass)…")

    prompt = DOC_CLEAN_PROMPT.format(
        claims_json=json.dumps(claims, indent=2)
    )

    try:
        merged = llm_json(prompt)
        log(f"Consolidated to {len(merged)} unique doc-level claims")
        return merged
    except Exception:
        log("Consolidation failed; using raw claims")
        return claims


# --------------- Cross-document semantic dedupe (Multi-pass step) ---------------
def semantic_dedupe(claims: List[dict], threshold=0.85):
    """Uses FastEmbed to merge paraphrased claims."""
    log("Running semantic de-duplication across all documents...")

    if len(claims) <= 1:
        return claims

    texts = [c["claim"] for c in claims]
    embeddings = np.array(list(embedder.embed(texts)))
    used = set()
    final = []

    for i in range(len(claims)):
        if i in used:
            continue

        group = [i]
        for j in range(i + 1, len(claims)):
            if j in used:
                continue

            sim = np.dot(embeddings[i], embeddings[j]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j])
            )

            if sim >= threshold:
                group.append(j)
                used.add(j)

        # pick representative claim
        base = claims[i]
        final.append(base)
        used.add(i)

    log(f"Deduped (Cross Document) {len(claims)} → {len(final)} claims")
    return final


# ---------------- Full Pipeline -----------------

def extract_atomic_claims(
    query: str,
    top_k: int = 20,
    max_claims_per_chunk: int = 2   # <-- NEW USER PARAM
):
    log(f"Starting atomic claim extraction for: '{query}'  "
        f"(max {max_claims_per_chunk} claims per chunk)")

    # Dynamically override global extraction limit
    global MAX_CLAIMS_PER_CHUNK
    MAX_CLAIMS_PER_CHUNK = max_claims_per_chunk

    # Step 1: retrieve docs
    docs = retrieve_grouped(query, k=top_k)
    log(f"Retrieved {len(docs)} docs")

    # Step 2: per-document extraction + chunk-level LLM
    all_doc_claims = []

    for doc in docs:
        per_doc_claims = []

        log(f"Processing document: {doc['doc_name']} "
            f"({len(doc['chunks'])} chunks)")

        for ch in doc["chunks"]:
            log(f"Extracting from chunk #{ch['chunk_index']}…")
            per_doc_claims.extend(extract_claims(ch["text"]))

        # Step 3: consolidate inside this doc
        log(f"Consolidating {len(per_doc_claims)} raw chunk-level claims")
        per_doc_claims = consolidate_document_claims(per_doc_claims)

        # Attach doc metadata
        for c in per_doc_claims:
            c["source"] = {
                "doc_name": doc["doc_name"],
                "title": doc["title"],
                "authors": doc["authors"],
                "year": doc["year"],
                "arxiv_id": doc["arxiv_id"],
                "doc_score": doc["doc_score"],
            }

        all_doc_claims.extend(per_doc_claims)

    log(f"Total raw claims (before global dedupe): {len(all_doc_claims)}")

    # Step 4: global semantic dedupe
    final_claims = semantic_dedupe(all_doc_claims)

    log(f"Final claim count (after dedupe): {len(final_claims)}")

    # Finally, return structured response
    return {
        "query": query,
        "num_documents_considered": len(docs),
        "claims": final_claims,
        "documents": [
            {
                "doc_name": d["doc_name"],
                "title": d["title"],
                "year": d["year"],
                "arxiv_id": d["arxiv_id"],
                "doc_score": d["doc_score"],
            }
            for d in docs
        ],
    }


def extract_claims_from_full_text(text: str):
    log("Extracting claims from full user-uploaded paper")

    from chunkers.simple_chunker import SimpleChunker
    chunker = SimpleChunker(chunk_size=350, overlap=50)

    chunks = chunker.chunk(text)
    log(f"Paper split into {len(chunks)} chunks")

    all_claims = []
    for ch in chunks:
        claims = extract_claims(ch)
        all_claims.extend(claims)

    log(f"Extracted {len(all_claims)} claims from user paper")
    return all_claims