from logger import log
from agent import extract_claims_from_full_text, llm_json
from retriever import retrieve_similar_chunks

CONTRADICTION_PROMPT = """
Determine whether the following two claims contradict each other.

Return STRICT JSON:
{{
  "is_contradiction": true/false,
  "explanation": "..."
}}

CLAIM A (user paper):
"{claim_a}"

CLAIM B (prior research):
"{claim_b}"
"""

def check_pair_contradiction(ca, cb):
    prompt = CONTRADICTION_PROMPT.format(claim_a=ca, claim_b=cb)
    try:
        result = llm_json(prompt)
        return result.get("is_contradiction"), result.get("explanation")
    except:
        return False, "LLM failed to evaluate"

def detect_contradictions_from_paper(path: str, similarity_k: int = 15):
    log("Starting contradiction detection workflow")

    # --- Step 1: read file ---
    if path.endswith(".pdf"):
        from ingest import read_pdf
        text = read_pdf(path)
    else:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

    # --- Step 2: extract claims ---
    user_claims = extract_claims_from_full_text(text)

    contradictions = []

    # --- Step 3: for each user claim, retrieve top matching chunks ---
    for c in user_claims:
        claim_text = c["claim"]
        log(f"Searching similar context for user claim: {claim_text[:60]}...")

        similar_chunks = retrieve_similar_chunks(claim_text, k=similarity_k)

        # Compare user claim to each retrieved chunk
        for ch in similar_chunks:
            other_claim = ch["text"][:500]  # limit size
            is_contra, explanation = check_pair_contradiction(claim_text, other_claim)

            if is_contra:
                contradictions.append({
                    "user_claim": claim_text,
                    "contradicting_text": ch["text"],
                    "source": {
                        "doc_name": ch.get("doc_name"),
                        "arxiv_id": ch.get("arxiv_id"),
                        "title": ch.get("title"),
                        "year": ch.get("year"),
                    },
                    "explanation": explanation
                })

    log(f"Contradiction detection complete - {len(contradictions)} contradictions found")
    return {
        "num_user_claims": len(user_claims),
        "contradictions_found": len(contradictions),
        "contradictions": contradictions
    }
