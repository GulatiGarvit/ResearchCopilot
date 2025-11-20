# Helpers to search arXiv and download PDFs.
# Uses the `arxiv` package for search and `requests` for PDF download.
# Writes a sidecar JSON next to each downloaded PDF so ingest.py has reliable metadata.

import time
import requests
import arxiv
import json
from pathlib import Path
from typing import List, Dict, Optional

# Simple user-agent for downloads
HEADERS = {"User-Agent": "ResearchCopilot/1.0 (+https://example.com)"}

from logger import log


def search_arxiv(query: str, max_results: int = 100, sort_by: str = "relevance") -> List[Dict]:
    """
    Search arXiv and return a list of metadata dicts:
    { "id": "2301.01234", "title": ..., "authors":[...], "pdf_url": ..., "summary": ..., "published": "YYYY-MM-DD" }
    """
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance if sort_by == "relevance" else arxiv.SortCriterion.SubmittedDate
    )

    results = []
    for r in search.results():
        # r.entry_id is an url like 'http://arxiv.org/abs/2301.01234v1'
        # try to get canonical short id (may be available)
        arxiv_id = None
        if hasattr(r, "get_short_id"):
            try:
                arxiv_id = r.get_short_id()
            except Exception:
                arxiv_id = None

        if not arxiv_id:
            # fallback parse
            eid = getattr(r, "entry_id", "")
            arxiv_id = eid.rsplit("/", 1)[-1] if eid else None

        pdf_url = getattr(r, "pdf_url", None) or (f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None)
        authors = [a.name for a in getattr(r, "authors", [])] if getattr(r, "authors", None) else []
        results.append({
            "id": arxiv_id,
            "title": getattr(r, "title", None),
            "authors": authors,
            "pdf_url": pdf_url,
            "summary": getattr(r, "summary", None),
            "published": getattr(r, "published", None).strftime("%Y-%m-%d") if getattr(r, "published", None) else None,
        })
    return results


def _write_sidecar_json(dest_path: Path, meta: Dict):
    """Write metadata sidecar next to PDF if it doesn't already exist (or optionally overwrite)."""
    json_path = dest_path.with_suffix(".json")
    if json_path.exists():
        # don't overwrite existing sidecar (preserve manual edits); but update if missing keys
        try:
            existing = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
        # merge but favor existing values
        merged = {**meta, **existing}
        try:
            json_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
            log(f"Sidecar updated: {json_path.name}")
        except Exception as e:
            log(f"Failed to update sidecar {json_path}: {e}")
        return

    try:
        json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Wrote sidecar metadata: {json_path.name}")
    except Exception as e:
        log(f"Failed to write sidecar {json_path}: {e}")


def download_pdf(arxiv_id: str, dest_dir: str, timeout: int = 60, max_retries: int = 3, meta: Optional[Dict] = None) -> Optional[str]:
    """
    Download PDF for a given arXiv id into dest_dir.
    If `meta` is provided, write it as a sidecar JSON next to the PDF (or merge with existing).
    Returns the file path on success, or None on failure.
    """
    if not arxiv_id:
        return None

    Path(dest_dir).mkdir(parents=True, exist_ok=True)
    dest_path = Path(dest_dir) / f"{arxiv_id}.pdf"
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

    # If already present and reasonably sized, ensure sidecar exists and return immediately
    if dest_path.exists() and dest_path.stat().st_size > 1000:
        log(f"PDF already exists: {dest_path.name} (size={dest_path.stat().st_size})")
        # ensure sidecar exists (if we have metadata)
        if meta:
            _write_sidecar_json(dest_path, meta)
        return str(dest_path)

    tries = 0
    while tries < max_retries:
        try:
            log(f"Downloading {arxiv_id} (attempt {tries+1}) from {pdf_url}")
            # allow redirects by default; stream to disk
            with requests.get(pdf_url, stream=True, timeout=timeout, headers=HEADERS, allow_redirects=True) as r:
                status = r.status_code
                if status != 200:
                    log(f"Received status {status} for {pdf_url}")
                    tries += 1
                    time.sleep(1 + tries)
                    continue
                with open(dest_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
            # sanity check
            if dest_path.exists() and dest_path.stat().st_size > 1000:
                # Prepare default meta if none provided
                if meta is None:
                    meta = {
                        "id": arxiv_id,
                        "title": None,
                        "authors": None,
                        "pdf_url": pdf_url,
                        "summary": None,
                        "published": None
                    }
                else:
                    # ensure core fields exist
                    meta.setdefault("id", arxiv_id)
                    meta.setdefault("pdf_url", pdf_url)

                _write_sidecar_json(dest_path, meta)
                log(f"Download succeeded: {dest_path.name}")
                return str(dest_path)
            else:
                # corrupted or empty; remove and retry
                try:
                    dest_path.unlink(missing_ok=True)
                except Exception:
                    pass
                log(f"Download failed (empty file) for {arxiv_id}")
                tries += 1
                time.sleep(1 + tries)
        except Exception as e:
            log(f"Exception while downloading {arxiv_id}: {e}")
            tries += 1
            time.sleep(1 + tries)
    log(f"Failed to download {arxiv_id} after {max_retries} attempts")
    return None
