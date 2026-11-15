"""PDF extraction tool — download a PDF and extract its text for research."""

import os
import tempfile
import requests
from typing import Optional

from .state import Source


def fetch_pdf_text(url: str, max_chars: int = 5000) -> Optional[str]:
    """Download a PDF from *url* and return its extracted text.

    Returns None on any failure (network, parsing, etc.) so the
    calling code can gracefully skip.
    """
    try:
        from pdfminer.high_level import extract_text as _extract
    except ImportError:
        print("[pdf_tool] pdfminer.six not installed — skipping PDF extraction")
        return None

    try:
        resp = requests.get(url, timeout=15, stream=True)
        resp.raise_for_status()

        # Safety: don't download files bigger than 10 MB
        content_length = int(resp.headers.get("content-length", 0))
        if content_length > 10 * 1024 * 1024:
            return None

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            for chunk in resp.iter_content(chunk_size=8192):
                tmp.write(chunk)
            tmp_path = tmp.name

        text = _extract(tmp_path)
        os.remove(tmp_path)

        # Truncate to avoid blowing up context window
        return text[:max_chars] if text else None

    except Exception as e:
        print(f"[pdf_tool] Error extracting PDF from {url}: {e}")
        return None


def pdf_source(url: str) -> Optional[Source]:
    """Extract a PDF and wrap its content as a Source dict."""
    text = fetch_pdf_text(url)
    if not text:
        return None
    return Source(
        url=url,
        title=f"PDF: {url.split('/')[-1]}",
        snippet=text[:500],
    )

