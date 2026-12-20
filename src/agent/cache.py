"""Semantic cache for search results using ChromaDB embeddings.

Avoids duplicate API calls for semantically similar queries.
Falls back gracefully if chromadb is not installed.
"""

import hashlib
import json
import time

try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


class SemanticCache:
    """In-process semantic cache backed by ChromaDB."""

    def __init__(self, collection_name: str = "search_cache", ttl_seconds: int = 3600):
        self.ttl = ttl_seconds
        self._client = None
        self._collection = None

        if CHROMA_AVAILABLE:
            self._client = chromadb.Client()
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    @property
    def enabled(self) -> bool:
        return self._collection is not None

    def lookup(self, query: str, threshold: float = 0.85) -> list[dict] | None:
        """Return cached results if a semantically similar query exists.

        Parameters
        ----------
        query : str
            The search query text.
        threshold : float
            Minimum cosine similarity to consider a cache hit (0-1).

        Returns
        -------
        list[dict] | None
            Cached source dicts, or None on miss.
        """
        if not self.enabled:
            return None

        collection = self._collection
        if collection is None:
            return None

        try:
            results = collection.query(
                query_texts=[query],
                n_results=1,
                include=["documents", "metadatas", "distances"],
            )

            if not results["documents"] or not results["documents"][0]:
                return None

            distance = results["distances"][0][0]  # cosine distance
            similarity = 1 - distance

            if similarity < threshold:
                return None

            meta = results["metadatas"][0][0]

            # Check TTL
            cached_at = float(meta.get("cached_at", 0))
            if time.time() - cached_at > self.ttl:
                return None

            return json.loads(meta.get("sources_json", "[]"))

        except Exception:
            return None

    def store(self, query: str, sources: list[dict]) -> None:
        """Cache search results for a query."""
        if not self.enabled:
            return

        collection = self._collection
        if collection is None:
            return

        doc_id = hashlib.sha256(query.encode()).hexdigest()[:16]

        try:
            collection.upsert(
                ids=[doc_id],
                documents=[query],
                metadatas=[{
                    "sources_json": json.dumps(sources),
                    "cached_at": str(time.time()),
                }],
            )
        except Exception:
            pass  # Cache is best-effort

    def clear(self) -> None:
        """Delete all cached entries."""
        if self.enabled and self._client:
            self._client.delete_collection("search_cache")
            self._collection = self._client.get_or_create_collection("search_cache")


# Module-level singleton
_cache = SemanticCache()


def get_cache() -> SemanticCache:
    return _cache

