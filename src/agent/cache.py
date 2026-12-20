"""Semantic cache for search results using ChromaDB embeddings.

Avoids duplicate API calls for semantically similar queries.
Falls back gracefully if chromadb is not installed.
"""

import hashlib
import json
import time
from typing import Any

try:
    import chromadb
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


class SemanticCache:
    """In-process semantic cache backed by ChromaDB."""

    def __init__(self, collection_name: str = "search_cache", ttl_seconds: int = 3600):
        self.ttl = ttl_seconds
        # ChromaDB objects are dynamically typed; keep the optional dependency untyped.
        self._client: Any = None
        self._collection: Any = None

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

            # Guard Chroma result fields mypy sees with stubs.
            documents = results.get("documents")
            if not isinstance(documents, list) or not documents or not documents[0]:
                return None

            distances = results.get("distances")
            if not isinstance(distances, list) or not distances or not distances[0]:
                return None

            metadatas = results.get("metadatas")
            if not isinstance(metadatas, list) or not metadatas or not metadatas[0]:
                return None

            distance = distances[0][0]  # cosine distance
            similarity = 1 - distance

            if similarity < threshold:
                return None

            meta = metadatas[0][0]

            # Check TTL
            cached_at_value = meta.get("cached_at", 0)
            if isinstance(cached_at_value, str):
                try:
                    cached_at = float(cached_at_value)
                except ValueError:
                    cached_at = 0.0
            elif isinstance(cached_at_value, (int, float)):
                cached_at = float(cached_at_value)
            else:
                cached_at = 0.0
            if time.time() - cached_at > self.ttl:
                return None

            sources_json = meta.get("sources_json", "[]")
            if not isinstance(sources_json, str):
                return None
            return json.loads(sources_json)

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

