import hashlib
from functools import lru_cache
from typing import Any


class QueryCache:
    def __init__(self, max_size: int = 128):
        self._cache: dict[str, Any] = {}
        self._max_size = max_size

    def _hash_key(self, query: str, context: str) -> str:
        combined = f"{query}::{context}"
        return hashlib.sha256(combined.encode()).hexdigest()

    def get(self, query: str, context: str) -> Any | None:
        key = self._hash_key(query, context)
        return self._cache.get(key)

    def set(self, query: str, context: str, value: Any) -> None:
        if len(self._cache) >= self._max_size:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        key = self._hash_key(query, context)
        self._cache[key] = value

    def clear(self) -> None:
        self._cache.clear()


query_cache = QueryCache()
