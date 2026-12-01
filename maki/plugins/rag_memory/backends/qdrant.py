"""
Qdrant backend for rag_memory  (DSN: ``qdrant://host:port``).

Optional dependency: ``qdrant-client>=1.10`` (``pip install "maki-framework[qdrant]"``)
"""

from __future__ import annotations

import os
import uuid
from typing import Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from .base import VectorStore

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, PointStruct, VectorParams,
        Filter, FieldCondition, MatchValue,
    )
    _QDRANT_AVAILABLE = True
except ImportError:
    _QDRANT_AVAILABLE = False


def _parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for Qdrant DSN option 'https': {value!r}")


class QdrantStore(VectorStore):
    """Remote or local Qdrant vector store.

    DSN: ``qdrant://host:port`` with an optional ``?https=true``. The API key comes from
    *api_key* or the ``QDRANT_API_KEY`` environment variable, never from the DSN (DSNs end
    up in logs and process listings). *https* overrides the DSN's ``https`` option.
    """

    def __init__(self, dsn: str, api_key: Optional[str] = None, https: Optional[bool] = None) -> None:
        if not _QDRANT_AVAILABLE:
            raise ImportError(
                'qdrant-client is not installed. Run: pip install "maki-framework[qdrant]"'
            )
        parsed = urlparse(dsn)
        host = parsed.hostname or "localhost"
        port = parsed.port or 6333
        query = parse_qs(parsed.query)
        if "api_key" in query:
            raise ValueError("Do not put the Qdrant API key in the DSN; pass api_key= or set QDRANT_API_KEY")
        if https is None and "https" in query:
            https = _parse_bool(query["https"][-1])
        if api_key is None:
            api_key = os.environ.get("QDRANT_API_KEY") or None
        self._client = QdrantClient(host=host, port=port, api_key=api_key, https=https)
        self._dim: Dict[str, int] = {}

    def is_available(self) -> bool:
        return _QDRANT_AVAILABLE

    def _ensure_collection(self, collection: str, dim: int) -> None:
        existing = [c.name for c in self._client.get_collections().collections]
        if collection not in existing:
            self._client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        self._dim[collection] = dim

    def upsert(self, collection, id, text, embedding, metadata=None) -> str:
        if not id:
            id = str(uuid.uuid4())
        self._ensure_collection(collection, len(embedding))
        payload = {"text": text, **(metadata or {})}
        self._client.upsert(
            collection_name=collection,
            points=[PointStruct(id=id, vector=embedding, payload=payload)],
        )
        return id

    def query(self, collection, embedding, k=5, filter=None) -> List[Dict]:
        qdrant_filter = None
        if filter:
            conditions = [
                FieldCondition(key=field_name, match=MatchValue(value=value))
                for field_name, value in filter.items()
            ]
            qdrant_filter = Filter(must=conditions)
        # query_points (qdrant-client >= 1.10): the older search() is gone from current releases.
        hits = self._client.query_points(
            collection_name=collection,
            query=embedding,
            limit=k,
            query_filter=qdrant_filter,
            with_payload=True,
        ).points
        results = []
        for h in hits:
            payload = dict(h.payload or {})
            text = payload.pop("text", "")
            results.append({"id": str(h.id), "text": text, "metadata": payload, "score": h.score})
        return results

    def get(self, collection, id) -> Dict:
        res = self._client.retrieve(collection_name=collection, ids=[id], with_payload=True)
        if not res:
            return {}
        payload = dict(res[0].payload or {})
        text = payload.pop("text", "")
        return {"id": id, "text": text, "metadata": payload}

    def delete(self, collection, id) -> bool:
        try:
            from qdrant_client.models import PointIdsList
            self._client.delete(collection_name=collection, points_selector=PointIdsList(points=[id]))
            return True
        except Exception:
            return False

    def list_collections(self) -> List[str]:
        return [c.name for c in self._client.get_collections().collections]

    def reset(self, collection) -> None:
        try:
            self._client.delete_collection(collection)
        except Exception:
            pass
