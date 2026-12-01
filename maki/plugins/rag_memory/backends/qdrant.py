"""
Qdrant backend for rag_memory  (DSN: ``qdrant://host:port``).

Optional dependency: ``qdrant-client>=1.10`` (``pip install "maki-framework[qdrant]"``)
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional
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


# Qdrant point ids must be UUIDs or unsigned integers. Any other id ("doc-1", "notes/a.md#3") is stored under
# a UUID derived from it (uuid5 in this namespace, so the same id always lands on the same point) and kept in the
# payload as _rag_id, which is what this store hands back. UUID ids are used as they are, so points written
# before this mapping existed keep their ids.
_ID_NAMESPACE = uuid.UUID("6f1c3a52-6b5e-4a0f-9d3c-6d61b1f0a7e2")
_ID_KEY = "_rag_id"


def _point_id(id: str) -> str:
    try:
        return str(uuid.UUID(str(id)))
    except ValueError:
        return str(uuid.uuid5(_ID_NAMESPACE, str(id)))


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

    def _exists(self, collection: str) -> bool:
        return bool(self._client.collection_exists(collection_name=collection))

    def upsert(self, collection, id, text, embedding, metadata=None) -> str:
        if not id:
            id = str(uuid.uuid4())
        self._ensure_collection(collection, len(embedding))
        payload = {"text": text, **(metadata or {}), _ID_KEY: id}
        self._client.upsert(
            collection_name=collection,
            points=[PointStruct(id=_point_id(id), vector=embedding, payload=payload)],
        )
        return id

    def query(self, collection, embedding, k=5, filter=None) -> List[Dict]:
        if not self._exists(collection):
            return []  # like the other stores: nothing stored there yet
        qdrant_filter = None
        if filter:
            # Typed as List[Any]: Filter.must takes a list of a wider condition union, and lists are invariant.
            conditions: List[Any] = [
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
            results.append({"id": str(payload.get(_ID_KEY, h.id)), "text": text, "metadata": payload,
                            "score": h.score})
        return results

    def get(self, collection, id) -> Dict:
        if not self._exists(collection):
            return {}
        res = self._client.retrieve(collection_name=collection, ids=[_point_id(id)], with_payload=True)
        if not res:
            return {}
        payload = dict(res[0].payload or {})
        text = payload.pop("text", "")
        return {"id": id, "text": text, "metadata": payload}

    def delete(self, collection, id) -> bool:
        """True when the record existed and was deleted (as the other stores report it)."""
        try:
            from qdrant_client.models import PointIdsList
            if not self.get(collection, id):
                return False
            self._client.delete(collection_name=collection, points_selector=PointIdsList(points=[_point_id(id)]))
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
