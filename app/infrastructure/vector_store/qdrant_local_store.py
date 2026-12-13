# app/infrastructure/vector_store/qdrant_local_store.py
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from types import TracebackType
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.domain.exceptions import IndexingError
from app.domain.repositories.vector_store import (
    SearchResult,
    VectorStorePort,
)

logger = logging.getLogger("paperlens.infrastructure.vector_store")

_COLLECTION = "paperlens_chunks"
_NAMESPACE = uuid.UUID("6f1c3a52-8e0b-4b7e-9d41-2a5c7e9b0f13")
_UPSERT_BATCH_SIZE = 128


class QdrantLocalStore(VectorStorePort):
    def __init__(self, path: Path, dimension: int) -> None:
        if dimension <= 0:
            raise IndexingError(f"Embedding dimension must be positive, got {dimension}")
        self.path = path
        self.dimension = dimension
        self._closed = False
        self.path.mkdir(parents=True, exist_ok=True)
        try:
            self._client = QdrantClient(path=str(self.path))
            self._ensure_collection()
        except IndexingError:
            self._safe_close_client()
            raise
        except Exception as exc:
            self._safe_close_client()
            raise IndexingError(f"Could not initialize Qdrant storage at '{self.path}': {exc}") from exc

    def __enter__(self) -> "QdrantLocalStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure_collection(self) -> None:
        try:
            if not self._client.collection_exists(_COLLECTION):
                self._client.create_collection(
                    collection_name=_COLLECTION,
                    vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
                )
                logger.info("Created Qdrant collection '%s' (dim=%d)", _COLLECTION, self.dimension)
                return
            existing_dimension = self._existing_dimension()
        except IndexingError:
            raise
        except Exception as exc:
            raise IndexingError(f"Could not initialize Qdrant collection: {exc}") from exc

        if existing_dimension != self.dimension:
            raise IndexingError(
                f"Collection '{_COLLECTION}' already exists with dimension {existing_dimension}, "
                f"but the embedder produces {self.dimension}. "
                f"Delete '{self.path}' and re-index."
            )

    def _existing_dimension(self) -> int:
        info = self._client.get_collection(_COLLECTION)
        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        if size is None:
            raise IndexingError(f"Collection '{_COLLECTION}' has an unexpected vector layout")
        return int(size)

    def upsert(self, ids: list[str], vectors: list[list[float]], payloads: list[dict[str, Any]]) -> None:
        if not ids:
            return
        if not (len(ids) == len(vectors) == len(payloads)):
            raise IndexingError(f"upsert length mismatch: {len(ids)} ids, {len(vectors)} vectors, {len(payloads)} payloads")
        self._ensure_open()
        try:
            points = [
                PointStruct(
                    id=_point_id(chunk_id),
                    vector=vector,
                    payload={**payload, "chunk_id": chunk_id},
                )
                for chunk_id, vector, payload in zip(ids, vectors, payloads)
            ]
            for start in range(0, len(points), _UPSERT_BATCH_SIZE):
                batch = points[start : start + _UPSERT_BATCH_SIZE]
                self._client.upsert(collection_name=_COLLECTION, points=batch)
            logger.info("Upserted %d vector(s) into Qdrant", len(points))
        except IndexingError:
            raise
        except Exception as exc:
            raise IndexingError(f"Qdrant upsert failed: {exc}") from exc

    def search(self, query_vector: list[float], top_k: int) -> list[SearchResult]:
        if top_k <= 0:
            return []
        self._ensure_open()
        try:
            response = self._client.query_points(
                collection_name=_COLLECTION,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            logger.exception("Qdrant search failed")
            raise IndexingError(f"Qdrant search failed: {exc}") from exc

        results: list[SearchResult] = []
        for hit in response.points:
            payload = dict(hit.payload or {})
            chunk_id = payload.get("chunk_id", str(hit.id))
            results.append((str(chunk_id), float(hit.score), payload))
        return results

    def exists(self, chunk_id: str) -> bool:
        self._ensure_open()
        try:
            records = self._client.retrieve(
                collection_name=_COLLECTION,
                ids=[_point_id(chunk_id)],
                with_payload=False,
                with_vectors=False,
            )
            return bool(records)
        except Exception as exc:
            raise IndexingError(f"Qdrant exists() failed for '{chunk_id}': {exc}") from exc

    def count(self) -> int:
        self._ensure_open()
        try:
            return int(self._client.count(collection_name=_COLLECTION).count)
        except Exception as exc:
            raise IndexingError(f"Qdrant count() failed: {exc}") from exc

    def close(self) -> None:
        if self._closed:
            return
        try:
            self._client.close()
        except Exception as exc:
            raise IndexingError(f"Could not close Qdrant storage at '{self.path}': {exc}") from exc
        finally:
            self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise IndexingError("Qdrant store is closed")

    def _safe_close_client(self) -> None:
        client = getattr(self, "_client", None)
        if client is None:
            return
        try:
            client.close()
        except Exception:
            logger.warning("Could not close Qdrant client after initialization failure", exc_info=True)


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))