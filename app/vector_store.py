"""Face vectors and the nearest-neighbour search over them, kept in Firestore.

Every Cloud Run instance queries the same documents. A face enrolled by one
instance is matchable by all of them at once, and a new instance has nothing to
load before it can serve.

One document per face in ``sj_test_vision_vectors``:

    collection  ``hostai_{venue}_face``; the per-venue gallery the search filters on
    vector      the embedding as plain floats, read back by gallery tools
    embedding   the same numbers as a Firestore vector; this is the indexed field
    payload     user id, pose, quality and capture details

A document without ``embedding`` is invisible to search, so every writer builds
its document with ``vector_document``. The search needs the composite index
(collection ascending, embedding 512-d flat) on this collection group.
"""

from __future__ import annotations

import logging
import os
import threading
import uuid
from typing import Any

from .face_thumb import sort_gallery_points

LOG = logging.getLogger("sj-test-vision.vectors")

VECTOR_COLLECTION = "sj_test_vision_vectors"
SEARCH_TIMEOUT_SEC = float(os.getenv("VECTOR_SEARCH_TIMEOUT_SEC", "8"))
_DISTANCE_FIELD = "cosine_distance"
# Firestore allows at most 30 values in an ``in`` filter.
_MAX_IN_VALUES = 30


class VectorSearchError(RuntimeError):
    """The face index could not be queried.

    Callers must not treat this as "no match": enrolling the face as a new guest
    would give a known person a second profile.
    """


def vector_document(collection: str, vector: list[float], payload: dict[str, Any]) -> dict[str, Any]:
    """Fields of one searchable face document."""
    from google.cloud.firestore_v1.vector import Vector

    plain = [float(v) for v in vector]
    return {
        "collection": collection,
        "vector": plain,
        "embedding": Vector(plain),
        "payload": _json_ready(payload),
    }


class VectorStore:
    """Firestore-backed face index. Without Firestore (local runs, tests) it keeps
    vectors in process memory and searches them exactly."""

    def __init__(self) -> None:
        self._fs: Any = None
        self._memory: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._known_collections: set[str] = set()

    def bind_firestore(self, client: Any) -> None:
        self._fs = client

    @property
    def backend(self) -> str:
        return "firestore" if self._fs is not None else "memory"

    def _docs(self) -> Any:
        return self._fs.collection(VECTOR_COLLECTION)

    def _in_collection(self, collection: str) -> Any:
        from google.cloud.firestore_v1.base_query import FieldFilter

        return self._docs().where(filter=FieldFilter("collection", "==", collection))

    def ping(self) -> dict[str, Any]:
        if self._fs is None:
            return {"ok": True, "backend": "memory", "points": len(self._memory)}
        try:
            self._docs().limit(1).get(timeout=SEARCH_TIMEOUT_SEC)
        except Exception as exc:
            return {"ok": False, "backend": "firestore", "error": str(exc)}
        return {"ok": True, "backend": "firestore"}

    def collection_exists(self, name: str) -> bool:
        """True once the gallery has a face in it or was declared with ``ensure_collection``."""
        if name in self._known_collections:
            return True
        if self._fs is None:
            with self._lock:
                found = any(row["collection"] == name for row in self._memory.values())
        else:
            found = bool(self._in_collection(name).limit(1).get(timeout=SEARCH_TIMEOUT_SEC))
        if found:
            self._known_collections.add(name)
        return found

    def ensure_collection(self, name: str, dim: int) -> None:
        """A gallery is only a value of the ``collection`` field, so there is nothing to create."""
        self._known_collections.add(name)

    def search(self, collection: str, vector: list[float], limit: int = 5) -> list[dict[str, Any]]:
        return self.search_across([collection], vector, limit=limit)

    def search_across(
        self,
        collections: list[str],
        vector: list[float],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Closest active faces across the venue's gallery names, best first.

        Scores are cosine similarity. Raises ``VectorSearchError`` when the index
        cannot be queried.
        """
        names = list(dict.fromkeys(name for name in collections if name))
        if not names:
            return []
        query = [float(v) for v in vector]
        if self._fs is None:
            found = self._search_memory(names, query, limit)
        else:
            found = []
            for start in range(0, len(names), _MAX_IN_VALUES):
                found.extend(
                    self._search_firestore(names[start : start + _MAX_IN_VALUES], query, limit)
                )
        active = [hit for hit in found if hit["payload"].get("active") is not False]
        active.sort(key=lambda hit: hit["score"], reverse=True)
        return active[:limit]

    def _search_firestore(self, names: list[str], query: list[float], limit: int) -> list[dict[str, Any]]:
        """One round trip for all of a venue's gallery names."""
        from google.cloud.firestore_v1.base_query import FieldFilter
        from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
        from google.cloud.firestore_v1.vector import Vector

        if len(names) == 1:
            galleries = self._in_collection(names[0])
        else:
            galleries = self._docs().where(filter=FieldFilter("collection", "in", names))
        try:
            docs = (
                galleries.find_nearest(
                    vector_field="embedding",
                    query_vector=Vector(query),
                    distance_measure=DistanceMeasure.COSINE,
                    limit=limit,
                    distance_result_field=_DISTANCE_FIELD,
                )
                .get(timeout=SEARCH_TIMEOUT_SEC)
            )
        except Exception as exc:
            raise VectorSearchError(f"face search failed collections={names}: {exc}") from exc
        hits = []
        for doc in docs:
            data = doc.to_dict() or {}
            hits.append(
                {
                    "id": str(doc.id),
                    "score": 1.0 - float(data[_DISTANCE_FIELD]),
                    "payload": dict(data.get("payload") or {}),
                }
            )
        return hits

    def _search_memory(self, names: list[str], query: list[float], limit: int) -> list[dict[str, Any]]:
        import numpy as np

        with self._lock:
            rows = [(pid, row) for pid, row in self._memory.items() if row["collection"] in names]
        if not rows:
            return []
        matrix = np.asarray([row["vector"] for _, row in rows], dtype=np.float64)
        q = np.asarray(query, dtype=np.float64)
        norms = np.linalg.norm(matrix, axis=1) * max(float(np.linalg.norm(q)), 1e-12)
        scores = (matrix @ q) / np.maximum(norms, 1e-12)
        return [
            {"id": pid, "score": float(score), "payload": dict(row["payload"])}
            for (pid, row), score in zip(rows, scores)
        ]

    def upsert(self, collection: str, vector: list[float], payload: dict[str, Any]) -> str:
        point_id = str(uuid.uuid4())
        document = vector_document(collection, vector, payload)
        if self._fs is None:
            document.pop("embedding")
            with self._lock:
                self._memory[point_id] = document
        else:
            self._docs().document(point_id).set(document)
        self._known_collections.add(collection)
        return point_id

    def list_user_points(
        self,
        collection: str,
        user_id: str,
        limit: int = 50,
        *,
        with_vectors: bool = False,
    ) -> list[dict[str, Any]]:
        """One person's gallery, best quality first."""
        rows = self._user_rows(collection, user_id, limit, with_vectors=with_vectors)
        out = []
        for point_id, data in rows:
            payload = dict(data.get("payload") or {})
            item: dict[str, Any] = {
                "id": point_id,
                "pose": payload.get("pose"),
                "payload": payload,
                "face_quality": _as_float(payload.get("face_quality")),
                "associated_at": _as_float(payload.get("associated_at")),
            }
            if with_vectors:
                item["vector"] = [float(v) for v in (data.get("vector") or [])]
            out.append(item)
        return sort_gallery_points(out)

    def _user_rows(
        self, collection: str, user_id: str, limit: int, *, with_vectors: bool
    ) -> list[tuple[str, dict[str, Any]]]:
        if self._fs is None:
            with self._lock:
                rows = [
                    (pid, row)
                    for pid, row in self._memory.items()
                    if row["collection"] == collection and row["payload"].get("user_id") == user_id
                ]
            return rows[:limit]
        from google.cloud.firestore_v1.base_query import FieldFilter

        fields = ["payload", "vector"] if with_vectors else ["payload"]
        try:
            docs = (
                self._in_collection(collection)
                .where(filter=FieldFilter("payload.user_id", "==", user_id))
                .select(fields)
                .limit(limit)
                .get(timeout=SEARCH_TIMEOUT_SEC)
            )
        except Exception as exc:
            LOG.warning("gallery read failed collection=%s user=%s: %s", collection, user_id, exc)
            return []
        return [(str(doc.id), doc.to_dict() or {}) for doc in docs]

    def set_point_user_id(self, collection: str, point_id: str, user_id: str) -> bool:
        if self._fs is None:
            with self._lock:
                row = self._memory.get(str(point_id))
                if row is None:
                    return False
                row["payload"]["user_id"] = user_id
            return True
        try:
            self._docs().document(str(point_id)).update({"payload.user_id": user_id})
        except Exception as exc:
            LOG.warning("set user on point failed id=%s: %s", point_id, exc)
            return False
        return True

    def delete_point(self, collection: str, point_id: str) -> bool:
        if self._fs is None:
            with self._lock:
                self._memory.pop(str(point_id), None)
            return True
        try:
            self._docs().document(str(point_id)).delete()
        except Exception as exc:
            LOG.warning("delete point failed id=%s: %s", point_id, exc)
            return False
        return True


def _as_float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float):
        return float(value)
    try:
        import numpy as np

        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.integer):
            return int(value)
    except Exception:
        pass
    return str(value)
