"""Promote legacy sjtv_* galleries + normalize HostAI import point ids → hostai_*.

The faces live in Firestore ``sj_test_vision_vectors`` and are searched there.
Point ids are kept as UUIDs: an earlier search index accepted nothing else, and
the HostAI import ids (``hostai-{uuid}``) had to be rewritten for it.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from typing import Any

from .vector_store import vector_document
from .venue_segments import (
    canonicalize_venue_id,
    face_collection_name,
    legacy_face_collections,
    venue_id_lookup_keys,
)

LOG = logging.getLogger("sj-test-vision.gallery_migrate")

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HOSTAI_PREFIX = "hostai-"
_NS = uuid.UUID("7c2e9b1a-4f3d-5a68-9c0e-1d2f3a4b5c6d")


def normalize_qdrant_point_id(raw: str) -> str:
    """Return a Qdrant-safe UUID string for a Firestore vector doc id."""
    text = str(raw or "").strip()
    if not text:
        return str(uuid.uuid4())
    if _UUID_RE.fullmatch(text):
        return text.lower()
    if text.startswith(_HOSTAI_PREFIX):
        rest = text[len(_HOSTAI_PREFIX) :]
        if _UUID_RE.fullmatch(rest):
            return rest.lower()
    return str(uuid.uuid5(_NS, text))


def venue_face_collections(venue_id: str) -> list[str]:
    """Primary hostai_* first, then every legacy alias for the venue."""
    vid = canonicalize_venue_id(venue_id)
    primary = face_collection_name(vid, "face")
    names = [primary]
    for legacy in legacy_face_collections(vid, "face"):
        if legacy not in names:
            names.append(legacy)
    for key in venue_id_lookup_keys(vid):
        for prefix in ("hostai", "sjtv"):
            name = f"{prefix}_{key}_face"
            if name not in names:
                names.append(name)
    return names


def _face_quality(payload: dict[str, Any]) -> float:
    try:
        return float(payload.get("face_quality") or payload.get("det_score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _associated_at(payload: dict[str, Any]) -> float:
    try:
        return float(payload.get("associated_at") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def promote_venue_galleries(
    vision_fs: Any,
    *,
    venue_id: str,
    max_associations: int = 12,
    dry_run: bool = False,
    expected_dim: int = 512,
) -> dict[str, Any]:
    """Rewrite venue face vectors into ``hostai_{venue}_face`` with UUID point ids.

    Keeps the top ``max_associations`` templates per user by face_quality.
    Deletes leftover sjtv_* / duplicate docs for those users in venue collections.
    """
    vid = canonicalize_venue_id(venue_id)
    primary = face_collection_name(vid, "face")
    wanted = set(venue_face_collections(vid))
    stats: dict[str, Any] = {
        "venue_id": vid,
        "primary": primary,
        "scanned": 0,
        "users": 0,
        "kept": 0,
        "written": 0,
        "deleted": 0,
        "skipped_dim": 0,
        "dry_run": bool(dry_run),
    }

    # collection → list[(doc_id, ref, vector, payload)]
    by_user: dict[str, list[dict[str, Any]]] = {}
    for doc in vision_fs.collection("sj_test_vision_vectors").stream():
        data = doc.to_dict() or {}
        collection = str(data.get("collection") or "")
        if collection not in wanted:
            continue
        stats["scanned"] += 1
        vector = data.get("vector") or []
        if not isinstance(vector, list) or len(vector) != int(expected_dim):
            stats["skipped_dim"] += 1
            continue
        payload = dict(data.get("payload") or {})
        if payload.get("active") is False or data.get("active") is False:
            continue
        user_id = str(
            payload.get("user_id") or payload.get("person_id") or data.get("user_id") or ""
        ).strip()
        if not user_id:
            continue
        by_user.setdefault(user_id, []).append(
            {
                "doc_id": doc.id,
                "ref": doc.reference,
                "collection": collection,
                "vector": [float(v) for v in vector],
                "payload": payload,
            }
        )

    stats["users"] = len(by_user)
    batch = None if dry_run else vision_fs.batch()
    batch_ops = 0
    BATCH_LIMIT = 40

    def _flush() -> None:
        nonlocal batch, batch_ops
        if dry_run or batch is None or batch_ops == 0:
            return
        batch.commit()
        batch = vision_fs.batch()
        batch_ops = 0

    for user_id, rows in by_user.items():
        ranked = sorted(
            rows,
            key=lambda row: (
                _face_quality(row["payload"]),
                _associated_at(row["payload"]),
            ),
            reverse=True,
        )
        keep = ranked[: max(1, int(max_associations))]
        keep_doc_ids = {str(row["doc_id"]) for row in keep}
        stats["kept"] += len(keep)
        survivor_ids: set[str] = set()

        for row in keep:
            doc_id = str(row["doc_id"])
            canon = normalize_qdrant_point_id(doc_id)
            payload = dict(row["payload"])
            payload["user_id"] = user_id
            payload["person_id"] = user_id
            payload["venue_id"] = vid
            payload["active"] = True
            if row["collection"] != primary:
                payload["migrated_from"] = row["collection"]
            if doc_id != canon:
                payload["migrated_point_id"] = doc_id

            # Already canonical on primary — leave the Firestore doc alone.
            if row["collection"] == primary and doc_id == canon:
                survivor_ids.add(doc_id)
                continue

            # Same UUID doc id living under sjtv_*: flip the collection field in place.
            if doc_id == canon:
                survivor_ids.add(doc_id)
                stats["written"] += 1
                if dry_run:
                    continue
                assert batch is not None
                batch.set(
                    row["ref"],
                    {
                        **vector_document(primary, row["vector"], payload),
                        "updated_at": time.time(),
                    },
                )
                batch_ops += 1
                if batch_ops >= BATCH_LIMIT:
                    _flush()
                continue

            # Non-UUID / hostai-{uuid} id: write a UUID doc, delete the old one later.
            survivor_ids.add(canon)
            stats["written"] += 1
            if dry_run:
                continue
            assert batch is not None
            batch.set(
                vision_fs.collection("sj_test_vision_vectors").document(canon),
                {
                    **vector_document(primary, row["vector"], payload),
                    "updated_at": time.time(),
                },
            )
            batch_ops += 1
            if batch_ops >= BATCH_LIMIT:
                _flush()

        for row in rows:
            doc_id = str(row["doc_id"])
            if doc_id in survivor_ids:
                continue
            stats["deleted"] += 1
            if dry_run:
                continue
            assert batch is not None
            batch.delete(row["ref"])
            batch_ops += 1
            if batch_ops >= BATCH_LIMIT:
                _flush()

    _flush()
    LOG.info(
        "promote venue=%s scanned=%s users=%s kept=%s written=%s deleted=%s dry_run=%s",
        vid,
        stats["scanned"],
        stats["users"],
        stats["kept"],
        stats["written"],
        stats["deleted"],
        dry_run,
    )
    return stats
