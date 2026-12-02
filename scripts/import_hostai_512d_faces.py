#!/usr/bin/env python3
"""Copy active 512-d HostAI face templates into Vision production collections.

Source (Admin / guest-recognition Firestore):
  venues/{slug}/face_embeddings  (active, len(embedding)==512)
  venues/{slug}/face_users

Destination (Vision Firestore database sj-test-vision):
  sj_test_vision_vectors     collection = hostai_{slug}_face
  sj_test_vision_users       profile rows keyed by venue_id + user_id
  last_face_b64              avatar from reference_photo_uri / source_photo_uri

Skips 128-d and inactive templates. Does not write back to HostAI.
Imported faces are searchable as soon as they are written; no redeploy needed.

Examples
--------
  export HOSTAI_FIRESTORE_DATABASE=guest-recognition-ew4
  python scripts/import_hostai_512d_faces.py --venue hookahplace-estet-2 --dry-run
  python scripts/import_hostai_512d_faces.py --venue hookahplace-estet-2 --venue shishka-markova
  python scripts/import_hostai_512d_faces.py --all-cutover
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

# Allow `python scripts/...` from the repo root or sj-test-vision/.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.vector_store import vector_document  # noqa: E402
from app.venue_segments import (  # noqa: E402
    VISION_CUTOVER_VENUES,
    canonicalize_venue_id,
    face_collection_name,
    hostai_place_id,
)

LOG = logging.getLogger("import_hostai_512d")

# Live Admin catalog (VM FIRESTORE_DATABASE).
HOSTAI_FS_DB = os.getenv("HOSTAI_FIRESTORE_DATABASE", "guest-recognition-ew4")
VISION_FS_DB = os.getenv("VISION_FIRESTORE_DATABASE", "sj-test-vision")
PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "hostai-505414")
EXPECTED_DIM = 512
_GCS_CLIENT: Any = None


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--venue", action="append", default=[], help="Canonical venue slug (repeatable)")
    p.add_argument(
        "--all-cutover",
        action="store_true",
        help=f"Import every venue in VISION_CUTOVER_VENUES ({sorted(VISION_CUTOVER_VENUES)})",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="Max templates per venue (0 = all)")
    p.add_argument("--skip-avatars", action="store_true", help="Do not download reference photos")
    p.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Do not prefetch existing hostai-* point ids (slower per-doc checks)",
    )
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--hostai-db", default=HOSTAI_FS_DB)
    p.add_argument("--vision-db", default=VISION_FS_DB)
    return p.parse_args()


def _fs(project: str, database: str) -> Any:
    from google.cloud import firestore

    return firestore.Client(project=project, database=database)


def _venues(args: argparse.Namespace) -> list[str]:
    out: list[str] = []
    for raw in args.venue:
        vid = canonicalize_venue_id(raw)
        if vid and vid not in out:
            out.append(vid)
    if args.all_cutover:
        for vid in sorted(VISION_CUTOVER_VENUES):
            if vid not in out:
                out.append(vid)
    if not out:
        raise SystemExit("Pass --venue SLUG and/or --all-cutover")
    return out


def _active_512(docs: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    skipped_dim: dict[int, int] = {}
    inactive = 0
    for doc in docs:
        data = doc.to_dict() or {}
        if data.get("active") is False:
            inactive += 1
            continue
        emb = data.get("embedding") or data.get("vector") or []
        if not isinstance(emb, list):
            continue
        dim = len(emb)
        if dim != EXPECTED_DIM:
            skipped_dim[dim] = skipped_dim.get(dim, 0) + 1
            continue
        user_id = str(data.get("user_id") or data.get("person_id") or "").strip()
        if not user_id:
            continue
        rows.append(
            {
                "template_id": str(doc.id),
                "user_id": user_id,
                "embedding": [float(v) for v in emb],
                "sharpness": float(data.get("sharpness") or 0.0),
                "face_size": float(data.get("face_size") or 0.0),
                "source_photo_uri": str(data.get("source_photo_uri") or "") or None,
            }
        )
    if skipped_dim:
        LOG.info("skipped non-%sd dims=%s inactive=%s", EXPECTED_DIM, skipped_dim, inactive)
    elif inactive:
        LOG.info("inactive skipped=%s", inactive)
    return rows


def _profile_map(docs: Any) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for doc in docs:
        data = doc.to_dict() or {}
        user_id = str(data.get("user_id") or doc.id).strip()
        if not user_id or data.get("active") is False:
            continue
        if data.get("merged_into"):
            continue
        out[user_id] = data
    return out


def _prefetch_imported_ids(vision_fs: Any, collection: str) -> set[str]:
    """Template ids already present in this collection (legacy hostai-* or UUID docs)."""
    out: set[str] = set()
    try:
        docs = (
            vision_fs.collection("sj_test_vision_vectors")
            .where("collection", "==", collection)
            .stream()
        )
        for doc in docs:
            did = str(doc.id or "")
            if did.startswith("hostai-"):
                out.add(did.removeprefix("hostai-"))
            data = doc.to_dict() or {}
            payload = data.get("payload") or {}
            tid = ""
            if isinstance(payload, dict):
                tid = str(payload.get("hostai_template_id") or "").strip()
            if tid:
                out.add(tid)
            elif did:
                out.add(did)
    except Exception as exc:
        LOG.warning("prefetch existing ids failed collection=%s err=%s", collection, exc)
    LOG.info("existing imported templates for %s: %s", collection, len(out))
    return out


def _already_imported(vision_fs: Any, collection: str, template_id: str) -> bool:
    candidates = [str(template_id), f"hostai-{template_id}"]
    try:
        candidates.append(str(uuid.UUID(str(template_id))))
    except (TypeError, ValueError):
        candidates.append(
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"hostai-template:{template_id}"))
        )
    for point_id in candidates:
        ref = vision_fs.collection("sj_test_vision_vectors").document(point_id)
        doc = ref.get()
        if not doc.exists:
            continue
        data = doc.to_dict() or {}
        if str(data.get("collection") or "") == collection:
            return True
    return False


def _gcs_client() -> Any:
    global _GCS_CLIENT
    if _GCS_CLIENT is not None:
        return _GCS_CLIENT
    from google.cloud import storage

    _GCS_CLIENT = storage.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or PROJECT)
    return _GCS_CLIENT


def _download_photo(url: str) -> bytes | None:
    photo = str(url or "").strip()
    if not photo:
        return None
    try:
        if photo.startswith("gs://"):
            rest = photo[5:]
            bucket_name, _, blob_name = rest.partition("/")
            if not bucket_name or not blob_name:
                return None
            return bytes(_gcs_client().bucket(bucket_name).blob(blob_name).download_as_bytes())
        if photo.startswith("http://") or photo.startswith("https://"):
            import urllib.request

            with urllib.request.urlopen(photo, timeout=30) as resp:  # noqa: S310
                return bytes(resp.read())
    except Exception as exc:
        LOG.warning("photo download failed url=%s err=%s", photo[:120], exc)
        return None
    return None


def _thumb_bytes(image_bytes: bytes, *, max_b64: int = 60000) -> bytes | None:
    if not image_bytes:
        return None
    try:
        from app.face_thumb import encode_face_thumb

        thumb = encode_face_thumb(image_bytes, None, full_frame=True, max_b64=max_b64)
        if thumb:
            return thumb
    except Exception as exc:
        LOG.debug("encode_face_thumb unavailable (%s)", exc)
    if len(base64.b64encode(image_bytes)) <= max_b64:
        return image_bytes
    return None


def _best_photo_uri(profile: dict[str, Any], templates: list[dict[str, Any]], user_id: str) -> str:
    ref = str(profile.get("reference_photo_uri") or "").strip()
    if ref:
        return ref
    # Prefer sharpest template photo for this user.
    ranked = [
        t
        for t in templates
        if t["user_id"] == user_id and str(t.get("source_photo_uri") or "").strip()
    ]
    ranked.sort(key=lambda t: float(t.get("sharpness") or 0.0) + float(t.get("face_size") or 0.0), reverse=True)
    if ranked:
        return str(ranked[0].get("source_photo_uri") or "")
    return ""


def _write_avatar(
    vision_fs: Any,
    *,
    venue_id: str,
    user_id: str,
    photo_uri: str,
    dry_run: bool,
) -> bool:
    if not photo_uri:
        return False
    if dry_run:
        return True
    # Must match UserStore doc ids (`venue_user`), not legacy `venue:user`.
    user_doc_id = f"{venue_id}_{user_id}"
    ref = vision_fs.collection("sj_test_vision_users").document(user_doc_id)
    existing = ref.get()
    if existing.exists:
        cur = existing.to_dict() or {}
        if str(cur.get("last_face_b64") or "").strip():
            return False
    raw = _download_photo(photo_uri)
    if not raw:
        return False
    thumb = _thumb_bytes(raw)
    if not thumb:
        return False
    encoded = base64.b64encode(thumb).decode("ascii")
    if existing.exists:
        ref.set({"last_face_b64": encoded, "updated_at": time.time()}, merge=True)
    else:
        ref.set(
            {
                "venue_id": venue_id,
                "user_id": user_id,
                "last_face_b64": encoded,
                "created_at": time.time(),
                "updated_at": time.time(),
                "short_key": str(uuid.uuid4())[:8],
                "source": "hostai_import_512d",
            },
            merge=True,
        )
    return True


def import_venue(
    *,
    hostai_fs: Any,
    vision_fs: Any,
    venue_id: str,
    dry_run: bool,
    limit: int,
    skip_avatars: bool,
    prefetch_existing: bool = True,
) -> dict[str, int]:
    slug = hostai_place_id(venue_id=venue_id)
    collection = face_collection_name(venue_id, "face")
    LOG.info("venue=%s hostai_slug=%s collection=%s", venue_id, slug, collection)

    emb_docs = (
        hostai_fs.collection("venues").document(slug).collection("face_embeddings").stream()
    )
    templates = _active_512(emb_docs)
    if limit > 0:
        templates = templates[:limit]

    user_docs = hostai_fs.collection("venues").document(slug).collection("face_users").stream()
    profiles = _profile_map(user_docs)

    existing_ids: set[str] = set()
    if not dry_run and prefetch_existing:
        existing_ids = _prefetch_imported_ids(vision_fs, collection)

    stats = {
        "templates": len(templates),
        "users_touched": 0,
        "vectors_written": 0,
        "vectors_skipped": 0,
        "profiles_written": 0,
        "avatars_written": 0,
    }
    touched_users: set[str] = set()
    profiles_done: set[str] = set()
    batch = None if dry_run else vision_fs.batch()
    batch_ops = 0
    # 512-d float vectors are large; keep commits well under Firestore 10 MiB limit.
    BATCH_LIMIT = 25

    def _flush_batch() -> None:
        nonlocal batch, batch_ops
        if dry_run or batch is None or batch_ops == 0:
            return
        batch.commit()
        batch = vision_fs.batch()
        batch_ops = 0

    for idx, row in enumerate(templates, start=1):
        template_id = row["template_id"]
        user_id = row["user_id"]
        # Point ids are UUIDs, never "hostai-{uuid}".
        try:
            point_id = str(uuid.UUID(str(template_id)))
        except (TypeError, ValueError):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"hostai-template:{template_id}"))
        if dry_run:
            pass
        elif prefetch_existing:
            if template_id in existing_ids:
                stats["vectors_skipped"] += 1
                touched_users.add(user_id)
                continue
        elif _already_imported(vision_fs, collection, template_id):
            stats["vectors_skipped"] += 1
            touched_users.add(user_id)
            continue
        quality = float(row["sharpness"] or 0.0) + float(row["face_size"] or 0.0)
        payload = {
            "user_id": user_id,
            "person_id": user_id,
            "venue_id": venue_id,
            "active": True,
            "source": "hostai_import_512d",
            "hostai_template_id": template_id,
            "face_quality": quality,
            "associated_at": time.time(),
            "source_photo_uri": row.get("source_photo_uri"),
        }
        if dry_run:
            if idx <= 3 or idx % 100 == 0:
                LOG.info("dry-run vector #%s user=%s template=%s", idx, user_id[:12], template_id[:12])
        else:
            assert batch is not None
            batch.set(
                vision_fs.collection("sj_test_vision_vectors").document(point_id),
                vector_document(collection, row["embedding"], payload),
            )
            batch_ops += 1
            if batch_ops >= BATCH_LIMIT:
                _flush_batch()
            if idx % 100 == 0:
                LOG.info("queued vectors %s/%s venue=%s", idx, len(templates), venue_id)
        stats["vectors_written"] += 1
        touched_users.add(user_id)

        if user_id in profiles_done:
            continue
        profiles_done.add(user_id)
        profile = profiles.get(user_id) or {}
        user_doc_id = f"{venue_id}_{user_id}"
        # Omit a blank name/comment. merge=True would otherwise erase a label
        # that staff already saved on the arrival and we copied onto the profile.
        imported_name = str(profile.get("display_name") or profile.get("name") or "").strip()[:80]
        imported_comment = str(profile.get("comment") or "").strip()[:500]
        user_payload = {
            "venue_id": venue_id,
            "user_id": user_id,
            "role": "employee" if str(profile.get("role") or "").lower() == "employee" else "visitor",
            "merged_into": "",
            "updated_at": time.time(),
            "source": "hostai_import_512d",
            "reference_photo_uri": str(profile.get("reference_photo_uri") or "") or None,
        }
        if imported_name:
            user_payload["display_name"] = imported_name
        if imported_comment:
            user_payload["comment"] = imported_comment
        if dry_run:
            if len(profiles_done) <= 3 or len(profiles_done) % 100 == 0:
                LOG.info("dry-run profile #%s %s", len(profiles_done), user_id[:12])
        else:
            ref = vision_fs.collection("sj_test_vision_users").document(user_doc_id)
            # Avoid extra reads on cold import: merge set is enough for new galleries.
            user_payload.setdefault("created_at", time.time())
            user_payload.setdefault("short_key", str(uuid.uuid4())[:8])
            assert batch is not None
            batch.set(ref, user_payload, merge=True)
            batch_ops += 1
            if batch_ops >= BATCH_LIMIT:
                _flush_batch()
            stats["profiles_written"] += 1

    _flush_batch()

    # Avatars once per imported template user (best photo). Broader backfill: sync --faces-only.
    if not skip_avatars:
        avatar_users = sorted(touched_users)
        LOG.info("avatars candidates=%s venue=%s", len(avatar_users), venue_id)
        for aidx, user_id in enumerate(avatar_users, start=1):
            profile = profiles.get(user_id) or {}
            uri = _best_photo_uri(profile, templates, user_id)
            if _write_avatar(
                vision_fs,
                venue_id=venue_id,
                user_id=user_id,
                photo_uri=uri,
                dry_run=dry_run,
            ):
                stats["avatars_written"] += 1
            if aidx % 50 == 0:
                LOG.info("avatars progress %s/%s venue=%s", aidx, len(avatar_users), venue_id)

    stats["users_touched"] = len(touched_users)
    return stats


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    venues = _venues(args)
    hostai_fs = _fs(args.project, args.hostai_db)
    vision_fs = _fs(args.project, args.vision_db)
    LOG.info(
        "project=%s hostai_db=%s vision_db=%s dry_run=%s venues=%s",
        args.project,
        args.hostai_db,
        args.vision_db,
        args.dry_run,
        venues,
    )
    totals = {
        "templates": 0,
        "vectors_written": 0,
        "vectors_skipped": 0,
        "profiles_written": 0,
        "avatars_written": 0,
    }
    for venue_id in venues:
        stats = import_venue(
            hostai_fs=hostai_fs,
            vision_fs=vision_fs,
            venue_id=venue_id,
            dry_run=args.dry_run,
            limit=args.limit,
            skip_avatars=bool(args.skip_avatars),
            prefetch_existing=not bool(args.no_skip_existing),
        )
        LOG.info("done venue=%s %s", venue_id, stats)
        for key in totals:
            totals[key] += int(stats.get(key) or 0)
    LOG.info("totals %s", totals)
    if args.dry_run:
        LOG.info("dry-run only — no documents written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
