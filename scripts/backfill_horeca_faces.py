"""Backfill sj-test-vision last_face_b64 from HostAI guest_arrivals photo_url.

Runs inside hostai-api (has Postgres, GCS, OpenCV, Firestore SA).
"""

from __future__ import annotations

import argparse
import base64
import logging
import os
import time
from typing import Any

import cv2
import numpy as np
from google.cloud import firestore, storage
from sqlalchemy import create_engine, text

LOG = logging.getLogger("backfill_horeca_faces")

# VM slug → analytics venue_id
TARGETS = {
    "ng-7hills": "ng-7hills",
    "hookahplace-estet-2": "hookahplace-estet-2",
    "shishka-markova": "shishka-markova",
    "hookahplace-estet": "shishka-markova",  # alias if still present in DB
}

MAX_B64 = 60000


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--venue", action="append", default=[], help="analytics venue_id (repeatable)")
    p.add_argument("--since-days", type=int, default=90)
    p.add_argument("--limit-guests", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _letterbox(img: np.ndarray, size: int = 320) -> np.ndarray:
    h, w = img.shape[:2]
    side = max(int(h), int(w), 1)
    canvas = np.full((side, side, 3), (16, 16, 20), dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = img
    if side != size:
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return canvas


def _thumb(image_bytes: bytes) -> bytes | None:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    work = _letterbox(img, size=320)
    for quality in (85, 70, 55, 40, 28):
        ok, buf = cv2.imencode(".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            continue
        raw = bytes(buf)
        if len(base64.b64encode(raw)) <= MAX_B64:
            return raw
    return None


def _download(gcs: Any, url: str) -> bytes | None:
    photo = str(url or "").strip()
    if not photo.startswith("gs://"):
        return None
    rest = photo[5:]
    bucket, _, path = rest.partition("/")
    if not bucket or not path:
        return None
    try:
        return bytes(gcs.bucket(bucket).blob(path).download_as_bytes())
    except Exception as exc:
        LOG.warning("download failed %s: %s", photo[:100], exc)
        return None


def _latest_photos(engine: Any, vm_slug: str, since_days: int) -> dict[str, str]:
    sql = text(
        """
        SELECT DISTINCT ON (g.guest_id)
          g.guest_id, g.photo_url
        FROM guest_arrivals g
        JOIN venues v ON v.id = g.venue_id
        WHERE v.slug = :slug
          AND g.arrived_at >= NOW() - (:days * INTERVAL '1 day')
          AND g.guest_id IS NOT NULL AND g.guest_id <> ''
          AND g.guest_id NOT LIKE 'unregistered:%%'
          AND g.guest_id NOT LIKE 'merge-ask:%%'
          AND COALESCE(g.source_kind, '') <> 'merge_review'
          AND COALESCE(g.photo_url, '') <> ''
          AND COALESCE(g.is_test_source, FALSE) IS FALSE
        ORDER BY g.guest_id, g.arrived_at DESC, g.id DESC
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(sql, {"slug": vm_slug, "days": since_days}).all()
    return {str(gid): str(url) for gid, url in rows}


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    db_url = os.environ.get("DATABASE_URL", "").strip()
    if not db_url:
        raise SystemExit("DATABASE_URL required")
    # SQLAlchemy URL may already be set for hostai
    engine = create_engine(db_url)

    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "hostai-505414")
    fs = firestore.Client(project=project, database="sj-test-vision")
    gcs = storage.Client(project=project)

    wanted = set(args.venue) if args.venue else set(TARGETS.values())
    # unique vm_slug → venue_id for wanted analytics ids
    pairs: list[tuple[str, str]] = []
    seen_vid: set[str] = set()
    for vm_slug, venue_id in TARGETS.items():
        if venue_id not in wanted or venue_id in seen_vid:
            continue
        # Prefer canonical slug if both estet aliases map same venue_id
        pairs.append((vm_slug, venue_id))
        seen_vid.add(venue_id)
    # Prefer ng-7hills / estet-2 / markova canonicals only
    pairs = [(s, v) for s, v in pairs if s in {"ng-7hills", "hookahplace-estet-2", "shishka-markova"}]

    totals = {"candidates": 0, "set": 0, "skipped_has": 0, "failed": 0}
    for vm_slug, venue_id in pairs:
        photos = _latest_photos(engine, vm_slug, args.since_days)
        if args.limit_guests > 0:
            photos = dict(list(photos.items())[: args.limit_guests])
        LOG.info("venue %s slug=%s candidates=%s", venue_id, vm_slug, len(photos))
        totals["candidates"] += len(photos)
        done = 0
        for guest_id, photo_url in photos.items():
            done += 1
            doc_id = f"{venue_id}_{guest_id}"
            ref = fs.collection("sj_test_vision_users").document(doc_id)
            snap = ref.get()
            data = snap.to_dict() if snap.exists else {}
            if str((data or {}).get("last_face_b64") or "").strip():
                totals["skipped_has"] += 1
                continue
            if args.dry_run:
                totals["set"] += 1
                continue
            raw = _download(gcs, photo_url)
            if not raw:
                totals["failed"] += 1
                continue
            thumb = _thumb(raw)
            if not thumb:
                totals["failed"] += 1
                continue
            encoded = base64.b64encode(thumb).decode("ascii")
            now = time.time()
            # Ensure user doc exists (merge) so orphan photos still attach.
            ref.set(
                {
                    "venue_id": venue_id,
                    "user_id": guest_id,
                    "last_face_b64": encoded,
                    "face_quality": 1.0,
                    "updated_at": now,
                },
                merge=True,
            )
            totals["set"] += 1
            if done % 50 == 0:
                LOG.info("venue %s progress %s/%s set=%s failed=%s", venue_id, done, len(photos), totals["set"], totals["failed"])
        LOG.info("venue %s done", venue_id)
    LOG.info("totals %s", totals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
