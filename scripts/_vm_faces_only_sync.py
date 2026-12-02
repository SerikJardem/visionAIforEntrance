#!/usr/bin/env python3
"""Minimal faces-only sync for Admin VM (postgres docker + google.json).

Run inside hostai-api (or any container on hostai_hostai with deps):

  GOOGLE_APPLICATION_CREDENTIALS=/secrets/google.json \\
  DATABASE_URL=postgresql+psycopg://hostai:hostai@postgres:5432/hostai \\
  python /tmp/_vm_faces_only_sync.py --venue hookahplace-estet-2 --venue shishka-markova
"""

from __future__ import annotations

import argparse
import base64
import os
import time
from datetime import datetime, timedelta, timezone

from google.cloud import firestore
from google.cloud import storage
from sqlalchemy import create_engine, text

PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "hostai-505414")
VISION_DB = os.getenv("FIRESTORE_DATABASE", "sj-test-vision")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--venue", action="append", default=[])
    p.add_argument("--since-days", type=int, default=90)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    venues = args.venue or ["hookahplace-estet-2", "shishka-markova"]
    since = datetime.now(timezone.utc) - timedelta(days=args.since_days)
    db_url = os.environ["DATABASE_URL"]
    engine = create_engine(db_url)
    fs = firestore.Client(project=PROJECT, database=VISION_DB)
    gcs = storage.Client(project=PROJECT)

    for venue_id in venues:
        sql = text(
            """
            SELECT DISTINCT ON (g.guest_id)
                   g.guest_id, g.photo_url, g.arrived_at
            FROM guest_arrivals g
            JOIN venues v ON v.id = g.venue_id
            WHERE v.slug = :slug
              AND g.arrived_at >= :since
              AND g.guest_id IS NOT NULL AND g.guest_id <> ''
              AND g.photo_url IS NOT NULL AND g.photo_url <> ''
              AND g.guest_id NOT LIKE 'unregistered:%%'
            ORDER BY g.guest_id, g.arrived_at DESC
            """
        )
        with engine.connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, {"slug": venue_id, "since": since}).mappings()]
        set_ok = skipped = failed = 0
        for row in rows:
            guest_id = str(row["guest_id"])
            photo = str(row["photo_url"] or "")
            doc_id = f"{venue_id}_{guest_id}"
            ref = fs.collection("sj_test_vision_users").document(doc_id)
            doc = ref.get()
            if doc.exists and str((doc.to_dict() or {}).get("last_face_b64") or "").strip():
                skipped += 1
                continue
            if args.dry_run:
                set_ok += 1
                continue
            try:
                if not photo.startswith("gs://"):
                    failed += 1
                    continue
                rest = photo[5:]
                bucket, _, blob = rest.partition("/")
                raw = bytes(gcs.bucket(bucket).blob(blob).download_as_bytes())
                if len(base64.b64encode(raw)) > 60000:
                    failed += 1
                    continue
                encoded = base64.b64encode(raw).decode("ascii")
                payload = {
                    "venue_id": venue_id,
                    "user_id": guest_id,
                    "last_face_b64": encoded,
                    "updated_at": time.time(),
                }
                if not doc.exists:
                    payload["created_at"] = time.time()
                    payload["source"] = "vm_faces_only_sync"
                ref.set(payload, merge=True)
                set_ok += 1
            except Exception:
                failed += 1
        print(f"{venue_id}: faces_set={set_ok} skipped_has={skipped} failed={failed} candidates={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
