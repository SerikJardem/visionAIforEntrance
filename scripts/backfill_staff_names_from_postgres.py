#!/usr/bin/env python3
"""Copy Admin FaceEmployeeLink names into Vision user display_name.

Run on fast-api-backend (has Postgres + optional Vision Firestore SA):

  DATABASE_URL=postgresql+psycopg://hostai:hostai@postgres:5432/hostai \\
  USER_STORE=firestore GOOGLE_CLOUD_PROJECT=hostai-505414 \\
  FIRESTORE_DATABASE=sj-test-vision \\
  python scripts/backfill_staff_names_from_postgres.py --execute

Or dry-run without --execute.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.store import UserStore  # noqa: E402
from app.venue_segments import canonicalize_venue_id  # noqa: E402

LOG = logging.getLogger("backfill_staff_names_pg")


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database-url", default=os.getenv("DATABASE_URL", "").strip())
    p.add_argument("--venue", action="append", default=[])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    return p.parse_args()


def _fetch(engine: Any, slugs: list[str] | None) -> list[dict[str, Any]]:
    from sqlalchemy import text

    sql = """
        SELECT v.slug AS venue_id,
               fel.face_id AS face_id,
               TRIM(CONCAT(COALESCE(e.first_name, ''), ' ', COALESCE(e.last_name, ''))) AS name
        FROM face_employee_links fel
        JOIN venues v ON v.id = fel.venue_id
        JOIN employees e ON e.id = fel.employee_id
        WHERE fel.face_id IS NOT NULL
          AND fel.face_id <> ''
          AND fel.face_id NOT LIKE 'candidate:%%'
          AND TRIM(CONCAT(COALESCE(e.first_name, ''), ' ', COALESCE(e.last_name, ''))) <> ''
    """
    params: dict[str, Any] = {}
    if slugs:
        sql += " AND v.slug = ANY(:slugs)"
        params["slugs"] = slugs
    sql += " ORDER BY v.slug, name"
    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).mappings().all()
    return [dict(r) for r in rows]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse()
    if not args.execute and not args.dry_run:
        LOG.error("pass --dry-run or --execute")
        return 2
    if not args.database_url:
        LOG.error("DATABASE_URL required")
        return 2
    from sqlalchemy import create_engine

    engine = create_engine(args.database_url)
    slugs = [canonicalize_venue_id(v) for v in args.venue if canonicalize_venue_id(v)]
    rows = _fetch(engine, slugs or None)
    LOG.info("postgres named links=%s", len(rows))

    users = UserStore(
        backend="firestore",
        firestore_project=os.getenv("GOOGLE_CLOUD_PROJECT", "hostai-505414"),
    )
    users.ensure_schema()

    filled = 0
    skipped = 0
    missing = 0
    for row in rows:
        venue_id = canonicalize_venue_id(str(row.get("venue_id") or ""))
        face_id = str(row.get("face_id") or "").strip()
        name = str(row.get("name") or "").strip()[:80]
        if not venue_id or not face_id or not name:
            continue
        profile = users.get(venue_id, face_id)
        if profile is None:
            missing += 1
            continue
        cur = str(profile.get("display_name") or "").strip()
        if cur:
            skipped += 1
            continue
        filled += 1
        LOG.info("fill %s %s → %s", venue_id, face_id[:12], name)
        if args.dry_run:
            continue
        users.set_profile(venue_id, face_id, display_name=name)
        if str(profile.get("role") or "") != "employee":
            users.set_role(venue_id, face_id, "employee")
        users.upsert_face_employee_link(
            venue_id, face_id, face_id, display_name=name, is_active=True
        )
    LOG.info(
        "done filled=%s skipped_named=%s missing_vision=%s dry_run=%s",
        filled,
        skipped,
        missing,
        not args.execute,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
