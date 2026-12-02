#!/usr/bin/env python3
"""Mirror HoReCa guest_arrivals from VM Postgres into sj-test-vision analytics.

Safe by design:
  - Registers venues with product_line=horeca and empty Telegram fields
  - Does NOT touch VM Sheet sync, Telegram bots, or webhook URLs
  - Idempotent via external_event_id = vmga:{arrival_id}
  - Copies guest capture photos into last_face_b64 when the profile has no avatar

Usage (from a host that can reach Cloud SQL / VM Postgres):

  export DATABASE_URL='postgresql+psycopg://…'
  export USER_STORE=firestore
  export GOOGLE_CLOUD_PROJECT=hostai-505414
  # optional: FIRESTORE_DATABASE=sj-test-vision  (if your client supports it)

  python scripts/sync_horeca_arrivals.py --dry-run
  python scripts/sync_horeca_arrivals.py --since-days 30
  python scripts/sync_horeca_arrivals.py --venue ng-7hills
  python scripts/sync_horeca_arrivals.py --venue ng-7hills --faces-only
  python scripts/sync_horeca_arrivals.py --labels-only

``--labels-only`` copies the latest arrival name and comment onto a face
profile when that field is still blank. It does not replay visits or photos,
and it does not replace a name already stored on the profile.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Allow `python scripts/sync_horeca_arrivals.py` from repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.profile_labels import apply_label_map, fold_latest_labels  # noqa: E402
from app.store import UserStore  # noqa: E402
from app.tenants import TenantRegistry  # noqa: E402
from app.venue_segments import (  # noqa: E402
    PRODUCT_HORECA,
    RETAIL_VENUES,
    RETIRED_VM_SLUGS,
    horeca_sync_targets,
)

LOG = logging.getLogger("sync_horeca_arrivals")
_GCS_CLIENT: Any = None


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database-url", default=os.getenv("DATABASE_URL", "").strip())
    p.add_argument("--venue", action="append", default=[], help="Limit to venue_id (repeatable)")
    p.add_argument("--since-days", type=int, default=90)
    p.add_argument("--since", default="", help="ISO datetime lower bound (overrides --since-days)")
    p.add_argument("--limit", type=int, default=0, help="Max rows per venue (0 = no cap)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--ensure-venues-only", action="store_true", help="Register venues, skip arrivals")
    p.add_argument(
        "--labels-only",
        action="store_true",
        help="Fill blank profile names/comments from arrival history; do not write visits",
    )
    p.add_argument(
        "--faces-only",
        action="store_true",
        help="Skip visit writes; only backfill missing last_face_b64 from photo_url",
    )
    p.add_argument(
        "--skip-faces",
        action="store_true",
        help="Do not download/copy guest photos into avatars",
    )
    return p.parse_args()


def _since_ts(args: argparse.Namespace) -> datetime:
    if args.since.strip():
        raw = args.since.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(raw)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - timedelta(days=max(1, int(args.since_days)))


def _connect(url: str) -> Any:
    try:
        from sqlalchemy import create_engine
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("sqlalchemy required: pip install sqlalchemy psycopg") from exc
    if not url:
        raise SystemExit("DATABASE_URL / --database-url required to sync arrivals")
    return create_engine(url)


def _gcs_client() -> Any:
    global _GCS_CLIENT
    if _GCS_CLIENT is not None:
        return _GCS_CLIENT
    from google.cloud import storage

    _GCS_CLIENT = storage.Client(project=os.getenv("GOOGLE_CLOUD_PROJECT") or None)
    return _GCS_CLIENT


def _download_photo(url: str) -> bytes | None:
    """Fetch a guest capture from gs:// or https://; return raw bytes or None."""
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
            with urllib.request.urlopen(photo, timeout=30) as resp:  # noqa: S310
                return bytes(resp.read())
    except Exception as exc:
        LOG.warning("photo download failed url=%s err=%s", photo[:120], exc)
        return None
    return None


def _thumb_from_photo(image_bytes: bytes, *, max_b64: int = 60000) -> bytes | None:
    """Guest captures are already face crops — keep under last_face base64 cap."""
    import base64

    if not image_bytes:
        return None
    try:
        from app.face_thumb import encode_face_thumb

        thumb = encode_face_thumb(image_bytes, None, full_frame=True, max_b64=max_b64)
        if thumb:
            return thumb
    except Exception as exc:
        LOG.debug("encode_face_thumb unavailable (%s); using raw JPEG if it fits", exc)
    if len(base64.b64encode(image_bytes)) <= max_b64:
        return image_bytes
    # Last resort without OpenCV: truncate is unsafe for JPEG; skip.
    LOG.warning("photo too large for last_face without opencv resize bytes=%s", len(image_bytes))
    return None


def _backfill_faces(
    *,
    users: UserStore,
    venue_id: str,
    photos_by_guest: dict[str, str],
    dry_run: bool,
) -> dict[str, int]:
    """Set last_face_b64 for profiles that still have no avatar."""
    set_ok = 0
    skipped_has = 0
    skipped_no_photo = 0
    failed = 0
    for guest_id, photo_url in photos_by_guest.items():
        existing = users.get(venue_id, guest_id) or {}
        if str(existing.get("last_face_b64") or "").strip():
            skipped_has += 1
            continue
        if not photo_url:
            skipped_no_photo += 1
            continue
        if dry_run:
            set_ok += 1
            continue
        raw = _download_photo(photo_url)
        if not raw:
            failed += 1
            continue
        thumb = _thumb_from_photo(raw)
        if not thumb:
            failed += 1
            continue
        if users.set_last_face(venue_id, guest_id, thumb, quality=1.0):
            set_ok += 1
        else:
            # Race: another process wrote a face, or thumb rejected as oversized.
            skipped_has += 1
    return {
        "faces_set": set_ok,
        "faces_skipped_has": skipped_has,
        "faces_skipped_no_photo": skipped_no_photo,
        "faces_failed": failed,
    }


def ensure_horeca_venues(tenants: TenantRegistry, *, dry_run: bool) -> list[dict[str, str]]:
    ensured: list[dict[str, str]] = []
    for target in horeca_sync_targets():
        if dry_run:
            LOG.info(
                "dry-run ensure venue %s (%s) product_line=%s telegram=empty",
                target["venue_id"],
                target["name"],
                PRODUCT_HORECA,
            )
        else:
            from app.venue_segments import VISION_CUTOVER_VENUES, VISION_SJ_TEST

            row = tenants.upsert_venue(
                venue_id=target["venue_id"],
                name=target["name"],
                telegram_bot_token="",
                telegram_chat_id="",
                active=True,
                product_line=PRODUCT_HORECA,
                vision_backend=(
                    VISION_SJ_TEST
                    if target["venue_id"] in VISION_CUTOVER_VENUES
                    else None
                ),
                hostai_slug=target.get("vm_slug") or target["venue_id"],
            )
            LOG.info(
                "ensured venue %s product_line=%s telegram_set=%s",
                row["venue_id"],
                row.get("product_line"),
                bool(str(row.get("telegram_bot_token") or "").strip()),
            )
        ensured.append(target)
    return ensured


def _fetch_arrivals(
    engine: Any,
    *,
    vm_slug: str,
    since: datetime,
    limit: int,
) -> list[dict[str, Any]]:
    from sqlalchemy import text

    if vm_slug in RETIRED_VM_SLUGS:
        LOG.warning("refusing retired slug %s", vm_slug)
        return []
    # Columns mirror VM db.models.GuestArrival — no camera_id/device_id there.
    sql = """
        SELECT g.id, g.guest_id, g.arrived_at, g.photo_url, g.source_kind,
               COALESCE(g.name, '') AS name,
               COALESCE(g.comment, '') AS comment,
               COALESCE(g.classification, '') AS classification,
               COALESCE(g.tracking_key, '') AS tracking_key,
               COALESCE(g.external_event_id, '') AS external_event_id
        FROM guest_arrivals g
        JOIN venues v ON v.id = g.venue_id
        WHERE v.slug = :slug
          AND g.arrived_at >= :since
          AND g.guest_id IS NOT NULL
          AND g.guest_id <> ''
          AND g.guest_id NOT LIKE 'unregistered:%%'
          AND g.guest_id NOT LIKE 'merge-ask:%%'
          AND COALESCE(g.source_kind, '') <> 'merge_review'
        ORDER BY g.arrived_at ASC
    """
    if limit > 0:
        sql += " LIMIT :lim"
    params: dict[str, Any] = {"slug": vm_slug, "since": since}
    if limit > 0:
        params["lim"] = limit
    with engine.connect() as conn:
        rows = conn.execute(text(sql), params).mappings().all()
    return [dict(r) for r in rows]


def _fetch_label_rows(engine: Any, *, vm_slug: str) -> list[dict[str, Any]]:
    """Every arrival that carries a name or comment, oldest first."""
    from sqlalchemy import text

    if vm_slug in RETIRED_VM_SLUGS:
        LOG.warning("refusing retired slug %s", vm_slug)
        return []
    sql = text(
        """
        SELECT g.guest_id, g.arrived_at,
               COALESCE(g.name, '') AS name,
               COALESCE(g.comment, '') AS comment,
               COALESCE(g.source_kind, '') AS source_kind
        FROM guest_arrivals g
        JOIN venues v ON v.id = g.venue_id
        WHERE v.slug = :slug
          AND g.guest_id IS NOT NULL
          AND g.guest_id <> ''
          AND g.guest_id NOT LIKE 'unregistered:%%'
          AND g.guest_id NOT LIKE 'merge-ask:%%'
          AND COALESCE(g.source_kind, '') <> 'merge_review'
          AND (COALESCE(g.name, '') <> '' OR COALESCE(g.comment, '') <> '')
        ORDER BY g.arrived_at ASC, g.id ASC
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(sql, {"slug": vm_slug}).mappings().all()
    return [dict(r) for r in rows]


def label_sync_targets() -> list[dict[str, str]]:
    """HoReCa venues plus retail venues whose alerts also land in guest_arrivals."""
    rows = horeca_sync_targets()
    seen = {row["venue_id"] for row in rows}
    for venue_id, meta in RETAIL_VENUES.items():
        if venue_id in seen:
            continue
        rows.append(
            {
                "venue_id": venue_id,
                "vm_slug": meta["vm_slug"],
                "name": meta["name"],
                "product_line": "retail",
            }
        )
    return rows


def sync_venue_arrivals(
    *,
    engine: Any,
    users: UserStore,
    venue_id: str,
    vm_slug: str,
    since: datetime,
    limit: int,
    dry_run: bool,
    faces_only: bool = False,
    skip_faces: bool = False,
) -> dict[str, int]:
    rows = _fetch_arrivals(engine, vm_slug=vm_slug, since=since, limit=limit)
    written = 0
    skipped = 0
    users_touched = 0
    # Latest photo_url per guest (rows are ASC by arrived_at).
    photos_by_guest: dict[str, str] = {}
    for row in rows:
        guest_id = str(row.get("guest_id") or "").strip()
        if not guest_id:
            continue
        photo = str(row.get("photo_url") or "").strip()
        if photo:
            photos_by_guest[guest_id] = photo
        if faces_only:
            continue
        arrival_id = int(row["id"])
        external = f"vmga:{arrival_id}"
        arrived = row.get("arrived_at")
        if isinstance(arrived, datetime):
            seen_at = arrived.timestamp()
        else:
            seen_at = float(arrived or 0) or None
        if dry_run:
            written += 1
            continue
        role = (
            "employee"
            if str(row.get("classification") or "").strip().lower() == "employee"
            else "visitor"
        )
        before = users.get(venue_id, guest_id)
        users.upsert(venue_id, guest_id, role=role)
        if before and str(before.get("role") or "") != role:
            users.set_role(venue_id, guest_id, role)
        if before is None:
            users_touched += 1
        ok = users.record_visit(
            venue_id=venue_id,
            user_id=guest_id,
            camera_id=None,
            device_id=str(row.get("tracking_key") or "") or None,
            action="match",
            similarity=None,
            external_event_id=external,
            seen_at=seen_at,
        )
        # True means created OR remapped onto a new guest_id after a HostAI merge.
        if ok:
            written += 1
        else:
            skipped += 1

    # Latest arrival label fills a blank profile field. A name already on the
    # profile stays; a later blank arrival cannot wipe it.
    label_stats = {"labels_filled": 0, "labels_kept": 0, "labels_no_profile": 0}
    if not faces_only:
        label_stats = apply_label_map(
            users,
            venue_id,
            fold_latest_labels(rows),
            dry_run=dry_run,
        )

    face_stats = {
        "faces_set": 0,
        "faces_skipped_has": 0,
        "faces_skipped_no_photo": 0,
        "faces_failed": 0,
    }
    if not skip_faces:
        face_stats = _backfill_faces(
            users=users,
            venue_id=venue_id,
            photos_by_guest=photos_by_guest,
            dry_run=dry_run,
        )
        LOG.info(
            "venue %s faces candidates=%s %s",
            venue_id,
            len(photos_by_guest),
            face_stats,
        )

    return {
        "fetched": len(rows),
        "written": written,
        "skipped_dup": skipped,
        "users_created": users_touched,
        "photo_guests": len(photos_by_guest),
        **label_stats,
        **face_stats,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    users = UserStore(
        backend=os.getenv("USER_STORE", "firestore"),
        sqlite_path=os.getenv("USER_DB_PATH", "/tmp/sj-test-vision-users.db"),
        firestore_project=os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCP_PROJECT"),
    )
    if hasattr(users, "ensure_schema"):
        users.ensure_schema()
    tenants = TenantRegistry(users)
    tenants.ensure_schema()

    targets = label_sync_targets() if args.labels_only else horeca_sync_targets()
    if args.venue:
        wanted = {normalize(v) for v in args.venue}
        targets = [t for t in targets if t["venue_id"] in wanted]
        missing = wanted - {t["venue_id"] for t in targets}
        if missing:
            raise SystemExit(f"unknown HoReCa venue_id(s): {sorted(missing)}")

    if not args.labels_only:
        ensure_horeca_venues(tenants, dry_run=args.dry_run)
    if args.ensure_venues_only:
        LOG.info("ensure-venues-only done (%s)", len(targets))
        return 0

    engine = _connect(args.database_url)
    if args.labels_only:
        LOG.info(
            "labels-only venues=%s dry_run=%s",
            [t["venue_id"] for t in targets],
            args.dry_run,
        )
        totals = {"labels_filled": 0, "labels_kept": 0, "labels_no_profile": 0}
        for target in targets:
            rows = _fetch_label_rows(engine, vm_slug=target["vm_slug"])
            stats = apply_label_map(
                users,
                target["venue_id"],
                fold_latest_labels(rows),
                dry_run=args.dry_run,
            )
            LOG.info("venue %s arrivals_with_labels=%s %s", target["venue_id"], len(rows), stats)
            for key, value in stats.items():
                totals[key] = totals.get(key, 0) + int(value)
        LOG.info("totals %s", totals)
        return 0

    since = _since_ts(args)
    LOG.info(
        "sync since=%s venues=%s dry_run=%s faces_only=%s skip_faces=%s",
        since.isoformat(),
        [t["venue_id"] for t in targets],
        args.dry_run,
        args.faces_only,
        args.skip_faces,
    )
    totals: dict[str, int] = {}
    for target in targets:
        stats = sync_venue_arrivals(
            engine=engine,
            users=users,
            venue_id=target["venue_id"],
            vm_slug=target["vm_slug"],
            since=since,
            limit=args.limit,
            dry_run=args.dry_run,
            faces_only=args.faces_only,
            skip_faces=args.skip_faces,
        )
        LOG.info("venue %s %s", target["venue_id"], stats)
        for k, v in stats.items():
            totals[k] = totals.get(k, 0) + int(v)
    LOG.info("totals %s", totals)
    return 0


def normalize(value: str) -> str:
    from app.tenants import normalize_venue_id

    return normalize_venue_id(value)


if __name__ == "__main__":
    raise SystemExit(main())
