#!/usr/bin/env python3
"""Purge Vision identities that have zero active gallery vectors (no etalons).

Scans Firestore database ``sj-test-vision``:
  - users: ``sj_test_vision_users`` where venue_id matches
  - vectors: ``sj_test_vision_vectors`` where collection == hostai_{venue}_face

Users with 0 active vectors are permanently removed (profile + visits) so they
cannot be matched as legacy ghosts. Does **not** import HostAI leftovers.

Examples
--------
  python scripts/purge_no_etalon_users.py --dry-run
  python scripts/_run_purge_with_gcloud_token.py -- --execute --all-default
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.venue_segments import (  # noqa: E402
    VISION_CUTOVER_VENUES,
    canonicalize_venue_id,
    face_collection_name,
    venue_id_lookup_keys,
)

LOG = logging.getLogger("purge_no_etalon")

PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "hostai-505414")
VISION_FS_DB = os.getenv("VISION_FIRESTORE_DATABASE", "sj-test-vision")
DEFAULT_VENUES = sorted(set(VISION_CUTOVER_VENUES) | {"akula-jubanovyh"})
BATCH = 400


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--venue", action="append", default=[], help="Canonical venue slug")
    p.add_argument("--all-default", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--vision-db", default=VISION_FS_DB)
    p.add_argument("--limit", type=int, default=0)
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
    if args.all_default or not out:
        for vid in DEFAULT_VENUES:
            if vid not in out:
                out.append(vid)
    return out


def _active_vector_user_ids(vision_fs: Any, collections: list[str]) -> set[str]:
    owned: set[str] = set()
    wanted = set(collections)
    for doc in vision_fs.collection("sj_test_vision_vectors").stream():
        data = doc.to_dict() or {}
        collection = str(data.get("collection") or "")
        if collection not in wanted:
            continue
        payload = data.get("payload") or {}
        if isinstance(payload, dict) and payload.get("active") is False:
            continue
        if data.get("active") is False:
            continue
        user_id = ""
        if isinstance(payload, dict):
            user_id = str(payload.get("user_id") or payload.get("person_id") or "").strip()
        if not user_id:
            user_id = str(data.get("user_id") or "").strip()
        if user_id:
            owned.add(user_id)
    return owned


def _list_zero_users(
    vision_fs: Any, venue_id: str, with_vectors: set[str]
) -> list[tuple[str, str, Any]]:
    """Return (user_id, venue_key, doc_ref) for zero-etalon active profiles."""
    rows: list[tuple[str, str, Any]] = []
    seen: set[str] = set()
    for key in venue_id_lookup_keys(venue_id):
        for doc in (
            vision_fs.collection("sj_test_vision_users")
            .where("venue_id", "==", key)
            .stream()
        ):
            data = doc.to_dict() or {}
            uid = str(data.get("user_id") or "").strip()
            if not uid or uid in seen:
                continue
            if data.get("merged_into"):
                continue
            seen.add(uid)
            if uid in with_vectors:
                continue
            rows.append((uid, key, doc.reference))
    return rows


def _commit_batch(vision_fs: Any, refs: list[Any]) -> int:
    if not refs:
        return 0
    batch = vision_fs.batch()
    n = 0
    total = 0
    for ref in refs:
        batch.delete(ref)
        n += 1
        if n >= BATCH:
            batch.commit()
            total += n
            batch = vision_fs.batch()
            n = 0
    if n:
        batch.commit()
        total += n
    return total


def purge_venue(
    *,
    vision_fs: Any,
    venue_id: str,
    execute: bool,
    limit: int,
) -> dict[str, Any]:
    primary = face_collection_name(venue_id, "face")
    collections = [primary]
    for key in venue_id_lookup_keys(venue_id):
        for name in (f"hostai_{key}_face", f"sjtv_{key}_face"):
            if name not in collections:
                collections.append(name)

    LOG.info("venue=%s scanning vectors in %s", venue_id, collections)
    with_vectors = _active_vector_user_ids(vision_fs, collections)
    # Count all users for stats.
    all_uids: set[str] = set()
    for key in venue_id_lookup_keys(venue_id):
        for doc in (
            vision_fs.collection("sj_test_vision_users")
            .where("venue_id", "==", key)
            .stream()
        ):
            data = doc.to_dict() or {}
            uid = str(data.get("user_id") or "").strip()
            if uid and not data.get("merged_into"):
                all_uids.add(uid)
    zero_rows = _list_zero_users(vision_fs, venue_id, with_vectors)
    zero_all = len(zero_rows)
    if limit > 0:
        zero_rows = zero_rows[:limit]
    zero_ids = {uid for uid, _k, _ref in zero_rows}

    stats = {
        "venue_id": venue_id,
        "users_total": len(all_uids),
        "users_with_etalons": len(all_uids) - zero_all,
        "users_zero_etalon": zero_all,
        "purged": 0,
        "visits_removed": 0,
        "sample_user_ids": [uid[:12] for uid, _k, _ref in zero_rows[:8]],
    }
    LOG.info(
        "%s venue=%s users=%s with_etalons=%s zero=%s sample=%s",
        "dry-run" if not execute else "execute",
        venue_id,
        stats["users_total"],
        stats["users_with_etalons"],
        stats["users_zero_etalon"],
        stats["sample_user_ids"],
    )
    if not execute or not zero_rows:
        return stats

    # One pass over visits for venue keys; delete those owned by zero-etalon users.
    visit_refs: list[Any] = []
    for key in venue_id_lookup_keys(venue_id):
        for doc in (
            vision_fs.collection("sj_test_vision_visits")
            .where("venue_id", "==", key)
            .stream()
        ):
            data = doc.to_dict() or {}
            if str(data.get("user_id") or "").strip() in zero_ids:
                visit_refs.append(doc.reference)
    visits_removed = _commit_batch(vision_fs, visit_refs)
    stats["visits_removed"] = visits_removed
    LOG.info("venue=%s deleted visits=%s", venue_id, visits_removed)

    user_refs = [ref for _uid, _k, ref in zero_rows]
    # Also delete canonical underscore ids if different from scanned doc.
    for uid, key, ref in zero_rows:
        canon = vision_fs.collection("sj_test_vision_users").document(f"{venue_id}_{uid}")
        if canon.path != ref.path:
            user_refs.append(canon)
        if key != venue_id:
            alt = vision_fs.collection("sj_test_vision_users").document(f"{key}_{uid}")
            if alt.path != ref.path:
                user_refs.append(alt)
    # Deduplicate by path
    seen_paths: set[str] = set()
    unique_refs: list[Any] = []
    for ref in user_refs:
        if ref.path in seen_paths:
            continue
        seen_paths.add(ref.path)
        unique_refs.append(ref)
    purged = _commit_batch(vision_fs, unique_refs)
    stats["purged"] = len(zero_rows)
    LOG.info("venue=%s purged_users=%s docs_deleted=%s", venue_id, stats["purged"], purged)
    return stats


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    execute = bool(args.execute)
    venues = _venues(args)
    vision_fs = _fs(args.project, args.vision_db)
    LOG.info(
        "project=%s db=%s execute=%s venues=%s",
        args.project,
        args.vision_db,
        execute,
        venues,
    )
    totals = {
        "users_total": 0,
        "users_with_etalons": 0,
        "users_zero_etalon": 0,
        "purged": 0,
        "visits_removed": 0,
    }
    per_venue: list[dict[str, Any]] = []
    for venue_id in venues:
        stats = purge_venue(
            vision_fs=vision_fs,
            venue_id=venue_id,
            execute=execute,
            limit=args.limit,
        )
        per_venue.append(stats)
        for key in totals:
            totals[key] += int(stats.get(key) or 0)
    LOG.info("TOTALS %s", totals)
    for row in per_venue:
        LOG.info(
            "venue=%s total=%s etalons=%s zero=%s purged=%s visits=%s",
            row["venue_id"],
            row["users_total"],
            row["users_with_etalons"],
            row["users_zero_etalon"],
            row["purged"],
            row["visits_removed"],
        )
    if not execute:
        LOG.info("dry-run only — re-run with --execute to purge")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
