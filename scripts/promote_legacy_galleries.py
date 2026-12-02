#!/usr/bin/env python3
"""Promote sjtv_* + hostai-* import ids into canonical hostai_{venue}_face UUIDs.

Rewrites Firestore ``sj_test_vision_vectors``, which Vision searches directly, so
the cleaned gallery is live as soon as the script finishes.
``POST /internal/promote-galleries`` does the same from inside the service.

Examples
--------
  python scripts/promote_legacy_galleries.py --dry-run --all-default
  python scripts/_run_promote_with_gcloud_token.py -- --execute --all-default
  python scripts/promote_legacy_galleries.py --venue akula-jubanovyh --execute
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

from app.gallery_migrate import promote_venue_galleries  # noqa: E402
from app.venue_segments import (  # noqa: E402
    VISION_CUTOVER_VENUES,
    canonicalize_venue_id,
)

LOG = logging.getLogger("promote_galleries")

PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "hostai-505414")
VISION_FS_DB = os.getenv("VISION_FIRESTORE_DATABASE", "sj-test-vision")
DEFAULT_VENUES = sorted(set(VISION_CUTOVER_VENUES) | {"akula-jubanovyh"})
MAX_ASSOC = int(os.getenv("MAX_ASSOCIATIONS_PER_USER", "12"))


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--venue", action="append", default=[], help="Canonical venue slug")
    p.add_argument("--all-default", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--vision-db", default=VISION_FS_DB)
    p.add_argument("--max-associations", type=int, default=MAX_ASSOC)
    return p.parse_args()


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


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    if not args.execute and not args.dry_run:
        LOG.error("pass --dry-run or --execute")
        return 2
    from google.cloud import firestore

    vision_fs = firestore.Client(project=args.project, database=args.vision_db)
    dry_run = not args.execute
    rows: list[dict[str, Any]] = []
    for venue_id in _venues(args):
        rows.append(
            promote_venue_galleries(
                vision_fs,
                venue_id=venue_id,
                max_associations=int(args.max_associations),
                dry_run=dry_run,
            )
        )
    for row in rows:
        LOG.info(
            "venue=%s scanned=%s users=%s kept=%s written=%s deleted=%s",
            row["venue_id"],
            row["scanned"],
            row["users"],
            row["kept"],
            row["written"],
            row["deleted"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
