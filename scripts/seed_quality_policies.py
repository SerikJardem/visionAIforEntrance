#!/usr/bin/env python3
"""Seed per-venue quality_policy defaults into Firestore or SQLite.

Usage:
  .local/venv/bin/python scripts/seed_quality_policies.py --dry-run
  .local/venv/bin/python scripts/seed_quality_policies.py --force
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.face_quality import DEFAULT_VENUE_QUALITY_POLICIES
from app.store import UserStore
from app.tenants import TenantRegistry


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed venue quality_policy defaults")
    parser.add_argument("--force", action="store_true", help="Overwrite existing venue policies")
    parser.add_argument("--dry-run", action="store_true", help="Print planned changes without writing")
    args = parser.parse_args()

    users = UserStore(
        backend=os.getenv("USER_STORE", "firestore"),
        sqlite_path=os.getenv("USER_DB_PATH", "/tmp/sj-test-vision-users.db"),
        firestore_project=os.getenv("GOOGLE_CLOUD_PROJECT") or "hostai-505414",
    )
    users.ensure_schema()
    tenants = TenantRegistry(users)
    tenants.ensure_schema()

    if args.dry_run:
        plan = {}
        for vid, pol in DEFAULT_VENUE_QUALITY_POLICIES.items():
            existing = tenants.get_venue(vid)
            plan[vid] = {
                "exists": existing is not None,
                "current": (existing or {}).get("quality_policy") or {},
                "target": pol,
            }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    result = tenants.seed_default_quality_policies(force=args.force)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
