#!/usr/bin/env python3
"""Make every stored face searchable.

Vision searches the ``embedding`` field of ``sj_test_vision_vectors``. A document
that has only the plain ``vector`` list (written before the search moved to
Firestore, or by an old tool) is invisible to search until it gets one.

Adds ``embedding`` where it is missing and touches nothing else, so it is safe
to run while the service is taking traffic, and safe to run again.

  python scripts/backfill_vector_embeddings.py             # report only
  python scripts/backfill_vector_embeddings.py --execute
"""

from __future__ import annotations

import argparse
from typing import Any

COLLECTION = "sj_test_vision_vectors"
BATCH = 100


def backfill(db: Any, *, execute: bool) -> dict[str, int]:
    from google.api_core.exceptions import NotFound
    from google.cloud.firestore_v1.vector import Vector

    stats = {"docs": 0, "already": 0, "missing": 0, "no_vector": 0, "written": 0, "gone": 0}
    pending: list[tuple[Any, Vector]] = []

    def flush() -> None:
        if not pending:
            return
        batch = db.batch()
        for ref, embedding in pending:
            batch.update(ref, {"embedding": embedding})
        try:
            batch.commit()
            stats["written"] += len(pending)
        except NotFound:
            # The service deleted one of these faces meanwhile; write the rest singly.
            for ref, embedding in pending:
                try:
                    ref.update({"embedding": embedding})
                    stats["written"] += 1
                except NotFound:
                    stats["gone"] += 1
        pending.clear()

    for doc in db.collection(COLLECTION).stream():
        data = doc.to_dict() or {}
        stats["docs"] += 1
        if data.get("embedding") is not None:
            stats["already"] += 1
            continue
        vector = data.get("vector") or []
        if not vector:
            stats["no_vector"] += 1
            continue
        stats["missing"] += 1
        if execute:
            pending.append((doc.reference, Vector([float(v) for v in vector])))
            if len(pending) >= BATCH:
                flush()
    flush()
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--project", default="hostai-505414")
    parser.add_argument("--database", default="sj-test-vision")
    parser.add_argument("--execute", action="store_true", help="write; default is report only")
    args = parser.parse_args()

    from google.cloud import firestore

    db = firestore.Client(project=args.project, database=args.database)
    print(backfill(db, execute=args.execute))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
