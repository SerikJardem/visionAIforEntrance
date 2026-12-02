"""Multi-tenant fair recognition queue (Vision).

FIFO within each venue; deficit round-robin across venues so one busy tenant
cannot starve others. Ingress should enqueue and return; workers call
``FairRecognitionQueue.claim_next``.

This module is intentionally dependency-light so HostAI or Cloud Run Vision
can adopt it without pulling Celery.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterator, List, Optional


@dataclass(frozen=True, slots=True)
class VisionJob:
    job_id: str
    venue_id: str
    payload: dict[str, Any]
    queued_at: float
    attempts: int = 0


@dataclass
class _VenueBucket:
    jobs: Deque[VisionJob] = field(default_factory=deque)
    deficit: float = 0.0
    in_flight: int = 0


class FairRecognitionQueue:
    """In-memory fair queue; swap buckets for Redis later without changing claim API."""

    def __init__(
        self,
        *,
        quantum: float = 1.0,
        max_in_flight_per_venue: int = 1,
        stuck_after_seconds: float = 900.0,
    ) -> None:
        self._quantum = max(0.1, float(quantum))
        self._max_in_flight = max(1, int(max_in_flight_per_venue))
        self._stuck_after = max(60.0, float(stuck_after_seconds))
        self._lock = threading.RLock()
        self._venues: Dict[str, _VenueBucket] = {}
        self._order: Deque[str] = deque()
        self._by_id: Dict[str, VisionJob] = {}

    def enqueue(
        self,
        venue_id: str,
        payload: dict[str, Any],
        *,
        job_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> VisionJob:
        venue = str(venue_id or "").strip()
        if not venue:
            raise ValueError("venue_id is required")
        with self._lock:
            if idempotency_key:
                existing = self._by_id.get(f"idem:{venue}:{idempotency_key}")
                if existing is not None:
                    return existing
            jid = (job_id or uuid.uuid4().hex).strip()
            job = VisionJob(
                job_id=jid,
                venue_id=venue,
                payload=dict(payload),
                queued_at=time.time(),
            )
            bucket = self._venues.get(venue)
            if bucket is None:
                bucket = _VenueBucket()
                self._venues[venue] = bucket
                self._order.append(venue)
            bucket.jobs.append(job)
            self._by_id[jid] = job
            if idempotency_key:
                self._by_id[f"idem:{venue}:{idempotency_key}"] = job
            return job

    def claim_next(self) -> VisionJob | None:
        """Deficit round-robin across venues with pending work and free slots."""

        with self._lock:
            if not self._order:
                return None
            n = len(self._order)
            for _ in range(n):
                venue = self._order[0]
                self._order.rotate(-1)
                bucket = self._venues.get(venue)
                if bucket is None or not bucket.jobs:
                    continue
                if bucket.in_flight >= self._max_in_flight:
                    continue
                bucket.deficit += self._quantum
                if bucket.deficit < 1.0:
                    continue
                job = bucket.jobs.popleft()
                bucket.deficit -= 1.0
                bucket.in_flight += 1
                return VisionJob(
                    job_id=job.job_id,
                    venue_id=job.venue_id,
                    payload=job.payload,
                    queued_at=job.queued_at,
                    attempts=job.attempts + 1,
                )
            return None

    def complete(self, job: VisionJob) -> None:
        with self._lock:
            bucket = self._venues.get(job.venue_id)
            if bucket is not None and bucket.in_flight > 0:
                bucket.in_flight -= 1
            self._by_id.pop(job.job_id, None)

    def requeue(self, job: VisionJob) -> None:
        """Return a failed job to the front of its venue FIFO."""

        with self._lock:
            bucket = self._venues.get(job.venue_id)
            if bucket is None:
                bucket = _VenueBucket()
                self._venues[job.venue_id] = bucket
                self._order.append(job.venue_id)
            if bucket.in_flight > 0:
                bucket.in_flight -= 1
            refreshed = VisionJob(
                job_id=job.job_id,
                venue_id=job.venue_id,
                payload=job.payload,
                queued_at=job.queued_at,
                attempts=job.attempts,
            )
            bucket.jobs.appendleft(refreshed)
            self._by_id[job.job_id] = refreshed

    def depth(self, venue_id: str | None = None) -> int:
        with self._lock:
            if venue_id is None:
                return sum(len(b.jobs) for b in self._venues.values())
            bucket = self._venues.get(venue_id)
            return 0 if bucket is None else len(bucket.jobs)

    def ages_seconds(self) -> dict[str, float]:
        now = time.time()
        with self._lock:
            out: dict[str, float] = {}
            for venue, bucket in self._venues.items():
                if not bucket.jobs:
                    continue
                out[venue] = max(0.0, now - bucket.jobs[0].queued_at)
            return out

    def stuck_jobs(self, *, now: float | None = None) -> list[VisionJob]:
        ts = time.time() if now is None else now
        with self._lock:
            stuck: list[VisionJob] = []
            for bucket in self._venues.values():
                for job in bucket.jobs:
                    if ts - job.queued_at >= self._stuck_after:
                        stuck.append(job)
            return stuck

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "venues": {
                    venue: {
                        "queued": len(bucket.jobs),
                        "in_flight": bucket.in_flight,
                        "deficit": bucket.deficit,
                    }
                    for venue, bucket in self._venues.items()
                },
                "total_queued": sum(len(b.jobs) for b in self._venues.values()),
                "oldest_age_seconds": self.ages_seconds(),
            }


# Process-wide default for co-located Vision (replace with Redis-backed impl later).
default_queue = FairRecognitionQueue()
