"""Fair multi-tenant recognition queue: interleave venues, FIFO within venue."""

from __future__ import annotations

from app.vision_fair_queue import FairRecognitionQueue


def test_fifo_within_venue() -> None:
    q = FairRecognitionQueue(max_in_flight_per_venue=1)
    q.enqueue("a", {"n": 1})
    q.enqueue("a", {"n": 2})
    first = q.claim_next()
    assert first is not None and first.payload["n"] == 1
    q.complete(first)
    second = q.claim_next()
    assert second is not None and second.payload["n"] == 2


def test_interleave_venues() -> None:
    q = FairRecognitionQueue(max_in_flight_per_venue=1, quantum=1.0)
    q.enqueue("hot", {"n": 1})
    q.enqueue("hot", {"n": 2})
    q.enqueue("hot", {"n": 3})
    q.enqueue("quiet", {"n": 10})
    seen: list[str] = []
    for _ in range(4):
        job = q.claim_next()
        assert job is not None
        seen.append(job.venue_id)
        q.complete(job)
    assert "quiet" in seen
    assert seen.count("hot") == 3


def test_idempotency() -> None:
    q = FairRecognitionQueue()
    a = q.enqueue("v", {"x": 1}, idempotency_key="evt-1")
    b = q.enqueue("v", {"x": 2}, idempotency_key="evt-1")
    assert a.job_id == b.job_id
    assert q.depth("v") == 1
