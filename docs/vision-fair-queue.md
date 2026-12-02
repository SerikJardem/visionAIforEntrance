# Vision multi-tenant fair recognition queue

**Status:** Design for migration (implement next to current stuck-job path)  
**Goal:** Recognition stays fast; one busy venue must not freeze others for hours.

## Problem

Today some recognition jobs starve: results can surface hours late when another tenant or a long InsightFace drain monopolizes workers.

## Contract

### Ingress (Vision)

- `POST /v1/vision/captures` (name TBD) accepts capture metadata + photo reference/bytes.
- Responds quickly with `{ "job_id", "venue_id", "queued": true }` — **does not** run full recognition inline on the request thread.
- Idempotency key: `(venue_id, event_id)` or camera frame id.

### Queues

- **Per-venue FIFO** for fairness within a tenant.
- **Inter-venue scheduler:** deficit round-robin (or weighted RR) across venues with pending jobs so a hot venue cannot exhaust the worker pool.
- Bound **in-flight per venue** (e.g. 1–2) and **global** concurrency to GPU/CPU capacity.
- Optional priority lane for interactive `/ops` probes (small quota) vs camera stream.

### Workers

- Worker pool pulls the next fair job, loads embedding model, searches Qdrant (active-only), writes result, emits arrival event to Admin.
- Prefer process pool for InsightFace isolation; threads only for I/O.
- Stuck threshold: if `now - queued_at > N minutes`, mark failed/retry and alert; never silent infinite wait.

### Observability

| Metric | Use |
|--------|-----|
| `vision_queue_depth{venue}` | Backlog |
| `vision_queue_age_seconds{venue}` | Starvation |
| `vision_job_latency_seconds` | End-to-end |
| `vision_jobs_stuck` | Alert |

## Mapping to current code

| Today | Target |
|-------|--------|
| HostAI Celery / inline camera-ingest recognition | Vision enqueue + fair workers |
| sj-test-vision sync hot path (`main.py` “no queue”) | Keep sync only for tiny interactive probes; camera stream → queue |
| HostAI `continue_waiting_recognitions` batch drain | Replace with fair scheduler (no venue monopolizing the batch) |

## Deployment

- Phase 1: fair queue co-located (same host) — stops starvation without new VM.
- Phase 2: Vision on separate VM/Cloud Run for noisy-neighbor isolation; Admin Telegram/`/ops` stay responsive.

## Non-goals

- Moving merge/dedup policy into Vision workers
- Deleting HostAI historical APIs as part of queue rollout
