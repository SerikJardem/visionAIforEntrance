# ADR-001: Vision vs Admin/Backend vs Platform

**Status:** Accepted  
**Date:** 2026-11-17  
**Context:** Migration-first split so we stop duplicating features between `fast-api-backend` (HostAI VM) and sj-test-vision / platform, without deleting HostAI APIs until historical analytics is safe.

## Decision

Rename and subdivide HostAI into three roles:

| Role | Responsibility |
|------|----------------|
| **Vision** | Microservice: accept face captures from smart cameras or edge scripts → store → recognize against catalog/index. Multi-tenant fair queue. No Telegram UX, Sheets, or client dashboards. |
| **Admin / Backend** | Orchestration: `/ops`, merge/dedup policy, Telegram bots, platform APIs, routing client requests to/from Vision. Owns identity SoT writes. |
| **Platform** | Client surfaces: `/analytics` and (later) staff views moved off `35.244.54.180`. |

Delivery branches (product, not deploy): cloud-camera → Vision; edge miniPC → Vision; API-only tenants → Admin APIs only.

## Source of truth

1. **Authoritative catalog:** Firestore face users + embeddings (`active`).
2. **Derived index:** Qdrant — Vision reads it; Admin merge/deactivate must sync it. Never invent a third merge path inside Vision.
3. **History:** Postgres / analytics visits rewritten by Admin merge (`confirm_same_person` on HostAI HoReCa; `identity.merge_users` on retail). Until unified, **`fast-api-backend` APIs stay** for historical `/analytics` reads.

## Constraints

- Do **not** delete `fast-api-backend` or its public APIs during migration.
- Recognition must be fair: one busy venue must not starve others for hours.
- Separate VMs/services allowed later (Vision heavy; Admin lighter).

## Consequences

- Merge/Qdrant P0 fixes land in Admin callers + Vision index sync, not a new Cloud Run merge stack.
- Staff UI (`/employees`, `/departments`, `/roles`) stays on HostAI until Admin `/ops` staff slice exists; then cut over UI first, APIs last. First slice: [ops-staff-slice.md](./ops-staff-slice.md).
- See [cutover-map.md](./cutover-map.md), [vision-fair-queue.md](./vision-fair-queue.md), [legacy-api-keepalive.md](./legacy-api-keepalive.md), [qdrant-reconcile.md](./qdrant-reconcile.md).
