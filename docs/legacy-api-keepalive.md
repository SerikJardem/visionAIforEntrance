# fast-api-backend keep-alive for historical `/analytics`

**Status:** Active policy until vectors/history are unified.

## Why

`/analytics` (and related client dashboards) may still need HostAI Postgres history (`guest_arrivals`, staff-linked frames, visited roster) and HostAI HTTP APIs even after Vision/Admin split. Vector catalogs may remain split (guest-recognition Firestore vs `sj_test_vision_*`) during migration.

## Keep

| Asset | Reason |
|-------|--------|
| `fast-api-backend` API process | Historical reads for `/analytics` fallback |
| HostAI Postgres | Arrivals / deliveries / employee links history |
| HostAI sheet sync + Telegram | HoReCa ops until Admin owns them |
| Public route prefixes used by analytics | Documented below |

## Analytics fallback contract

1. Prefer unified reads from sj-test-vision / visitor-admin when the series exists there.
2. If missing (pre-cutover venue, HoReCa-only history, unmigrated vectors): **call HostAI** `http://35.244.54.180` (or internal service URL) — do not invent empty charts.
3. When a series is fully served from the unified store for all active venues, mark it in the cutover map as eligible for HostAI API retirement (**APIs last**, UI first).

## Likely HostAI dependencies for historical charts

- Venue guest arrival / face-frame listings (timestamps, classifications, photo URLs)
- Visited roster / etalon counts bridged from HostAI + Firestore
- Employee name resolution for staff-linked faces
- Any pre-sj-test-vision visit rows not yet synced by `sync_horeca_arrivals`

## Explicit non-goals

- Deleting HostAI APIs “because Vision exists”
- Forcing a single vector DB before fallback is unused
- Breaking Telegram/Sheets by ripping APIs early

## Exit criteria (when keep-alive can end)

1. All venues used by `/analytics` have visit/identity history in the unified store (or accepted archival dump).
2. No production `/analytics` query path calls HostAI.
3. Cutover map marks the remaining HostAI routes `delete-later` and a rollback window has passed.
