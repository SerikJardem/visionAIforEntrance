# HostAI → Vision / Admin / Platform cutover map

**Status:** Living document  
**Rule:** Move features once; keep Admin (`hostai-admin` / GCE `fast-api-backend`) APIs until historical `/analytics` no longer needs them.

Logical names (physical rename later):

| Role | Logical | Physical today |
|------|---------|----------------|
| Vision | `hostai-vision` | Cloud Run `sj-test-vision` |
| Admin | `hostai-admin` | GCE `fast-api-backend` |

Legend:

| Tag | Meaning |
|-----|---------|
| `vision` | Move to Vision microservice (`hostai-vision`) |
| `admin` | Move to Admin/Backend (`/ops`, bots, orchestration) |
| `platform` | Move to `/analytics` (or platform staff UI) |
| `keep-historical` | Leave on Admin as read API for history |
| `delete-later` | Remove UI/route only after cutover + parity |

## UI pages on `35.244.54.180` (Admin)

| Path | Fate | Notes |
|------|------|-------|
| `/employees` | `admin` then `delete-later` | `/ops` staff = one face id + `role=employee` (see [ops-staff-slice.md](./ops-staff-slice.md)); Sheet labeling stays backend-owned |
| `/departments` | `admin` then `delete-later` | After employees; no copy until ops staff model exists |
| `/roles` | `admin` then `delete-later` | Same as departments |
| `/levels`, `/schedule`, `/checklists`, `/knowledge` | `admin` (later) | Stay on Admin until Telegram/Sheets leave |
| `/on-duty` | `admin` (later) | Tied to attendance + Telegram |
| `/faces`, `/sjdebug` | `admin` | Ops identity / merge tools |
| `/posetili` / visited roster | `platform` or `admin` | Prefer `/analytics` or `/ops` visited |
| Owner dashboards already on visitor-admin | `platform` | Keep; wire historical fallback |

## API groups (Admin FastAPI)

| Area | Fate | Notes |
|------|------|-------|
| Guest capture ingest / recognition worker hot path | `vision` | All mapped venues: Admin `forward_capture` → face-ingest only (no new `captures/`); gallery skip on leftovers |
| `POST …/sjdebug/merge`, face-merges, duplicate-merges | `vision` (cutover) / `admin` (legacy) | Cutover + Akula: **Vision** `/ops` `scan_duplicate_pairs` / `review-pairs` / `faces/merge`. Admin `confirm_same_person` returns 409 for those slugs |
| `DELETE …/sjdebug/users/{id}` | `admin` | Catalog delete → `POST\|DELETE /v1/venues/{id}/faces/{user_id}` |
| Telegram poll / staff bot | `admin` | Stays on Admin until Admin owns bots |
| Sheet sync / timesheet | `admin` (later) | Upstream SoT for roster until rewritten |
| Guest arrivals list / face frames / visited | `keep-historical` → `platform` | `/analytics` may call these until visits unified |
| Employees / placements / departments / roles CRUD | `keep-historical` + `admin` | UI moves first; APIs remain for Sheets/Telegram |
| Analytics export hooks | `platform` | Prefer Vision analytics APIs where present |

## Vision (`hostai-vision` / `sj-test-vision`)

| Surface | Fate |
|---------|------|
| Capture / recognize Cloud Run | **Vision** |
| `/ops` Admin HTML | **Admin** UI nucleus |
| `/v1/venues/…/faces/merge` + `/faces/{user_id}` delete | Single identity API for Telegram, `/ops`, `/admin` |
| `/v1/analytics/*` | **Platform** |

## Venue-by-venue edge cutover

See [venue-edge-cutover.md](./venue-edge-cutover.md). **One recognition pipeline:** `hostai-camera-ingest` is a thin ingress — Admin `forward_capture` POSTs every successfully mapped venue to `hostai-face-ingest` (same path as NG 7 Hills / Akula edge→face-ingest). No new `captures/` dual-write; face-ingest failure logs and fails (no legacy fallback). `VISION_CUTOVER_VENUES` = all HoReCa slugs; gallery skip covers those + Akula. Telegram bridge + Postgres arrivals stay on Admin. On-box URL flip to face-ingest remains the long-term producer cutover.

## Explicit non-deletes (now)

- Do **not** delete Admin (`fast-api-backend`) containers, routers, or Postgres.
- Do **not** merge all product data into one Postgres (faces stay Firestore+Qdrant).
- Do **not** move HoReCa Telegram/Sheet onto Vision.
- Do **not** remove Admin `/employees` until `/ops` staff list is live and linked.
- Do **not** drop Admin visit/arrival read APIs until `/analytics` historical fallback is unused.
