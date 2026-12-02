# /ops staff identity (unified retail = HoReCa)

**Status:** Live  
**Goal:** One face id for both product lines. Vision emits vectors; backend labels visitor/employee.

## Model

| Field | Owner | Notes |
|-------|--------|-------|
| `user_id` (face id) | Vision | Qdrant / Firestore identity |
| `short_key` | Vision | Derived debug key (secondary in UI when named) |
| `display_name` | Backend | Manual / Telegram / Sheet-later |
| `role` | Backend | `visitor` (default) or `employee` |
| demographics + visit ts | Vision | Recognition payload |

Recognition always starts as **visitor**. Promoting to employee is a label (`role=employee` + optional name), not a second id.

Sheet roster matching stays **backend-owned** (later). This slice uses:

- Telegram name / «Сотрудник» (retail webhook path)
- `/ops` Identity lookup → Save label (`PATCH /v1/users/{id}/profile` + `…/role`)

## API

- `GET /v1/ops/venues/{venue_id}/staff` — `role=employee` faces only  
  Shape: `{ user_id, short_key, display_name, role, etalon_count, has_face, face_url }`
- Lookup / merge / delete unchanged on Identity lookup

`FaceEmployeeLink` may still be mirrored when `set_role(employee)` runs (`face_id == user_id`) for legacy HostAI consumers; it does **not** drive the `/ops` staff list.

## UI

- Staff table: **Name** (or short_key if unnamed) · **Role** · **Etalons** · Open  
- Named rows show short_key muted underneath for debug

## Cutover

1. Unified one-id staff list (this doc).
2. Keep HostAI `/employees` APIs until Sheet/Telegram parity on Admin.
3. Then remove HostAI employees UI; APIs last (see [cutover-map.md](./cutover-map.md)).
