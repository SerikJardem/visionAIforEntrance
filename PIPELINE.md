# Vision (`hostai-vision`) production pipeline

Single Cloud Run service (physical name `sj-test-vision`; logical **Vision** / `hostai-vision`). No lab/prod split. The venue operations database stays on **HostAI Core** (GCE `fast-api-backend`).

- Service: `sj-test-vision` (alias docs: `hostai-vision`)
- Region: `asia-south1` · Project: `hostai-505414`
- URL: `https://sj-test-vision-rcngn7e2aa-el.a.run.app`
- **Admin** (HostAI product console: venues, cameras, duplicates): `https://hostai.kz/admin`, sign-in required (`app/admin_auth.py`). Old `/ops` addresses redirect here.
- **Analytics** (venue owner dashboard, production): `https://hostai.kz/analytics`. Demo: `https://hostai.kz/demoanalytics`.
- Names are fixed: “Admin” means only the product console. The VM backend is “HostAI Core”. Full documentation: `../product-docs/` (see “Documentation” below).
- Tenant login ledger: Google Sheet “Tenant Management” tab `owners` (bot `google-sheet-api@hostai-505414.iam.gserviceaccount.com`); fallback secret `hostai-admin-owners-json`
- Product lines: **retail** (Akula — Telegram on Vision) vs **HoReCa** (Estet / NG 7hills / Shishka — Sheet + Telegram on HostAI Core). See `.cursor/rules/tenant-segments.mdc`.
- Venue-by-venue Vision cutover: [docs/venue-edge-cutover.md](docs/venue-edge-cutover.md) — NG 7 Hills, Estet, Shishka → face-ingest here; Telegram via the HostAI Core guest-arrival bridge. `vision_backend` accepts `sj-test-vision` / `vision` / `hostai-vision`.
- Upload: `/ui`
- Camera addresses: gateways `hostai-face-ingest` and `hostai-camera-ingest` both go straight to Vision (`/api/v1/face-ingest`, `/api/v1/camera-ingest`). Nothing is forwarded through HostAI Admin.
- Analytics sync: `scripts/sync_horeca_arrivals.py` (visits only; never steals HoReCa webhooks).

## What runs

| Container | Role |
|---|---|
| `api` | Python app on port 8080. InsightFace `buffalo_l` + `FACE_ENHANCE`. The only container. |

`minScale=1`, `maxScale=8`. Faces are stored and searched in Firestore database `sj-test-vision` (vector search on `sj_test_vision_vectors`), so every instance sees the same gallery and loads nothing at start. A new instance takes camera frames only after `/startup` reports the face model is loaded. Each venue's faces carry the collection name `hostai_{venue_id}_face`; legacy `sjtv_*` names are still read as a fallback.

Canonical identity APIs (Telegram and the Admin console):
- Merge: `POST /v1/venues/{venue_id}/faces/merge`
- Delete: `POST` or `DELETE /v1/venues/{venue_id}/faces/{user_id}` (ops `/users/.../delete` is an alias)

Import HostAI 512-d templates (+ avatars): `python scripts/import_hostai_512d_faces.py --venue hookahplace-estet-2 --venue shishka-markova` (7hills optional).

## Request path

1. Photo via `/ui`, `POST /v1/ingest*`, or face-ingest gateway (`device_id` → venue via the Admin camera map).
2. Optional enhance when short side &lt; 480 px.
3. `buffalo_l` 512-d face vector. No face → drop.
4. Enrollment quality gate (create only): reject side profiles / blur / tiny faces when `|yaw|>35°`, `|pitch|>30°`, `|roll|>25°`, `det_score<0.55`, sharpness&lt;45, or face min-side&lt;80px (`action=reject_quality`, no Telegram). Known matches still notify; new gallery associates also require the gate.
5. Cosine search in that venue’s collection; match if score ≥ `FACE_MATCH_THRESHOLD` (0.40).
6. Telegram card via **that venue’s** bot token + chat_id: `🔑 short_key / date`, buttons ➕ Имя / 💬 Коммент / Сотрудник.
7. Webhook: `POST /v1/telegram/webhook/{venue_id}` (set by Admin → Launch).
8. Manager menu in the venue chat: `/menu` — Сводка (today/yesterday/7d uniques), Дубли (instant FIFO pop of prepared pairs; collage Same/Different), `/merge a b`, `/split key`, Алерты (`all`/`guests`/`off`), `/rescan` (manual heavy scan).
9. Nightly offline job: Cloud Scheduler `sj-test-vision-scan-duplicates` at `0 6 * * *` `Asia/Almaty` → `POST /internal/scan-duplicates` (header `X-Internal-Job-Secret`). Runs `scan_duplicate_pairs` per active venue (auto-merge ≥`FACE_MERGE_AUTO_THRESHOLD` 0.70, enqueue review from `FACE_MERGE_REVIEW_MIN` 0.39), stores `last_duplicate_scan_at`. Live guest alerts stay on the hot path and are not blocked by Дубли. On-demand: Admin **Scan duplicates** or `POST /v1/admin/venues/{id}/scan-duplicates`. This is the only duplicate queue; HostAI Core's nightly duplicate job was removed on 2026-11-21.

Employee alerts follow venue `employee_alert_mode` (Telegram Алерты), default `all`.

Queue order for Дубли is FIFO (`created_at` ascending). Optional toggle: env `REVIEW_QUEUE_ORDER=lifo` (or `score`).

## Firestore

| Collection | Contents |
|---|---|
| `sj_test_vision_venues` | Tenant: `product_line` (`retail`\|`horeca`), telegram bot/chat (retail only), webhook secret, `last_duplicate_scan_at`. |
| `sj_test_vision_review_pairs` | Pending Same/Different pairs for manager review (FIFO). |
| `sj_test_vision_cameras` | `device_id` → `venue_id`. |
| `sj_test_vision_users` | Profile: name, comment, role, short_key. |
| `sj_test_vision_visits` | Accepted events. |
| `sj_test_vision_prompts` | Open Telegram prompts. |
| `sj_test_vision_vectors` | Face vectors. Searched directly (Firestore nearest-neighbour, cosine). |

## Deploy

```bash
cd sj-test-vision
bash scripts/deploy_cloudrun.sh
# optional: retarget face-ingest if URL changed
bash scripts/deploy_face_ingest_gateway.sh
```

Then open `/admin`, add venue (bot token + chat_id), map device_id, Launch webhook.

Manifest: `cloudrun-service.yaml`. Do not commit bot tokens.

## Documentation

The product documentation lives in `../product-docs/` and is published to the
Google Drive folder “Technical Documents”: the Google Doc “Tech docs” (full
text) and the Google Sheet “Technical docs” (reference tables). One version
number covers both.

**Update it in the same piece of work as any big change** — a new or renamed
service, address, gateway or data store; a change to the arrival flow, to
sign-in or keys, to deploy/rollback steps or to a scheduled job; a settled
decision. Raise the version, add a change-log row, then run
`.venv/bin/python ../product-docs/publish.py`. The full rule is in
`../AGENTS.md`.
