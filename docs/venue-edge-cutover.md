# Venue-by-venue edge cutover (Vision / Admin)

**Status (live check 2026-11-18 UTC):** **One recognition pipeline.** Admin `forward_capture` forwards **every successfully mapped venue** to `hostai-face-ingest` (no new `captures/` / guest-recognition dual-write). Physical edge→face-ingest remains confirmed for **NG 7 Hills** (+ retail **Akula**). Other HoReCa edges may still POST `hostai-camera-ingest`; Admin is a thin ingress → Vision. `VISION_CUTOVER_VENUES` covers all HoReCa slugs; device ids registered on Vision `/ops` (incl. **NG Markova**). On-box URL flip remains the long-term producer cutover.

Logical names (physical hostnames unchanged this pass):

| Role | Logical | Physical today |
|------|---------|----------------|
| Vision | `hostai-vision` | Cloud Run `sj-test-vision` |
| Admin | `hostai-admin` | GCE `fast-api-backend` |

`vision_backend` accepts `sj-test-vision`, `vision`, or `hostai-vision` (all normalize to Vision).

## Goal

Recognize on Vision for all venues. Keep HoReCa Telegram on Admin (`guest_arrival_runtime`: open-shift audience, employee classify, same bot). Do **not** point HoReCa Telegram webhooks at Vision.

**Ingress paths (same recognition):**

| Producer | Path |
|----------|------|
| Edge → face-ingest (NG 7 Hills, Akula, on-box flips) | `hostai-face-ingest` → Vision |
| Edge → camera-ingest (Estet, Shishka, NG Markova, …) | Admin `forward_capture` → `hostai-face-ingest` → Vision |

No new `captures/` enqueue. Face-ingest failure: log + fail (retry upstream); do not dual-write legacy.

## Cutover venues (`VISION_CUTOVER_VENUES` = all HoReCa)

| Field | NG 7 Hills | Estet | Shishka Premium | NG Markova | Metropole / Jeltoqsan |
|-------|------------|-------|-----------------|------------|------------------------|
| Canonical `venue_id` | `ng-7hills` | `hookahplace-estet-2` | `shishka-markova` | `ng-markova` | `hookahplace-metropole` / `negorchit-jeltoqsan` |
| Edge legacy ids | `ng7hills`, `ng_7hills` | — | — | — | — |
| Device id (edge) | `ng-7hills-domophone` | UUID/MAC / `*-domophone` | UUID / `shisha_markova` | `31501CCPSF27F8D` / `ng-markova-street` | (when mapped) |
| `product_line` | `horeca` | `horeca` | `horeca` | `horeca` | `horeca` |
| `vision_backend` | `sj-test-vision` | same | same | same | same |

### Edge / Admin endpoints

Prefer the face-ingest gateway when the edge can be flipped:

```text
POST https://hostai-face-ingest-91739urc.an.gateway.dev/api/v1/face-ingest
```

Direct Cloud Run equivalent:

```text
POST https://sj-test-vision-rcngn7e2aa-el.a.run.app/api/v1/face-ingest
```

Also accepted: `POST /v1/ingest` / `/v1/ingest/multipart` with JSON/multipart body.

**Do not use** `POST /v1/camera/alarm` for recognition — it only ACKs (`use_face_ingest_only`).

Camera-ingest remains valid as **thin ingress only** (Admin maps camera → forwards to face-ingest):

```text
POST https://hostai-camera-ingest-…/api/v1/camera-ingest  → Admin forward → face-ingest
```

### Edge JSON body (rtsp_zone_face)

```json
{
  "venue_id": "hookahplace-estet-2",
  "camera_id": "cam_201",
  "device_id": "hookahplace-estet-2-domophone",
  "alarmId": "<track_id>",
  "id": "<track_id>",
  "filename": "<file>.jpg",
  "crop_type": "face",
  "image_base64": "<jpeg b64>",
  "external_event_id": "<track_id>",
  "metadata": {}
}
```

`venue_id=ng7hills` is accepted and canonicalized to `ng-7hills` after the alias deploy.

## Telegram preservation

```text
edge → Vision (hostai-vision / sj-test-vision) recognize
     → (horeca + vision_backend=sj-test-vision|vision|hostai-vision)
     → match/create:
          upload JPEG to gs://…/sjtv-bridge/{venue}/{camera}/in/…
          POST http://35.244.54.180/guest-arrivals/{slug}  (kind=guest_arrival)
     → quality reject (photo+caption, 120s/camera):
          upload reject JPEG to gs://…/sjtv-bridge/{venue}/{camera}/in/lq-…
          POST http://35.244.54.180/guest-arrivals/{slug}
               kind=guest_text_alert  text="Посетитель [низкое качество]"
               photo_url=gs://…  (Admin open-shift staff via venue bot sendPhoto)
          Header: X-Arrival-Secret: <ARRIVAL_WEBHOOK_SECRET>
     → Admin Celery process_guest_arrival → guest_arrival_runtime Telegram
```

**Single alert:** bridge uploads under `sjtv-bridge/` (not `captures/`). Eventarc on
`hostai-505414-guest-captures-europe-west4` still sees the object, but
`hostai-guest-recognition` rejects non-`captures/` paths (`invalid capture object
path`) and does **not** post a second `guest_arrival`. Do not point the bridge
back at `captures/` — that re-opens the double-Telegram path.

**Fast webhook:** HostAI `/guest-arrivals/{slug}` only authenticates, enqueues
Celery, and returns `202`. Telegram runs on `hostai-worker`. Vision queues the
bridge off-thread (`telegram=queued`) so ingest «Отправка» is not blocked on
HostAI.

Retail visitor cards / Vision Telegram webhooks stay **off** for HoReCa.

### Edge cutover commands (physical box)

On each cutover edge, point recognition POST at face-ingest (not camera-ingest):

```bash
# Example env / config key names vary by forwarder; use the live face URL:
FACE_INGEST_URL=https://hostai-face-ingest-91739urc.an.gateway.dev/api/v1/face-ingest
# Ensure device_id matches Vision /ops camera map, e.g.:
#   hookahplace-estet-2-domophone → hookahplace-estet-2
#   shishka-markova-domophone → shishka-markova
#   ng-7hills-domophone → ng-7hills
```

If SSH to the edge is unavailable from this environment, register cameras +
`vision_backend` on Vision first, then apply the URL change on-device.

## /ops checklist (per cutover venue)

1. Venue row: `product_line=horeca`, `vision_backend=sj-test-vision` (or `vision` / `hostai-vision`), empty Vision bot token.
2. Map `device_id` → canonical slug under cameras (see table; optional if payload always carries `venue_id`).
3. Confirm Admin VM still has the venue bot token + open-shift staff (unchanged).
4. Edge may stay on `hostai-camera-ingest` (Admin forwards) or flip to `hostai-face-ingest`.
5. Deploy Vision with bridge env (see below).
6. Watch `/ops/main/{venue_id}` recent events + Admin Telegram chat.

## Cloud Run env (bridge)

| Env | Value |
|-----|-------|
| `HOSTAI_ARRIVAL_BRIDGE` | `true` |
| `HOSTAI_ARRIVAL_WEBHOOK_URL` | `http://35.244.54.180/guest-arrivals` |
| `HOSTAI_GUEST_CAPTURE_BUCKET` | `hostai-505414-guest-captures-europe-west4` |
| `HOSTAI_GUEST_CAPTURE_PREFIX` | `sjtv-bridge` (default; never `captures`) |
| `HOSTAI_ARRIVAL_WEBHOOK_SECRET` | same as VM `ARRIVAL_WEBHOOK_SECRET` (Secret Manager) |

Cloud Run SA needs `storage.objects.create` on the guest-capture bucket.

## Pointing edges

Prefer face-ingest on each edge box when reachable. Camera-ingest edges still recognize on Vision via Admin forward. Device map constants live in `app/venue_segments.py` (`CUTOVER_DEVICE_IDS`).

## Gallery import (Estet / Shishka)

Before edge flip, import HostAI 512-d templates + avatars into Vision:

```bash
cd sj-test-vision
export HOSTAI_FIRESTORE_DATABASE=guest-recognition-ew4
python scripts/import_hostai_512d_faces.py --venue hookahplace-estet-2 --venue shishka-markova --dry-run
python scripts/import_hostai_512d_faces.py --venue hookahplace-estet-2 --venue shishka-markova
python scripts/sync_horeca_arrivals.py --venue hookahplace-estet-2 --venue shishka-markova --faces-only
bash scripts/deploy_cloudrun.sh   # Qdrant restores hostai_* from Firestore
```

NG 7 Hills gallery import remains optional (cold-start OK).

## Identity APIs (one core)

```text
POST /v1/venues/{venue_id}/faces/merge
POST|DELETE /v1/venues/{venue_id}/faces/{user_id}
GET/POST /v1/ops/venues/{venue_id}/review-pairs
POST /v1/ops/venues/{venue_id}/scan-duplicates
```

`/v1/ops/.../users/merge` and `/v1/ops/.../users/{id}/delete` remain thin aliases.

**Duplicates for cutover venues live only on Vision `/ops`.** Do **not** call Admin `confirm_same_person` / `POST …/face-merges` / `sjdebug/merge` for Vision-owned IDs (`ng-7hills`, `hookahplace-estet-2`, `shishka-markova`, `akula-jubanovyh`) — those Admin routes return HTTP 409 after the gallery-cutover guard.

### Legacy recognition short-circuit (Admin + guest-recognition)

| Path | Cutover behavior |
|------|------------------|
| `camera_ingest_mapping.forward_capture` | **All mapped venues** → `hostai-face-ingest` only (no `captures/` dual-write) |
| `local_recognition.recognize_jpeg_bytes` / waiting jobs | Skip gallery upsert for Vision-owned slugs |
| Cloud Run `hostai-guest-recognition` | Skip `pipeline.process` for Vision-owned slugs (leftover `captures/` Eventarc) |
| Admin merge / sjdebug merge | 409 → use Vision `/ops` |

Purge zero-etalon Vision profiles: `python scripts/_run_purge_with_gcloud_token.py -- --execute --all-default` (dry-run without `--execute`).

## Observed pre-fix gap (NG 7 Hills)

- Live Qdrant traffic used collection `sjtv_ng7hills_face` (legacy edge id).
- Registry venue `ng-7hills` had empty `/ops` recent-events.
- No HostAI arrival fan-out → Telegram silent for Vision-recognized faces.
- Fix: alias + `vision_backend` cutover + HostAI arrival bridge (this doc).
