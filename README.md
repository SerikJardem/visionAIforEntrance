# sj-test-vision

Near-realtime multi-tenant re-ID pipeline (Cloud Run, `hostai-505414`).

> **Documentation.** How the whole product works (Vision, Admin, Analytics, HostAI Core) is in
> [`../product-docs/`](../product-docs/00-start-here.md), published to Google Drive as
> “Tech docs” (Google Doc) and “Technical docs” (Google Sheet). When a change here alters the architecture, an address,
> sign-in, deploy steps or a scheduled job, update those files, raise the version and run
> `.venv/bin/python ../product-docs/publish.py`. See [`../AGENTS.md`](../AGENTS.md).

## Camera alarm destination (AWS API Gateway replacement)

### Hikvision Alarm Server — use HTTP (not HTTPS)

That `ResponseStatus` / `Invalid Operation` / 403 comes from the **camera**, not Cloud Run.
Many Hikvision firmwares reject HTTPS Alarm Host. Use the HTTP load balancer IP:

| Field | Value |
|---|---|
| Destination IP or Host Name | `34.8.153.217` |
| URL | `/v1/camera/alarm` |
| Protocol Type | **HTTP** |
| Port No. | `80` |

Probe ACK is Hikvision XML: `statusCode=1` / `OK`.

### HTTPS Cloud Run (Imou / modern clients)

```
https://sj-test-vision-rcngn7e2aa-el.a.run.app/v1/camera/alarm
```

Aliases: `/detection`, `/sj-tests`

Same camera parsing as AWS `sj-tests` Lambda: JSON/multipart/XML/raw image → DHAV unwrap → Imou `getAlarmMessage` fallback → face search. A matched or new guest is posted to Telegram as a visitor card. Name and comment replies come back through `POST /v1/telegram/webhook` and are stored on the user. The HostAI camera-ingest gateway is not modified. `POST /api/v1/camera-ingest` on this service accepts the same JSON photo.

## Features

- Per-venue collections `sjtv_{venue}_{face|body|full}`
- `user_id` + role `guest` | `employee` (SQLite; optional Firestore)
- Pose-aware association: index only if pose Δ ≥ `MIN_POSE_DELTA_DEG` (25°) and count < `MAX_ASSOCIATIONS_PER_USER` (12)
- Telegram visitor card after a face is recognized (skip employees unless `NOTIFY_EMPLOYEES=true`). The card shows the saved name and comment. **+ Имя** and **Коммент** ask for a reply, and that reply is written onto the user row. The next match shows the same name and comment.
- Unique visitors: `GET /v1/analytics/visitors?venue_id=...`
- InsightFace `buffalo_l` baked into the image (no cold model download)

## Lab

Open `/ui` on the service. Drop a photo to embed and store the face. Use **+ Имя** and **Коммент** to save a name and comment on that person. The next similar photo is matched against the stored faces and returned with the same name and comment.

## Ingest

```bash
curl -X POST "$URL/v1/ingest/multipart" \
  -F venue_id=venue_demo \
  -F camera_id=cam1 \
  -F crop_type=face \
  -F image=@face.jpg
```

Mark employee:

```bash
curl -X PATCH "$URL/v1/users/<user_id>/role?venue_id=venue_demo" \
  -H 'Content-Type: application/json' \
  -d '{"role":"employee"}'
```

## Deploy

```bash
export TELEGRAM_BOT_TOKEN=...
export TELEGRAM_CHAT_ID=...
bash scripts/deploy_cloudrun.sh
```

## Local

```bash
docker compose up --build
```
