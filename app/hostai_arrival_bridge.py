"""Forward Vision recognitions to HostAI guest-arrival Telegram runtime.

HoReCa venues keep open-shift / staff-bot UX on fast-api-backend. After a
venue's edge cutover points at sj-test-vision, we upload the face JPEG to the
shared guest-capture bucket and POST the same ``guest_arrival`` event shape
HostAI already consumes from ``hostai-guest-recognition``.

Uploads use the ``sjtv-bridge/`` prefix (not ``captures/``). Eventarc still
watches the whole guest-captures bucket, but ``hostai-guest-recognition``
rejects non-``captures/`` object paths as invalid — so it does not post a
second ``guest_arrival`` / Telegram. The bridge webhook remains the single
alert path for Vision-cutover HoReCa.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from datetime import UTC, datetime
from typing import Any

from .hikvision_event import TRACK_MAX_CHARS
from .notify import _NOTIFY_POOL

LOG = logging.getLogger("sj-test-vision.hostai_bridge")

_SAFE_SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_SAFE_TRACK = re.compile(r"^[a-z0-9][a-z0-9-]{0,110}$")
_BUCKET = re.compile(r"^[a-z0-9][a-z0-9._-]{1,61}[a-z0-9]$")

DEFAULT_ARRIVAL_URL = "http://35.244.54.180/guest-arrivals"
DEFAULT_CAPTURE_BUCKET = "hostai-505414-guest-captures-europe-west4"
# Must NOT be ``captures`` — that prefix is the HostAI edge → Eventarc →
# guest-recognition path and would duplicate Telegram for Vision bridge posts.
DEFAULT_CAPTURE_PREFIX = "sjtv-bridge"
# HostAI webhook must only ACK + enqueue. Keep this short so a wedged API cannot
# hold Vision ingest for the old 20s ceiling.
ARRIVAL_POST_TIMEOUT_SEC = float(os.getenv("HOSTAI_ARRIVAL_POST_TIMEOUT", "4"))
# Pauses before the second and third try of an arrival that HostAI did not accept.
ARRIVAL_RETRY_PAUSES_SEC = (0.5, 2.0)


def bridge_enabled() -> bool:
    flag = (os.getenv("HOSTAI_ARRIVAL_BRIDGE") or "true").strip().lower()
    return flag not in {"0", "false", "no", "off"}


def _arrival_base_url() -> str:
    return (
        os.getenv("HOSTAI_ARRIVAL_WEBHOOK_URL")
        or os.getenv("ARRIVAL_WEBHOOK_URL")
        or DEFAULT_ARRIVAL_URL
    ).strip()


def _arrival_secret() -> str:
    return (
        os.getenv("HOSTAI_ARRIVAL_WEBHOOK_SECRET")
        or os.getenv("ARRIVAL_WEBHOOK_SECRET")
        or ""
    ).strip()


def _capture_bucket() -> str:
    return (
        os.getenv("HOSTAI_GUEST_CAPTURE_BUCKET")
        or os.getenv("GUEST_CAPTURE_BUCKET")
        or DEFAULT_CAPTURE_BUCKET
    ).strip()


def _capture_prefix() -> str:
    raw = (
        os.getenv("HOSTAI_GUEST_CAPTURE_PREFIX")
        or os.getenv("GUEST_CAPTURE_PREFIX")
        or DEFAULT_CAPTURE_PREFIX
    ).strip().strip("/")
    # Never allow the Eventarc-recognized HostAI camera prefix.
    if not raw or raw == "captures" or raw.startswith("captures/"):
        return DEFAULT_CAPTURE_PREFIX
    if _SAFE_SLUG.fullmatch(raw.split("/", 1)[0] or ""):
        return raw
    return DEFAULT_CAPTURE_PREFIX


def _safe_slug(value: str, *, fallback: str) -> str:
    raw = re.sub(r"[^a-z0-9-]+", "-", (value or "").strip().lower()).strip("-")
    if _SAFE_SLUG.fullmatch(raw or ""):
        return raw
    return fallback


def _safe_track(value: str) -> str:
    """Track id in the form HostAI accepts: lower-case letters, digits, dashes.

    HostAI refuses an arrival whose track id has anything else in it, so a
    camera id with capitals, dots or underscores is rewritten here.
    """
    raw = re.sub(r"[^a-z0-9]+", "-", (value or "").strip().lower()).strip("-")
    raw = raw[:TRACK_MAX_CHARS].strip("-")
    if _SAFE_TRACK.fullmatch(raw or ""):
        return raw
    return uuid.uuid4().hex[:16]


def build_capture_object_name(
    *,
    venue_slug: str,
    camera_slug: str,
    track_id: str,
    captured_at: datetime | None = None,
    prefix: str | None = None,
) -> str:
    when = captured_at or datetime.now(UTC)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    stamp = when.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    root = (prefix if prefix is not None else _capture_prefix()).strip().strip("/")
    if not root or root == "captures" or root.startswith("captures/"):
        root = DEFAULT_CAPTURE_PREFIX
    return (
        f"{root}/{venue_slug}/{camera_slug}/in/"
        f"{stamp}_{track_id}.jpg"
    )


def build_guest_arrival_event(
    *,
    place_id: str,
    camera: str,
    track_id: str,
    guest_id: str,
    photo_url: str,
    action: str,
    similarity: float | None,
    display_name: str = "",
    comment: str = "",
    role: str = "visitor",
    arrived_at: datetime | None = None,
) -> dict[str, Any]:
    when = arrived_at or datetime.now(UTC)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    source_kind = "recognized" if action == "match" else "sjtv_create"
    if role == "employee":
        # HostAI still decides silence via face_employee_links; keep a tag for audit.
        source_kind = "sjtv_employee"
    event_id = f"sjtv:{place_id}:{track_id}"
    event: dict[str, Any] = {
        "kind": "guest_arrival",
        "version": 1,
        "event_id": event_id,
        "place_id": place_id,
        "camera": camera,
        "track_id": track_id,
        "guest_id": guest_id or "",
        "source_kind": source_kind,
        "arrived_at": when.isoformat(),
        "photo_url": photo_url,
    }
    if similarity is not None:
        event["match_similarity"] = float(similarity)
        event["nearest_user_id"] = guest_id or None
    if display_name:
        event["name"] = display_name[:120]
    if comment:
        event["comment"] = comment[:500]
    return event


def _upload_gs(image: bytes, *, bucket: str, object_name: str) -> str:
    if not image:
        raise ValueError("empty capture image")
    if not _BUCKET.fullmatch(bucket):
        raise ValueError(f"invalid capture bucket: {bucket}")
    from google.cloud import storage  # lazy: optional at import time

    client = storage.Client()
    blob = client.bucket(bucket).blob(object_name)
    try:
        blob.upload_from_string(
            image,
            content_type="image/jpeg",
            if_generation_match=0,
        )
    except Exception as exc:
        # Idempotent retry of the same object name: treat existing object as OK.
        msg = str(exc).lower()
        if "412" not in msg and "condition" not in msg and "already" not in msg:
            raise
        LOG.info("gcs object already present gs://%s/%s", bucket, object_name)
    return f"gs://{bucket}/{object_name}"


def _post_arrival(place_id: str, event: dict[str, Any]) -> dict[str, Any]:
    base = _arrival_base_url().rstrip("/")
    if not base:
        return {"ok": False, "skipped": True, "reason": "arrival_url_missing"}
    if "{slug}" in base:
        endpoint = base.replace("{slug}", place_id)
    elif base.endswith("/guest-arrivals"):
        endpoint = f"{base}/{place_id}"
    elif "/guest-arrivals/" in base:
        endpoint = base
    else:
        endpoint = f"{base}/guest-arrivals/{place_id}"
    body = json.dumps(event).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    secret = _arrival_secret()
    if secret:
        headers["X-Arrival-Secret"] = secret
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=ARRIVAL_POST_TIMEOUT_SEC) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                parsed = {"raw": raw[:240]}
            return {
                "ok": 200 <= int(resp.status) < 300,
                "status": int(resp.status),
                "endpoint": endpoint,
                "response": parsed,
            }
    except urllib.error.HTTPError as exc:
        err = exc.read().decode("utf-8", errors="replace")
        return {
            "ok": False,
            "status": int(exc.code),
            "endpoint": endpoint,
            "error": err[:500],
        }
    except Exception as exc:
        return {"ok": False, "endpoint": endpoint, "error": str(exc)[:500]}


def _worth_retrying(result: dict[str, Any]) -> bool:
    """No answer, 429 or 5xx can pass on a second try; other 4xx will not."""
    if result.get("ok") or result.get("skipped"):
        return False
    status = result.get("status")
    return status is None or int(status) == 429 or int(status) >= 500


def _post_arrival_with_retry(place_id: str, event: dict[str, Any]) -> dict[str, Any]:
    """Post a guest arrival, trying again when HostAI is briefly unreachable.

    Safe to repeat: HostAI keeps one arrival per ``event_id``. Runs on the notify
    pool, so the pauses do not hold a camera request.
    """
    result = _post_arrival(place_id, event)
    for attempt, pause in enumerate(ARRIVAL_RETRY_PAUSES_SEC, start=2):
        if not _worth_retrying(result):
            break
        LOG.warning(
            "hostai bridge retry place=%s event=%s attempt=%s after=%s",
            place_id,
            event.get("event_id"),
            attempt,
            {k: result.get(k) for k in ("status", "error")},
        )
        time.sleep(pause)
        result = _post_arrival(place_id, event)
        result["attempts"] = attempt
    return result


def build_guest_text_alert_event(
    *,
    place_id: str,
    camera: str,
    track_id: str,
    text: str,
    arrived_at: datetime | None = None,
    photo_url: str | None = None,
) -> dict[str, Any]:
    """Low-quality alert for Admin HoReCa bots (optional photo; no GuestArrival row)."""
    when = arrived_at or datetime.now(UTC)
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    body = (text or "").strip() or "Посетитель [низкое качество]"
    event: dict[str, Any] = {
        "kind": "guest_text_alert",
        "version": 1,
        "event_id": f"sjtv-lq:{place_id}:{track_id}",
        "place_id": place_id,
        "camera": camera,
        "track_id": track_id,
        "arrived_at": when.isoformat(),
        "text": body[:4096],
        "source_kind": "sjtv_low_quality",
    }
    photo = str(photo_url or "").strip()
    if photo:
        event["photo_url"] = photo
    return event


def forward_low_quality_text_to_hostai(
    *,
    place_id: str,
    camera_id: str,
    text: str = "Посетитель [низкое качество]",
    image: bytes | None = None,
    external_event_id: str | None = None,
    arrived_at: datetime | None = None,
) -> dict[str, Any]:
    """POST low-quality alert to Admin guest-arrival runtime (photo when available)."""
    if not bridge_enabled():
        return {"ok": False, "skipped": True, "reason": "bridge_disabled"}
    place = _safe_slug(place_id, fallback="unknown")
    camera = _safe_slug(camera_id or "camera", fallback="camera")
    track = _safe_track(external_event_id or uuid.uuid4().hex)
    when = arrived_at or datetime.now(UTC)
    photo_url: str | None = None
    frame = bytes(image or b"")
    if frame:
        bucket = _capture_bucket()
        object_name = build_capture_object_name(
            venue_slug=place,
            camera_slug=camera,
            track_id=f"lq-{track}",
            captured_at=when,
        )
        try:
            photo_url = _upload_gs(frame, bucket=bucket, object_name=object_name)
        except Exception as exc:
            LOG.warning(
                "hostai low-quality upload failed place=%s err=%s — text-only fallback",
                place,
                exc,
            )
    event = build_guest_text_alert_event(
        place_id=place,
        camera=camera,
        track_id=track,
        text=text,
        arrived_at=when,
        photo_url=photo_url,
    )
    # One try only: HostAI sends this text each time it receives it, so a repeat
    # after a lost answer would message the staff twice.
    result = _post_arrival(place, event)
    result["event_id"] = event["event_id"]
    result["place_id"] = place
    if photo_url:
        result["photo_url"] = photo_url
        result["channel"] = "hostai_photo_alert"
    else:
        result["channel"] = "hostai_text_alert"
    if result.get("ok"):
        LOG.info(
            "hostai low-quality alert ok place=%s event=%s channel=%s",
            place,
            event["event_id"],
            result["channel"],
        )
    else:
        LOG.warning(
            "hostai low-quality alert failed place=%s event=%s result=%s",
            place,
            event["event_id"],
            {k: result.get(k) for k in ("status", "error", "reason", "skipped")},
        )
    return result


def forward_arrival_to_hostai(
    *,
    place_id: str,
    camera_id: str,
    image: bytes,
    user_id: str,
    action: str,
    similarity: float | None = None,
    display_name: str = "",
    comment: str = "",
    role: str = "visitor",
    external_event_id: str | None = None,
    arrived_at: datetime | None = None,
) -> dict[str, Any]:
    """Upload face crop to GCS and enqueue HostAI guest-arrival Telegram delivery."""
    if not bridge_enabled():
        return {"ok": False, "skipped": True, "reason": "bridge_disabled"}
    place = _safe_slug(place_id, fallback="unknown")
    camera = _safe_slug(camera_id or "camera", fallback="camera")
    track = _safe_track(external_event_id or uuid.uuid4().hex)
    when = arrived_at or datetime.now(UTC)
    bucket = _capture_bucket()
    object_name = build_capture_object_name(
        venue_slug=place,
        camera_slug=camera,
        track_id=track,
        captured_at=when,
    )
    try:
        photo_url = _upload_gs(image, bucket=bucket, object_name=object_name)
    except Exception as exc:
        LOG.warning("hostai bridge upload failed place=%s err=%s", place, exc)
        return {"ok": False, "error": f"gcs_upload:{exc}", "bucket": bucket}

    event = build_guest_arrival_event(
        place_id=place,
        camera=camera,
        track_id=track,
        guest_id=str(user_id or ""),
        photo_url=photo_url,
        action=action,
        similarity=similarity,
        display_name=display_name,
        comment=comment,
        role=role,
        arrived_at=when,
    )
    result = _post_arrival_with_retry(place, event)
    result["photo_url"] = photo_url
    result["event_id"] = event["event_id"]
    result["place_id"] = place
    if result.get("ok"):
        LOG.info(
            "hostai bridge ok place=%s event=%s track=%s",
            place,
            event["event_id"],
            track,
        )
    else:
        LOG.warning(
            "hostai bridge failed place=%s event=%s result=%s",
            place,
            event["event_id"],
            {k: result.get(k) for k in ("status", "error", "reason", "skipped")},
        )
    return result


def queue_forward_arrival_to_hostai(**kwargs: Any) -> dict[str, Any]:
    """Fire-and-forget bridge so Vision ingest is not blocked on HostAI/Telegram.

    GCS upload + webhook run on the shared notify pool. The pipeline records
    ``telegram=queued`` immediately; HostAI Celery still delivers the bot photo.
    """

    if not bridge_enabled():
        return {"ok": False, "skipped": True, "reason": "bridge_disabled"}

    # Copy image so the caller can release its buffer.
    payload = dict(kwargs)
    frame = bytes(payload.get("image") or b"")
    payload["image"] = frame
    track = _safe_track(str(payload.get("external_event_id") or uuid.uuid4().hex))
    payload["external_event_id"] = track

    def _run() -> None:
        try:
            forward_arrival_to_hostai(**payload)
        except Exception:
            LOG.exception("hostai bridge background failed track=%s", track)

    _NOTIFY_POOL.submit(_run)
    return {
        "ok": True,
        "queued": True,
        "via": "queued",
        "event_id": f"sjtv:{_safe_slug(str(payload.get('place_id') or ''), fallback='unknown')}:{track}",
        "track_id": track,
    }
