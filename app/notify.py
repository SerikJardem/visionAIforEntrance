from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

LOG = logging.getLogger("sj-test-vision.notify")

# Shared pool for off-request Telegram / HostAI fan-out (Cloud Run-safe vs daemon threads).
_NOTIFY_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sjtv-notify")

# Prefer URL sendPhoto; multipart is a hard-fail fallback only.
# Client timeouts after URL send must NOT text-fallback — Telegram often still
# delivers the photo, which produced identical id-only + photo duplicates at Akula.
_MULTIPART_TIMEOUT_SEC = float(os.getenv("TELEGRAM_MULTIPART_TIMEOUT_SEC", "12"))
_URL_TIMEOUT_SEC = float(os.getenv("TELEGRAM_URL_TIMEOUT_SEC", "18"))
_TELEGRAM_JPEG_MAX_SIDE = int(os.getenv("TELEGRAM_JPEG_MAX_SIDE", "960"))
_TELEGRAM_JPEG_QUALITY = int(os.getenv("TELEGRAM_JPEG_QUALITY", "80"))


def _telegram_error_text(result: Any) -> str:
    if isinstance(result, dict):
        return str(result.get("error") or result.get("description") or result)
    return str(result or "")


def _is_telegram_timeout(result: Any) -> bool:
    text = _telegram_error_text(result).lower()
    return "timed out" in text or "timeout" in text


def _is_telegram_hard_url_fail(result: Any) -> bool:
    """Telegram rejected fetching our URL (safe to try multipart / text)."""
    text = _telegram_error_text(result).lower()
    return "failed to get http url content" in text or "wrong type of the web page content" in text


def telegram_credentials() -> tuple[str, str]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    return token, chat_id


TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID = telegram_credentials()


def compress_telegram_jpeg(
    image_bytes: bytes,
    *,
    max_side: int | None = None,
    quality: int | None = None,
) -> bytes:
    """Downscale/re-encode for Telegram cards. Returns original on failure."""
    if not image_bytes:
        return image_bytes
    side = max(64, int(max_side or _TELEGRAM_JPEG_MAX_SIDE))
    q = min(95, max(40, int(quality or _TELEGRAM_JPEG_QUALITY)))
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return image_bytes
        h, w = img.shape[:2]
        scale = min(1.0, float(side) / float(max(h, w, 1)))
        if scale < 0.999:
            img = cv2.resize(
                img,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return image_bytes
        out = bytes(buf)
        return out if out else image_bytes
    except Exception as exc:
        LOG.warning("telegram jpeg compress failed: %s", exc)
        return image_bytes


def send_telegram_alert(payload: dict[str, Any], image_bytes: bytes | None = None) -> dict[str, Any]:
    token, chat_id = telegram_credentials()
    if not token or not chat_id:
        return {"ok": False, "skipped": True, "reason": "telegram_env_missing"}

    lines = ["[sj-test-vision]"]
    for key in (
        "action",
        "user_id",
        "role",
        "venue_id",
        "camera_id",
        "crop_type",
        "similarity",
        "associated",
        "associate_reason",
    ):
        if key in payload and payload[key] is not None:
            lines.append(f"{key}: {payload[key]}")
    pose = payload.get("pose")
    if isinstance(pose, dict):
        lines.append(
            "pose: yaw={yaw:.1f} pitch={pitch:.1f} roll={roll:.1f}".format(
                yaw=float(pose.get("yaw", 0)),
                pitch=float(pose.get("pitch", 0)),
                roll=float(pose.get("roll", 0)),
            )
        )
    text = "\n".join(lines)[:1024]
    base = f"https://api.telegram.org/bot{token}"

    try:
        if image_bytes:
            return _send_photo(
                base,
                chat_id,
                text,
                compress_telegram_jpeg(image_bytes),
            )
        return _send_message(base, chat_id, text)
    except Exception as exc:
        LOG.warning("telegram failed: %s", exc)
        return {"ok": False, "error": str(exc)}


def _send_message(base: str, chat_id: str, text: str) -> dict[str, Any]:
    data = urllib.parse.urlencode(
        {"chat_id": chat_id, "text": text, "protect_content": "true"}
    ).encode()
    req = urllib.request.Request(
        f"{base}/sendMessage",
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode())


def _send_photo_multipart(
    base: str,
    chat_id: str,
    caption: str,
    image_bytes: bytes,
    reply_markup: dict[str, Any] | None = None,
    *,
    timeout: float | None = None,
) -> dict[str, Any]:
    boundary = "----sjTestVisionBoundary"
    body = bytearray()

    def add_field(name: str, value: str) -> None:
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(value.encode())
        body.extend(b"\r\n")

    add_field("chat_id", str(chat_id))
    add_field("caption", caption)
    add_field("protect_content", "true")
    if reply_markup is not None:
        add_field("reply_markup", json.dumps(reply_markup, ensure_ascii=False))
    body.extend(f"--{boundary}\r\n".encode())
    body.extend(b'Content-Disposition: form-data; name="photo"; filename="face.jpg"\r\n')
    body.extend(b"Content-Type: image/jpeg\r\n\r\n")
    body.extend(image_bytes)
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        f"{base}/sendPhoto",
        data=bytes(body),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    wait = float(timeout if timeout is not None else _MULTIPART_TIMEOUT_SEC)
    try:
        with urllib.request.urlopen(req, timeout=wait) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        err = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"telegram HTTP {exc.code}: {err}") from exc


def _send_photo_via_url(
    *,
    bot_token: str,
    chat_id: str,
    caption: str,
    photo_url: str,
    reply_markup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "chat_id": str(chat_id),
        "photo": photo_url,
        "caption": caption[:1024],
    }
    if reply_markup is not None:
        fields["reply_markup"] = reply_markup
    return telegram_api(
        "sendPhoto",
        fields,
        bot_token=bot_token,
        timeout=_URL_TIMEOUT_SEC,
    )


def _send_photo(
    base: str,
    chat_id: str,
    caption: str,
    image_bytes: bytes,
    reply_markup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Legacy multipart helper (alerts without venue token)."""
    return _send_photo_multipart(base, chat_id, caption, image_bytes, reply_markup)


def telegram_api(
    method: str,
    fields: dict[str, Any] | None = None,
    files: dict[str, tuple[str, bytes]] | None = None,
    *,
    bot_token: str | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    token = (bot_token or "").strip() or telegram_credentials()[0]
    if not token:
        return {"ok": False, "skipped": True, "reason": "telegram_env_missing"}
    # protect_content: no forward, no save. Official phone apps also block a
    # screenshot of the protected message.
    if method.startswith("send"):
        fields = dict(fields or {})
        fields["protect_content"] = True
    url = f"https://api.telegram.org/bot{token}/{method}"
    wait = float(timeout if timeout is not None else (20 if files else 20))
    if files:
        boundary = "----sjTestVisionBoundary"
        body = bytearray()
        for key, value in (fields or {}).items():
            rendered = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            body.extend(f"--{boundary}\r\n".encode())
            body.extend(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
            body.extend(str(rendered).encode())
            body.extend(b"\r\n")
        for field_name, (filename, content) in files.items():
            body.extend(f"--{boundary}\r\n".encode())
            body.extend(
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode()
            )
            ctype = "image/jpeg" if filename.lower().endswith((".jpg", ".jpeg")) else "application/octet-stream"
            body.extend(f"Content-Type: {ctype}\r\n\r\n".encode())
            body.extend(content)
            body.extend(b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(
            url,
            data=bytes(body),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        wait = float(timeout if timeout is not None else _MULTIPART_TIMEOUT_SEC)
    else:
        data = json.dumps(fields or {}).encode()
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    try:
        with urllib.request.urlopen(req, timeout=wait) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        err = exc.read().decode("utf-8", errors="replace")
        LOG.warning("telegram %s failed: %s", method, err)
        return {"ok": False, "error": err}
    except Exception as exc:
        LOG.warning("telegram %s failed: %s", method, exc)
        return {"ok": False, "error": str(exc)}


def send_text_message(
    text: str,
    *,
    chat_id: str | None = None,
    bot_token: str | None = None,
) -> dict[str, Any]:
    """Send a plain text Telegram message via venue/env credentials."""
    token = (bot_token or "").strip() or telegram_credentials()[0]
    target = (chat_id or "").strip() or telegram_credentials()[1]
    if not token or not target:
        return {"ok": False, "skipped": True, "reason": "telegram_env_missing"}
    return telegram_api(
        "sendMessage",
        {"chat_id": target, "text": str(text or "")[:4096]},
        bot_token=token,
        timeout=15,
    )


def queue_send_visitor_card(**kwargs: Any) -> dict[str, Any]:
    """Enqueue retail visitor-card send so Vision ingest is not blocked on Telegram."""
    payload = dict(kwargs)
    payload["image_bytes"] = bytes(payload.get("image_bytes") or b"")

    def _run() -> None:
        try:
            send_visitor_card(**payload)
        except Exception:
            LOG.exception("queued visitor card failed")

    _NOTIFY_POOL.submit(_run)
    return {"ok": True, "queued": True, "via": "queued"}


def send_visitor_card(
    *,
    image_bytes: bytes,
    caption: str,
    reply_markup: dict[str, Any],
    chat_id: str | None = None,
    bot_token: str | None = None,
    photo_url: str | None = None,
    photo_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Retail visitor card: URL sendPhoto first; avoid text dupes after URL timeout."""
    token = (bot_token or "").strip() or telegram_credentials()[0]
    target = (chat_id or "").strip() or telegram_credentials()[1]
    if not token or not target:
        return {"ok": False, "skipped": True, "reason": "telegram_env_missing"}

    base = f"https://api.telegram.org/bot{token}"
    text = (caption or "")[:1024]
    jpeg = compress_telegram_jpeg(image_bytes) if image_bytes else b""
    attempts: list[str] = []

    urls: list[str] = []
    for candidate in list(photo_urls or []) + [photo_url or ""]:
        u = str(candidate or "").strip()
        if u and u not in urls:
            urls.append(u)

    url_hard_failed = False
    for url in urls:
        t0 = time.time()
        result = _send_photo_via_url(
            bot_token=token,
            chat_id=target,
            caption=text,
            photo_url=url,
            reply_markup=reply_markup,
        )
        attempts.append(f"url:{round(time.time() - t0, 2)}s")
        if result.get("ok"):
            result["via"] = "url"
            result["attempts"] = attempts
            return result
        LOG.warning("visitor card URL sendPhoto failed: %s", result)
        if _is_telegram_timeout(result):
            # Request likely still in flight on Telegram — do not send a second card.
            LOG.warning(
                "visitor card URL timed out — skipping text/multipart to avoid duplicate"
            )
            return {
                "ok": True,
                "via": "url_timeout_assumed_delivered",
                "uncertain": True,
                "photo_failed": False,
                "attempts": attempts,
                "error": _telegram_error_text(result),
            }
        if _is_telegram_hard_url_fail(result):
            url_hard_failed = True
            continue
        # Other soft failures: try next URL, then multipart once.
        url_hard_failed = True

    allow_multipart = (not urls) or url_hard_failed
    if jpeg and allow_multipart:
        try:
            t0 = time.time()
            result = _send_photo_multipart(
                base,
                target,
                text,
                jpeg,
                reply_markup,
                timeout=_MULTIPART_TIMEOUT_SEC,
            )
            attempts.append(f"multipart:{round(time.time() - t0, 2)}s")
            if result.get("ok"):
                result["via"] = "multipart"
                result["attempts"] = attempts
                return result
            LOG.warning("visitor card multipart sendPhoto not ok: %s", result)
            if _is_telegram_timeout(result):
                return {
                    "ok": True,
                    "via": "multipart_timeout_assumed_delivered",
                    "uncertain": True,
                    "photo_failed": False,
                    "attempts": attempts,
                    "error": _telegram_error_text(result),
                }
        except Exception as exc:
            attempts.append("multipart:fail")
            LOG.warning("visitor card multipart failed: %s", exc)
            if _is_telegram_timeout(exc):
                return {
                    "ok": True,
                    "via": "multipart_timeout_assumed_delivered",
                    "uncertain": True,
                    "photo_failed": False,
                    "attempts": attempts,
                    "error": str(exc),
                }

    # Prefer silence over id-only duplicates when we had a frame but photo upload failed.
    if jpeg:
        LOG.warning(
            "visitor card photo paths failed — skipping text fallback to avoid nophoto duplicate"
        )
        return {
            "ok": False,
            "via": "photo_failed_no_text",
            "photo_failed": True,
            "attempts": attempts,
            "error": "photo_send_failed",
        }

    try:
        t0 = time.time()
        result = telegram_api(
            "sendMessage",
            {
                "chat_id": target,
                "text": text or "Visitor",
                "reply_markup": reply_markup,
            },
            bot_token=token,
            timeout=15,
        )
        attempts.append(f"text:{round(time.time() - t0, 2)}s")
        if result.get("ok"):
            result["via"] = "text_fallback"
            result["photo_failed"] = True
            result["attempts"] = attempts
            return result
        LOG.warning("visitor card text fallback failed: %s", result)
        result["attempts"] = attempts
        return result
    except Exception as exc:
        LOG.warning("visitor card text fallback exception: %s", exc)
        return {"ok": False, "error": str(exc), "attempts": attempts}


def set_telegram_webhook(
    *,
    bot_token: str,
    webhook_url: str,
    secret_token: str,
) -> dict[str, Any]:
    return telegram_api(
        "setWebhook",
        {
            "url": webhook_url,
            "secret_token": secret_token,
            "allowed_updates": ["message", "callback_query"],
            "drop_pending_updates": True,
        },
        bot_token=bot_token,
    )
