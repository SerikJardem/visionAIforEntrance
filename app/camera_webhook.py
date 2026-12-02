import base64
import hashlib
import hmac
import json
import os
import re
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any

from .hikvision_event import face_event, face_picture_ids, picture_id, scene_picture_ids


TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
TELEGRAM_API = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}" if TELEGRAM_BOT_TOKEN else ""

IMOU_APP_ID = os.environ.get("IMOU_APP_ID", "").strip()
IMOU_APP_SECRET = os.environ.get("IMOU_APP_SECRET", "").strip()
IMOU_BASE_URL = os.environ.get("IMOU_BASE_URL", "https://openapi-fk.easy4ip.com/openapi").rstrip("/")
IMOU_TOKEN_CACHE = Path("/tmp/sj-test-vision-imou-token.json")
PIPELINE_TAG = "[sj-test-vision] Camera detection"

IMAGE_KEYS = (
    "faceImage",
    "face_image",
    "face",
    "image_base64",
    "image",
    "photo",
    "file",
    "frame",
    "snapshot",
    "img",
    "picture",
    "media",
    "data",
    "jpeg",
    "jpg",
    "png",
)

URL_KEYS = (
    "image_url",
    "photo_url",
    "url",
    "media_url",
    "s3_url",
    "signed_url",
    "thumbUrl",
    "thumb_url",
    "picUrl",
    "pic_url",
    "pictureUrl",
)

# Imou / Dahua cloud push often uses these array fields
URL_ARRAY_KEYS = (
    "picUrlArr",
    "pic_url_arr",
    "picUrls",
    "imageUrls",
    "images",
)

# Default JPEG quantization tables (Annex K). Imou DHAV alarm pics often omit DQT.
_JPEG_DQT_LUM = bytes([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
])
_JPEG_DQT_CHR = bytes([
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
])

S3_BUCKET_KEYS = ("s3_bucket_name", "s3_bucket", "bucket", "Bucket")
S3_KEY_KEYS = ("s3_object_key", "s3_key", "key", "object_key", "Key")


def _response(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body),
    }


def _header(event: dict[str, Any], name: str) -> str:
    headers = event.get("headers") or {}
    target = name.lower()
    for key, value in headers.items():
        if str(key).lower() == target:
            return str(value or "")
    return ""


def _looks_like_image(data: bytes) -> bool:
    if not data or len(data) < 8:
        return False
    return (
        data.startswith(b"\xff\xd8\xff")  # jpeg
        or data.startswith(b"\x89PNG\r\n\x1a\n")  # png
        or data.startswith(b"GIF8")  # gif
        or data.startswith(b"RIFF") and b"WEBP" in data[:16]
    )


def _decode_b64(raw: str) -> bytes:
    raw = raw.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    # tolerate whitespace/newlines from cameras
    raw = re.sub(r"\s+", "", raw)
    missing = len(raw) % 4
    if missing:
        raw += "=" * (4 - missing)
    return base64.b64decode(raw)


def _free_part_name(files: dict[str, Any], name: str) -> str:
    """Keep every upload when a camera gives two parts the same name."""
    if name not in files:
        return name
    number = 2
    while f"{name}#{number}" in files:
        number += 1
    return f"{name}#{number}"


def _parse_multipart(body_bytes: bytes, content_type: str) -> dict[str, Any]:
    """Robust multipart parser for API Gateway (body is often base64-decoded bytes)."""
    payload: dict[str, Any] = {"_files": {}}

    boundary = None
    for part in content_type.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part.split("=", 1)[1].strip().strip('"')
            break
    if not boundary:
        # Fallback to stdlib parser
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body_bytes
        )
        if message.is_multipart():
            for part in message.walk():
                if part.get_content_maintype() == "multipart":
                    continue
                name = part.get_param("name", header="content-disposition")
                if not name:
                    continue
                filename = part.get_filename()
                content = part.get_payload(decode=True) or b""
                if filename or _looks_like_image(content) or str(part.get_content_type()).startswith("image/"):
                    payload["_files"][_free_part_name(payload["_files"], name)] = {
                        "filename": filename or f"{name}.jpg",
                        "content": content,
                        "content_type": part.get_content_type(),
                    }
                else:
                    try:
                        payload[name] = content.decode("utf-8")
                    except Exception:
                        payload[name] = content
        return payload

    delim = b"--" + boundary.encode("utf-8")
    # Normalize newlines
    data = body_bytes
    if b"\r\n" not in data and b"\n" in data:
        data = data.replace(b"\n", b"\r\n")

    sections = data.split(delim)
    for section in sections:
        if not section or section in (b"--", b"--\r\n", b"\r\n", b"--\r\n\r\n"):
            continue
        if section.startswith(b"--"):
            continue
        if section.startswith(b"\r\n"):
            section = section[2:]
        if section.endswith(b"\r\n"):
            section = section[:-2]

        if b"\r\n\r\n" not in section:
            continue
        header_blob, content = section.split(b"\r\n\r\n", 1)
        if content.endswith(b"\r\n"):
            content = content[:-2]

        headers = {}
        for line in header_blob.split(b"\r\n"):
            if b":" not in line:
                continue
            hk, hv = line.split(b":", 1)
            headers[hk.decode("utf-8", errors="replace").lower()] = hv.decode("utf-8", errors="replace").strip()

        disposition = headers.get("content-disposition", "")
        content_type_part = headers.get("content-type", "application/octet-stream")

        name_match = re.search(r'name="([^"]+)"', disposition, flags=re.I)
        file_match = re.search(r'filename="([^"]*)"', disposition, flags=re.I)
        name = name_match.group(1) if name_match else None
        filename = file_match.group(1) if file_match else None
        if not name:
            continue

        if filename is not None or _looks_like_image(content) or content_type_part.lower().startswith("image/"):
            payload["_files"][_free_part_name(payload["_files"], name)] = {
                "filename": filename or f"{name}.jpg",
                "content": content,
                "content_type": content_type_part,
            }
        else:
            try:
                payload[name] = content.decode("utf-8")
            except Exception:
                payload["_files"][name] = {
                    "filename": f"{name}.bin",
                    "content": content,
                    "content_type": content_type_part,
                }
    return payload


def _parse_event(event: dict[str, Any]) -> dict[str, Any]:
    # Keep original Content-Type: multipart boundaries are case-sensitive.
    content_type = _header(event, "content-type")
    content_type_l = content_type.lower()
    raw_body = event.get("body")
    is_b64 = bool(event.get("isBase64Encoded"))

    if raw_body is None:
        # Sometimes cameras send fields only as query params
        q = event.get("queryStringParameters") or {}
        return dict(q) if isinstance(q, dict) else {}

    if isinstance(raw_body, dict):
        return raw_body

    body_bytes: bytes
    if isinstance(raw_body, str):
        if is_b64:
            body_bytes = base64.b64decode(raw_body)
        else:
            body_bytes = raw_body.encode("utf-8", errors="replace")
    elif isinstance(raw_body, (bytes, bytearray)):
        body_bytes = bytes(raw_body)
    else:
        raise ValueError("Unsupported body type")

    # Raw image POST
    if content_type_l.startswith("image/") or _looks_like_image(body_bytes):
        ext = "jpg"
        if "png" in content_type_l:
            ext = "png"
        elif "webp" in content_type_l:
            ext = "webp"
        return {
            "_files": {
                "image": {
                    "filename": f"detection.{ext}",
                    "content": body_bytes,
                    "content_type": content_type or "image/jpeg",
                }
            }
        }

    # Multipart form upload
    if "multipart/form-data" in content_type_l:
        parsed = _parse_multipart(body_bytes, content_type)
        # merge query params as metadata
        q = event.get("queryStringParameters") or {}
        if isinstance(q, dict):
            for k, v in q.items():
                parsed.setdefault(k, v)
        return parsed

    # JSON (or JSON as base64-decoded text)
    text = body_bytes.decode("utf-8", errors="replace").strip() or "{}"
    # XML / SOAP / form-urlencoded / plain text — wrap so cameras never get parse 400
    ct = content_type_l
    if "xml" in ct or text.startswith("<?xml") or text.startswith("<"):
        return {
            "raw_xml": text[:200000],
            "content_type": content_type,
            **(dict(event.get("queryStringParameters") or {}) if isinstance(event.get("queryStringParameters"), dict) else {}),
        }
    if "application/x-www-form-urlencoded" in ct:
        parsed_form = urllib.parse.parse_qs(text, keep_blank_values=True)
        flat = {k: (v[0] if isinstance(v, list) and len(v) == 1 else v) for k, v in parsed_form.items()}
        q = event.get("queryStringParameters") or {}
        if isinstance(q, dict):
            for k, v in q.items():
                flat.setdefault(k, v)
        return flat

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # last resort: treat whole body as base64 image string
        try:
            img = _decode_b64(text)
            if _looks_like_image(img):
                return {
                    "_files": {
                        "image": {
                            "filename": "detection.jpg",
                            "content": img,
                            "content_type": "image/jpeg",
                        }
                    }
                }
        except Exception:
            pass
        # Accept unknown text bodies instead of failing the camera Test
        return {
            "raw_body": text[:50000],
            "content_type": content_type,
            **(dict(event.get("queryStringParameters") or {}) if isinstance(event.get("queryStringParameters"), dict) else {}),
        }

    if not isinstance(payload, dict):
        return {"raw_json": payload, "content_type": content_type}

    q = event.get("queryStringParameters") or {}
    if isinstance(q, dict):
        for k, v in q.items():
            payload.setdefault(k, v)
    return payload


def _download(url: str, retries: int = 4) -> bytes:
    """Download with retries — Imou often pushes before the OSS object exists (404)."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                method="GET",
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; sj-test-vision-webhook/1.0)",
                    "Accept": "*/*",
                },
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if not data:
                raise ValueError("Downloaded image is empty")
            return data
        except urllib.error.HTTPError as exc:
            last_err = exc
            # Retry transient not-ready / forbidden on signed URLs
            if exc.code in (403, 404, 408, 425, 429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"download failed: {last_err}")


def _imou_sign(ts: int, nonce: str) -> str:
    src = f"time:{ts},nonce:{nonce},appSecret:{IMOU_APP_SECRET}"
    password = hashlib.sha256(IMOU_APP_SECRET.encode("utf-8")).hexdigest().lower()
    digest = hmac.new(password.encode("utf-8"), src.encode("utf-8"), hashlib.sha256).digest()
    return base64.b64encode(digest).decode("ascii")


def _imou_call(method: str, params: dict[str, Any]) -> dict[str, Any]:
    if not IMOU_APP_ID or not IMOU_APP_SECRET:
        raise RuntimeError("IMOU_APP_ID / IMOU_APP_SECRET not configured")
    ts = int(time.time())
    nonce = str(uuid.uuid4())
    body = {
        "system": {
            "ver": "1.0",
            "appId": IMOU_APP_ID,
            "sign": _imou_sign(ts, nonce),
            "time": ts,
            "nonce": nonce,
        },
        "id": str(uuid.uuid4()),
        "params": params,
    }
    req = urllib.request.Request(
        f"{IMOU_BASE_URL}/{method}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _imou_access_token() -> str:
    now = int(time.time())
    try:
        cached = json.loads(IMOU_TOKEN_CACHE.read_text())
        # refresh 1h before expiry
        if cached.get("accessToken") and int(cached.get("expiresAt", 0)) - 3600 > now:
            return cached["accessToken"]
    except Exception:
        pass

    result = _imou_call("accessToken", {})
    if str((result.get("result") or {}).get("code")) != "0":
        raise RuntimeError(f"Imou accessToken failed: {result}")
    data = (result.get("result") or {}).get("data") or {}
    token = data.get("accessToken")
    expire_in = int(data.get("expireTime") or 259200)
    if not token:
        raise RuntimeError(f"Imou accessToken missing: {result}")
    IMOU_TOKEN_CACHE.write_text(
        json.dumps({"accessToken": token, "expiresAt": now + expire_in})
    )
    return token


def _parse_imou_event_time(payload: dict[str, Any]) -> datetime | None:
    """Best-effort parse of Imou push timestamps to UTC datetime."""
    candidates = [
        payload.get("utcTime"),
        payload.get("time"),
        payload.get("localTime"),
        ((payload.get("content") if isinstance(payload.get("content"), dict) else None) or {}).get("localTime"),
    ]
    content = payload.get("content")
    if isinstance(content, str):
        try:
            content_obj = json.loads(content)
            if isinstance(content_obj, dict):
                candidates.append(content_obj.get("localTime"))
        except Exception:
            pass

    for raw in candidates:
        if raw in (None, ""):
            continue
        if isinstance(raw, (int, float)) or (isinstance(raw, str) and raw.isdigit()):
            ts = int(raw)
            # ms vs s
            if ts > 10_000_000_000:
                ts //= 1000
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        if isinstance(raw, str):
            text = raw.strip().replace("Z", "")
            for fmt in ("%Y%m%dT%H%M%S", "%Y-%m-%d %H:%M:%S", "%Y%m%d%H%M%S"):
                try:
                    dt = datetime.strptime(text, fmt)
                    # treat as UTC-ish window source; Imou API accepts local-like strings
                    return dt.replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
    return None


def _imou_fetch_alarm_picture_urls(payload: dict[str, Any]) -> tuple[list[str], str]:
    """Use getAlarmMessage to resolve signed picture URLs when push omits them."""
    device_id = str(payload.get("did") or payload.get("deviceId") or "").strip()
    channel_id = str(payload.get("cid") if payload.get("cid") is not None else payload.get("channelId") or "0")
    if not device_id:
        return [], "no_device_id"

    event_dt = _parse_imou_event_time(payload) or datetime.now(timezone.utc)
    # Query a generous window around the event (push time vs localDate can differ)
    begin = (event_dt - timedelta(hours=18)).strftime("%Y-%m-%d %H:%M:%S")
    end = (event_dt + timedelta(hours=18)).strftime("%Y-%m-%d %H:%M:%S")

    token = _imou_access_token()
    result = _imou_call(
        "getAlarmMessage",
        {
            "token": token,
            "deviceId": device_id,
            "channelId": str(channel_id),
            "beginTime": begin,
            "endTime": end,
            "count": 30,
            "nextAlarmId": "-1",
        },
    )
    if str((result.get("result") or {}).get("code")) != "0":
        return [], f"getAlarmMessage_failed:{(result.get('result') or {}).get('code')}"

    alarms = ((result.get("result") or {}).get("data") or {}).get("alarms") or []
    if not alarms:
        # second try: last 24h from now (clock skew on push timestamps)
        now = datetime.now(timezone.utc)
        result = _imou_call(
            "getAlarmMessage",
            {
                "token": token,
                "deviceId": device_id,
                "channelId": str(channel_id),
                "beginTime": (now - timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S"),
                "endTime": (now + timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"),
                "count": 30,
                "nextAlarmId": "-1",
            },
        )
        alarms = ((result.get("result") or {}).get("data") or {}).get("alarms") or []
        if not alarms:
            return [], "no_alarms"

    want_ids = {
        str(payload.get("alarmId") or ""),
        str(payload.get("id") or ""),
    }
    want_ids.discard("")
    want_ids.discard("-1")

    def _norm_token(value: Any) -> str:
        text = str(value or "").strip()
        # push token often ends with _sd_7_big; API may use same
        return text

    want_token = _norm_token(payload.get("token"))
    # also match bare uuid prefix before _sd_
    want_token_prefix = want_token.split("_sd_")[0] if want_token else ""

    matched = None
    for alarm in alarms:
        if want_ids and str(alarm.get("alarmId")) in want_ids:
            matched = alarm
            break
    if matched is None and want_token:
        for alarm in alarms:
            at = _norm_token(alarm.get("token"))
            if at == want_token or (want_token_prefix and at.startswith(want_token_prefix)):
                matched = alarm
                break
    if matched is None:
        # fall back to newest alarm in window
        matched = alarms[0]

    urls: list[str] = []
    for key in ("picurlArray", "picUrlArray", "picUrlArr"):
        val = matched.get(key)
        if isinstance(val, list):
            urls.extend([u for u in val if isinstance(u, str) and u.startswith("http")])
    thumb = matched.get("thumbUrl")
    if isinstance(thumb, str) and thumb.startswith("http"):
        urls.append(thumb)

    # de-dupe
    seen = set()
    out = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    if not out:
        return [], "alarm_without_pics"
    return out, f"matched_alarm:{matched.get('alarmId')}"


def _fetch_s3(bucket: str, key: str) -> bytes:
    raise RuntimeError("S3 fetch not available on GCP webhook (use HTTPS pic URLs)")


def _dqt_segment(table_id: int, table: bytes) -> bytes:
    return b"\xff\xdb" + (67).to_bytes(2, "big") + bytes([table_id]) + table


def _ensure_jpeg_dqt(jpeg: bytes) -> bytes:
    """Imou DHAV-wrapped JPEGs often miss DQT; inject Annex K tables so viewers/Telegram can decode."""
    if not jpeg.startswith(b"\xff\xd8"):
        return jpeg
    if b"\xff\xdb" in jpeg:
        return jpeg
    return b"\xff\xd8" + _dqt_segment(0, _JPEG_DQT_LUM) + _dqt_segment(1, _JPEG_DQT_CHR) + jpeg[2:]


def _unwrap_imou_dhav(data: bytes) -> bytes | None:
    """
    Imou/Dahua alarm 'jpg' URLs are often DHAV containers, not real JPEGs.
    Layout observed:
      DHAV...dhav\\x00\\x00\\x00\\xfc + JPEG payload starting at SOF0 (FFC0) ... FFD9
    """
    if not data.startswith(b"DHAV"):
        return None

    # Prefer payload after first 'dhav' trailer
    trailer = data.find(b"dhav")
    if trailer >= 0:
        chunk = data[trailer + 4 :]
        # common 4-byte field before JPEG markers
        ff = chunk.find(b"\xff\xc0")
        if ff < 0:
            ff = chunk.find(b"\xff\xdb")
        if ff < 0:
            ff = chunk.find(b"\xff\xda")
        if ff >= 0:
            end = chunk.find(b"\xff\xd9", ff)
            if end > ff:
                jpeg = b"\xff\xd8" + chunk[ff : end + 2]
                return _ensure_jpeg_dqt(jpeg)

    # Fallback: SOI already present inside container
    soi = data.find(b"\xff\xd8\xff")
    if soi >= 0:
        eoi = data.find(b"\xff\xd9", soi + 3)
        if eoi > soi:
            return _ensure_jpeg_dqt(data[soi : eoi + 2])
    return None


def _normalize_image_bytes(data: bytes) -> tuple[bytes, str]:
    """Return (image_bytes, kind) where kind is jpeg/png/dhav_jpeg/raw."""
    if _looks_like_image(data):
        if data.startswith(b"\xff\xd8"):
            return _ensure_jpeg_dqt(data), "jpeg"
        return data, "image"
    unwrapped = _unwrap_imou_dhav(data)
    if unwrapped:
        return unwrapped, "dhav_jpeg"
    # Sometimes body is JPEG without DHAV magic but missing SOI
    if b"\xff\xc0" in data and b"\xff\xd9" in data and not data.startswith(b"\xff\xd8"):
        ff = data.find(b"\xff\xc0")
        end = data.find(b"\xff\xd9", ff)
        if end > ff:
            return _ensure_jpeg_dqt(b"\xff\xd8" + data[ff : end + 2]), "headless_jpeg"
    return data, "raw"


def _first_present(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in payload and payload[key] not in (None, ""):
            return payload[key]
    # nested common wrappers
    for nest in ("data", "payload", "detection", "body", "detail", "object", "content"):
        nested = payload.get(nest)
        if isinstance(nested, str):
            try:
                nested = json.loads(nested)
            except Exception:
                nested = None
        if isinstance(nested, dict):
            for key in keys:
                if key in nested and nested[key] not in (None, ""):
                    return nested[key]
    return None


def _collect_image_urls(payload: dict[str, Any]) -> list[str]:
    urls: list[str] = []

    def add(value: Any) -> None:
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("http://") or text.startswith("https://"):
                urls.append(text)
            elif "aliyuncs.com" in text or "lechangecloud" in text:
                # sometimes URL is embedded without scheme handling
                m = re.search(r"https?://[^\s\"']+", text)
                if m:
                    urls.append(m.group(0))
        elif isinstance(value, list):
            for item in value:
                add(item)

    for key in URL_ARRAY_KEYS:
        add(payload.get(key))
    for key in URL_KEYS:
        add(payload.get(key))

    # nested content object / JSON string
    content = payload.get("content")
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except Exception:
            content = None
    if isinstance(content, dict):
        for key in URL_ARRAY_KEYS + URL_KEYS:
            add(content.get(key))

    # Harvest ANY https URL anywhere in the payload (Imou field names vary by msgType)
    try:
        blob = json.dumps(payload, ensure_ascii=False)
        for m in re.findall(r"https://[^\s\"'\\<>]+", blob):
            add(m)
    except Exception:
        pass

    # de-dupe preserve order
    seen = set()
    out = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _url_field_debug(payload: dict[str, Any]) -> dict[str, Any]:
    """Explain why image extraction may fail (empty picUrl vs missing signed URL)."""
    info: dict[str, Any] = {"msgType": payload.get("msgType"), "fields": {}}
    for key in ("picUrl", "thumbUrl", "picUrlArr", "picUrlArray", "picurlArray", "image_url", "token", "did", "alarmId", "id"):
        if key not in payload:
            continue
        value = payload.get(key)
        entry: dict[str, Any] = {"type": type(value).__name__}
        if value is None:
            entry["empty"] = True
        elif isinstance(value, str):
            entry["len"] = len(value)
            entry["empty"] = value.strip() == ""
            entry["is_http"] = value.strip().startswith("http")
            entry["prefix"] = value.strip()[:80]
        elif isinstance(value, list):
            entry["count"] = len(value)
            if value and isinstance(value[0], str):
                entry["first_is_http"] = value[0].startswith("http")
                entry["first_prefix"] = value[0][:80]
        else:
            entry["repr"] = str(value)[:80]
        info["fields"][key] = entry
    info["harvested_url_count"] = len(_collect_image_urls(payload))
    return info


def _picture_rank(key: str, filename: str, face_ids: set[str], scene_ids: set[str]) -> int:
    """0 for a face crop, 2 for the wide scene, 1 when the request does not say."""
    stem = picture_id(filename)
    label = f"{key} {filename}".lower()
    if stem and stem in face_ids:
        return 0
    if stem and stem in scene_ids:
        return 2
    if "face" in label and "background" not in label:
        return 0
    if "background" in label or "scene" in label or "full" in label:
        return 2
    return 1


def _pick_picture(payload: dict[str, Any]) -> tuple[bytes, str, str] | None:
    """Choose the uploaded picture to recognize: (bytes, filename, source).

    A Hikvision camera posts the face crop and the wide scene together. The
    event says which is which by picture id, so the choice does not depend on
    part names or their order. Parts that are not pictures (the event JSON sent
    as a file) are skipped.
    """
    files = payload.get("_files") or {}
    if not isinstance(files, dict) or not files:
        return None
    event = face_event(payload)
    face_ids = face_picture_ids(event)
    scene_ids = scene_picture_ids(event)
    pictures: list[tuple[int, int, bytes, str, str]] = []
    leftovers: list[tuple[bytes, str, str]] = []
    for order, (key, meta) in enumerate(files.items()):
        content = meta.get("content") if isinstance(meta, dict) else None
        if not isinstance(content, (bytes, bytearray)) or not content:
            continue
        fname = str(meta.get("filename") or "")
        normalized, kind = _normalize_image_bytes(bytes(content))
        if kind == "raw":
            leftovers.append((normalized, fname, f"multipart_or_raw:{kind}:{key}"))
            continue
        rank = _picture_rank(str(key), fname, face_ids, scene_ids)
        pictures.append((rank, order, normalized, fname, f"multipart_or_raw:{kind}:{key}"))
    if pictures:
        _rank, _order, data, fname, source = min(pictures, key=lambda item: (item[0], item[1]))
        default = str(payload.get("filename") or payload.get("file_name") or "detection.jpg")
        return data, fname or default, source
    if event is None and leftovers:
        # No event and nothing that looks like a picture: hand over the first
        # upload as before, and let recognition report it has no face.
        data, fname, source = leftovers[0]
        return data, fname or "detection.jpg", source
    return None


def _extract_image_bytes(payload: dict[str, Any]) -> tuple[bytes | None, str, str]:
    """Return (bytes, filename, source)."""
    filename = str(
        payload.get("filename")
        or payload.get("file_name")
        or payload.get("image_name")
        or "detection.jpg"
    )

    # multipart / raw files — the face crop, never the wide scene sent along with it
    picked = _pick_picture(payload)
    if picked is not None:
        return picked

    last_err = None
    # inline base64 / binary-ish fields
    raw = _first_present(payload, IMAGE_KEYS)
    if isinstance(raw, (bytes, bytearray)) and raw:
        normalized, kind = _normalize_image_bytes(bytes(raw))
        return normalized, filename, f"binary_field:{kind}"
    if isinstance(raw, str) and raw.strip():
        if raw.startswith("http://") or raw.startswith("https://"):
            try:
                downloaded = _download(raw)
                normalized, kind = _normalize_image_bytes(downloaded)
                return normalized, filename, f"url_in_image_field:{kind}"
            except Exception as exc:
                last_err = str(exc)
        # ignore non-url tiny strings that collide with IMAGE_KEYS like empty data
        elif len(raw) > 64 and not raw.strip().startswith("{"):
            try:
                data = _decode_b64(raw)
                normalized, kind = _normalize_image_bytes(data)
                if kind != "raw" or _looks_like_image(normalized):
                    return normalized, filename, f"base64:{kind}"
            except Exception:
                pass

    msg_type = str(payload.get("msgType") or "").lower()
    is_imou_alarm = bool(payload.get("did") or payload.get("deviceId")) and msg_type not in {
        "online",
        "offline",
        "iotproperty",
    }

    # Prefer fresh signed URLs from Imou OpenAPI for camera alarms (push URLs often 404
    # because the webhook arrives before OSS finishes publishing the object).
    if IMOU_APP_ID and IMOU_APP_SECRET and is_imou_alarm:
        try:
            api_urls, api_note = _imou_fetch_alarm_picture_urls(payload)
            for url in api_urls:
                try:
                    downloaded = _download(url)
                    normalized, kind = _normalize_image_bytes(downloaded)
                    if kind in ("jpeg", "image", "dhav_jpeg", "headless_jpeg") or _looks_like_image(normalized):
                        return normalized, filename, f"imou_api:{kind}:{api_note}"
                    last_err = f"api non-image ({kind})"
                except Exception as exc:
                    last_err = f"api download failed: {exc}"
                    print(json.dumps({
                        "msg": "sj-test-vision api_download_fail",
                        "error": str(exc),
                        "path": url.split("?", 1)[0][-120:],
                        "note": api_note,
                    }))
            if not api_urls:
                last_err = f"imou_api:{api_note}"
        except Exception as exc:
            last_err = f"imou_api_error:{exc}"
            print(json.dumps({"msg": "sj-test-vision imou_api_error", "error": str(exc)}))

    # Push-embedded URLs (may race with OSS publish)
    for url in _collect_image_urls(payload):
        try:
            downloaded = _download(url)
            normalized, kind = _normalize_image_bytes(downloaded)
            if kind in ("jpeg", "image", "dhav_jpeg", "headless_jpeg") or _looks_like_image(normalized):
                return normalized, filename, f"imou_url:{kind}"
            last_err = f"downloaded non-image ({kind}, {len(normalized)} bytes)"
        except Exception as exc:
            last_err = f"push_url_failed: {exc}"
            print(json.dumps({
                "msg": "sj-test-vision push_url_fail",
                "error": str(exc),
                "path": url.split("?", 1)[0][-120:],
            }))
            continue

    # S3 object reference
    bucket = _first_present(payload, S3_BUCKET_KEYS)
    key = _first_present(payload, S3_KEY_KEYS)
    if isinstance(bucket, str) and isinstance(key, str) and bucket and key:
        data = _fetch_s3(bucket, key)
        normalized, kind = _normalize_image_bytes(data)
        return normalized, (key.split("/")[-1] or filename), f"s3:{kind}"

    if last_err:
        return None, filename, f"none:{last_err}"
    return None, filename, "none"


def _build_caption(payload: dict[str, Any], image_source: str, url_debug: dict[str, Any] | None = None) -> str:
    lines = [PIPELINE_TAG]
    skip = set(IMAGE_KEYS) | {"_files", "image_base64"}
    for key, value in payload.items():
        if key in skip or key.startswith("_"):
            continue
        if value in (None, ""):
            continue
        if key in URL_ARRAY_KEYS or key in URL_KEYS or key in ("thumbUrl", "picUrlArr", "picUrl"):
            # keep caption readable; signed OSS URLs are huge
            if isinstance(value, list) and value:
                value = f"{len(value)} url(s)"
            elif isinstance(value, str) and value.startswith("http"):
                value = value.split("?", 1)[0].rsplit("/", 1)[-1]
            elif isinstance(value, str) and value.strip() == "":
                value = "(empty)"
        if isinstance(value, (dict, list)):
            try:
                value = json.dumps(value, ensure_ascii=False)[:300]
            except Exception:
                value = str(value)[:300]
        lines.append(f"{key}: {value}")
    lines.append(f"image_source: {image_source}")
    if image_source.startswith("none") and url_debug:
        fields = url_debug.get("fields") or {}
        pic = fields.get("picUrl") or {}
        thumb = fields.get("thumbUrl") or {}
        arr = fields.get("picUrlArr") or fields.get("picUrlArray") or {}
        lines.append(
            "no_image_reason: Imou push has no signed https picture URL "
            f"(picUrl_http={pic.get('is_http')}, thumbUrl_http={thumb.get('is_http')}, "
            f"picUrlArr={arr.get('count', 0)}, harvested={url_debug.get('harvested_url_count')})"
        )
    return "\n".join(lines)[:1024]


def _telegram_api(method: str, fields: dict[str, str], files: dict[str, tuple[str, bytes]] | None = None) -> dict[str, Any]:
    if method.startswith("send"):
        fields = {**fields, "protect_content": "true"}
    url = f"{TELEGRAM_API}/{method}"
    if files:
        boundary = "----sjtestsBoundary7MA4YWxkTrZu0gW"
        body = bytearray()
        for key, value in fields.items():
            body.extend(f"--{boundary}\r\n".encode())
            body.extend(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
            body.extend(str(value).encode())
            body.extend(b"\r\n")
        for field_name, (filename, content) in files.items():
            body.extend(f"--{boundary}\r\n".encode())
            body.extend(
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode()
            )
            body.extend(b"Content-Type: application/octet-stream\r\n\r\n")
            body.extend(content)
            body.extend(b"\r\n")
        body.extend(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(
            url,
            data=bytes(body),
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
    else:
        data = urllib.parse.urlencode(fields).encode()
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )

    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Telegram API HTTP {exc.code}: {err_body}") from exc


def extract_alarm_image(payload: dict[str, Any]) -> tuple[bytes | None, str, str, dict[str, Any]]:
    """Return (image_bytes, filename, image_source, debug)."""
    image_bytes, filename, image_source = _extract_image_bytes(payload)
    url_debug = _url_field_debug(payload)
    debug = {
        "image_source": image_source,
        "image_bytes": 0 if not image_bytes else len(image_bytes),
        "filename": filename,
        "payload_keys": sorted([k for k in payload.keys() if k != "_files"]),
        "file_fields": sorted(list((payload.get("_files") or {}).keys())),
        "url_debug": url_debug,
    }
    return image_bytes, filename, image_source, debug


def _send_to_telegram(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    image_bytes, filename, image_source, debug = extract_alarm_image(payload)
    caption = _build_caption(payload, image_source, debug.get("url_debug"))

    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return {"ok": False, "skipped": True, "reason": "telegram_env_missing"}, debug

    if image_bytes:
        tg = _telegram_api(
            "sendPhoto",
            {"chat_id": str(TELEGRAM_CHAT_ID), "caption": caption},
            files={
                "photo": (
                    filename if filename.lower().endswith((".jpg", ".jpeg", ".png")) else "detection.jpg",
                    image_bytes,
                )
            },
        )
        return tg, debug

    text = caption if len(caption.splitlines()) > 1 else f"{PIPELINE_TAG} (no image found in request)"
    tg = _telegram_api("sendMessage", {"chat_id": str(TELEGRAM_CHAT_ID), "text": text[:4096]})
    return tg, debug


def process_camera_event(event: dict[str, Any], *, notify: bool = True) -> dict[str, Any]:
    """API-Gateway-compatible camera alarm processor (same logic as AWS sj-tests Lambda)."""
    try:
        content_type = _header(event or {}, "content-type")
        body = (event or {}).get("body")
        body_len = 0 if body is None else len(body)
        print(
            json.dumps(
                {
                    "msg": "sj-test-vision camera request",
                    "content_type": content_type,
                    "isBase64Encoded": bool((event or {}).get("isBase64Encoded")),
                    "body_len": body_len,
                    "query": event.get("queryStringParameters") if event else None,
                }
            )
        )

        payload = _parse_event(event or {})
        if notify:
            tg, debug = _send_to_telegram(payload)
        else:
            _image, _filename, _source, debug = extract_alarm_image(payload)
            tg = {"ok": True, "skipped": True, "reason": "visitor_card"}
        print(json.dumps({"msg": "sj-test-vision camera parsed", **debug}, default=str))
        ok = bool(tg.get("ok")) or bool(tg.get("skipped"))
        return {
            "ok": ok,
            "pipeline": "sj-test-vision",
            "resource": "camera_alarm",
            "debug": debug,
            "telegram": tg,
            "payload": payload,
        }
    except ValueError as exc:
        print(json.dumps({"msg": "sj-test-vision camera value_error", "error": str(exc)}))
        return {"ok": False, "error": str(exc), "pipeline": "sj-test-vision", "resource": "camera_alarm"}
    except Exception as exc:
        print(json.dumps({"msg": "sj-test-vision camera error", "error": str(exc)}))
        return {"ok": False, "error": str(exc), "pipeline": "sj-test-vision", "resource": "camera_alarm"}
