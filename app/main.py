"""
sj-test-vision — multi-tenant face re-ID with pose-aware association + Telegram.

Hot path (sync, no queue):
  ingest crop → embed+pose → search venue collection →
  match|create user (employee|guest) → optional associate if pose is novel →
  Telegram push
"""

from __future__ import annotations

import base64
import hmac
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from typing import Any

from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from . import admin_auth, camera_webhook, hikvision_event
from . import identity
from .embeddings import EmbedderRouter
from .face_quality import (
    GATE_CREATE as FACE_QUALITY_GATE_CREATE,
    GATE_MATCH_ASSOCIATE as FACE_QUALITY_GATE_MATCH_ASSOCIATE,
    evaluate_face_quality,
    resolve_quality_policy,
)
from . import flow_stats
from .face_thumb import (
    conditions_similar,
    encode_face_thumb,
    face_quality_score,
    gallery_metrics_from_embed,
    gallery_point_quality,
    normalize_review_jpeg,
    plan_gallery_evictions,
    point_sharpness_band,
    sharpness_band,
    thumb_looks_usable,
)
from .notify import (
    compress_telegram_jpeg,
    queue_send_visitor_card,
    send_telegram_alert,
    send_text_message,
    send_visitor_card,
    set_telegram_webhook,
)
from .store import UserStore
from .tenants import (
    TenantRegistry,
    looks_like_capture_event_id,
    normalize_device_id,
    normalize_venue_id,
)
from .gallery_migrate import promote_venue_galleries
from .hostai_arrival_bridge import (
    queue_forward_arrival_to_hostai,
    forward_low_quality_text_to_hostai,
)
from .staff_names import apply_hostai_face_links, backfill_venue_staff_names
from .vector_store import VectorStore
from .venue_segments import (
    face_collection_name,
    hostai_place_id,
    legacy_face_collections,
    normalize_product_line,
    normalize_vision_backend,
    is_horeca,
    storage_venue_id,
    uses_hostai_telegram_bridge,
    uses_vision_telegram,
)
from .visitors import (
    employee_workday_window_start,
    handle_telegram_update,
    visitor_caption,
    visitor_keyboard,
)

LOG = logging.getLogger("sj-test-vision")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

APP_NAME = "sj-test-vision"
# Door cams: pose/hood/blur often land same person ~0.40–0.50. Prefer match + Dubli
# over silent creates (Akula employee hood-up was ~0.45 vs etalon).
FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.45"))
BODY_MATCH_THRESHOLD = float(os.getenv("BODY_MATCH_THRESHOLD", "0.55"))
MAX_ASSOCIATIONS = int(os.getenv("MAX_ASSOCIATIONS_PER_USER", "12"))
MIN_POSE_DELTA_DEG = float(os.getenv("MIN_POSE_DELTA_DEG", "25"))
# Phase C: |sharpness_band(new)-band(old)| >= this ⇒ condition-novel (pose may match).
CONDITION_BAND_MIN_DELTA = int(os.getenv("CONDITION_BAND_MIN_DELTA", "1"))
AUTO_CREATE_VENUE = os.getenv("AUTO_CREATE_VENUE", "true").lower() == "true"
# Phase 1: employee detections still notify. Later: bot menu off / first-only.
NOTIFY_EMPLOYEES = os.getenv("NOTIFY_EMPLOYEES", "true").lower() == "true"
# buffalo_l cosine bands (phase 2 merge uses these; recognition match uses FACE_MATCH_THRESHOLD)
FACE_MERGE_AUTO_THRESHOLD = float(os.getenv("FACE_MERGE_AUTO_THRESHOLD", "0.70"))
FACE_MERGE_REVIEW_MIN = float(os.getenv("FACE_MERGE_REVIEW_MIN", "0.39"))
# Weak matches can still count as visits, but must not overwrite the profile avatar
# with another person's crop (false-positive gallery pollution).
FACE_AVATAR_MIN_SIM = float(os.getenv("FACE_AVATAR_MIN_SIM", "0.55"))
LOW_QUALITY_ALERT_TEXT = "Посетитель [низкое качество]"
_VISITOR_CARD_LAST: dict[tuple[str, str], float] = {}
_VISITOR_CARD_LOCK = threading.Lock()
VISITOR_CARD_COOLDOWN_SEC = float(os.getenv("VISITOR_CARD_COOLDOWN_SEC", "90"))


def _claim_visitor_card_slot(
    venue_id: str,
    user_id: str | None,
    *,
    now: float | None = None,
    cooldown_sec: float | None = None,
) -> bool:
    """At most one Telegram alert per Vision user id per cooldown, on every venue.

    Incoming captures are always recognised. This is the only alert mute, and
    it is keyed by the Vision user id, not by the camera's own face number.
    """
    uid = str(user_id or "").strip()
    if not uid:
        return True
    cooldown = max(
        0.0,
        float(VISITOR_CARD_COOLDOWN_SEC if cooldown_sec is None else cooldown_sec),
    )
    ts = float(time.time() if now is None else now)
    key = (normalize_venue_id(venue_id) or str(venue_id or ""), uid)
    with _VISITOR_CARD_LOCK:
        prev = _VISITOR_CARD_LAST.get(key)
        if prev is not None and cooldown > 0 and (ts - prev) < cooldown:
            return False
        _VISITOR_CARD_LAST[key] = ts
        return True


def _telegram_media_public_bases() -> list[str]:
    """Prefer custom domain for Telegram URL fetch; keep Cloud Run URL as backup."""
    preferred = (
        os.getenv("TELEGRAM_MEDIA_BASE_URL", "").strip().rstrip("/")
        or "https://hostai.kz"
    )
    primary = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    out: list[str] = []
    for base in (preferred, primary):
        if base and base not in out:
            out.append(base)
    return out


def _build_telegram_photo_urls(image_bytes: bytes) -> list[str]:
    raw = bytes(image_bytes or b"")
    if not raw:
        return []
    card = compress_telegram_jpeg(raw)
    if not card:
        return []
    try:
        media_token = tenants.put_telegram_media(card)
    except Exception as exc:
        LOG.warning("telegram media store failed: %s", exc)
        return []
    return [
        f"{base}/v1/telegram/media/{media_token}.jpg"
        for base in _telegram_media_public_bases()
    ]


def _notify_quality_reject(
    *,
    venue_id: str,
    camera_id: str | None,
    venue_row: dict[str, Any] | None,
    notify: bool,
    image: bytes | None = None,
) -> dict[str, Any]:
    """Send low-quality alert with the rejected frame when possible (rate-limited)."""
    if not notify:
        return {"ok": False, "skipped": True, "reason": "notify_disabled"}
    alert_mode = str((venue_row or {}).get("employee_alert_mode") or "all").lower()
    if alert_mode == "off":
        return {"ok": False, "skipped": True, "reason": "alerts_off"}

    bot_token = str((venue_row or {}).get("telegram_bot_token") or "").strip() or None
    chat_id = str((venue_row or {}).get("telegram_chat_id") or "").strip() or None
    has_vision_creds = bool(bot_token and chat_id)
    vision_tg = uses_vision_telegram(venue_row, venue_id=venue_id)
    hostai_bridge = uses_hostai_telegram_bridge(venue_row, venue_id=venue_id)

    if not vision_tg and not has_vision_creds and not hostai_bridge:
        return {
            "ok": False,
            "skipped": True,
            "reason": "horeca_bridge_no_text_channel",
        }
    # No time mute: LQ alerts fire whenever pose/sharpness/det gates reject.
    frame = bytes(image or b"")

    # Same enqueue pattern as match/create — do not block Vision ingest.
    if hostai_bridge:
        return forward_low_quality_text_to_hostai(
            place_id=hostai_place_id(venue_row, venue_id=venue_id),
            camera_id=str(camera_id or "camera"),
            text=LOW_QUALITY_ALERT_TEXT,
            image=frame or None,
        )

    if frame:
        photo_urls = _build_telegram_photo_urls(frame)
        return queue_send_visitor_card(
            image_bytes=frame,
            caption=LOW_QUALITY_ALERT_TEXT,
            reply_markup={"inline_keyboard": []},
            chat_id=chat_id,
            bot_token=bot_token,
            photo_url=photo_urls[0] if photo_urls else None,
            photo_urls=photo_urls,
        )

    return send_text_message(
        LOW_QUALITY_ALERT_TEXT,
        chat_id=chat_id,
        bot_token=bot_token,
    )


def should_update_avatar(action: str, similarity: float | None, min_sim: float = FACE_AVATAR_MIN_SIM) -> bool:
    """Seed avatar on create; only refresh on confidently matched faces."""
    if action == "create":
        return True
    if action != "match" or similarity is None:
        return False
    return float(similarity) >= float(min_sim)

app = FastAPI(title=APP_NAME, version="0.1.0")
vectors = VectorStore()
users = UserStore(
    backend=os.getenv("USER_STORE", "sqlite"),
    sqlite_path=os.getenv("USER_DB_PATH", "/tmp/sj-test-vision-users.db"),
    firestore_project=os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GCP_PROJECT"),
)
tenants = TenantRegistry(users)
embedders = EmbedderRouter()


class CropType(str, Enum):
    face = "face"
    body = "body"
    full = "full"


class UserRole(str, Enum):
    visitor = "visitor"
    guest = "guest"  # alias → visitor
    employee = "employee"


class CreateVenueRequest(BaseModel):
    venue_id: str = Field(..., min_length=1, max_length=128)
    name: str | None = None
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    product_line: str | None = None
    vision_backend: str | None = None
    hostai_slug: str | None = None
    quality_policy: dict[str, Any] | None = None
    modalities: list[CropType] = Field(default_factory=lambda: [CropType.face])
    launch_webhook: bool = True


class QualityPolicyUpdateRequest(BaseModel):
    quality_policy: dict[str, Any] = Field(default_factory=dict)


class AdminTenantUpsertRequest(BaseModel):
    """Admin creates/edits a venue, then mirrors ledger fields into the owners Sheet."""

    venue_id: str = Field(..., min_length=1, max_length=128)
    venue_name: str | None = None
    product_line: str | None = None
    vision_backend: str | None = None
    hostai_slug: str | None = None
    quality_policy: dict[str, Any] | None = None
    email: str = Field(..., min_length=3, max_length=200)
    password: str | None = None
    owner_name: str | None = None
    owner_phone: str | None = None
    city: str | None = None
    address: str | None = None
    device_id: str | None = None
    cameras_note: str | None = None
    telegram_chat_id: str | None = None
    telegram_bot: str | None = None  # @username ledger only
    telegram_bot_token: str | None = None  # retail runtime only
    active: bool = True
    timezone: str | None = "Asia/Almaty"
    notes: str | None = None
    onboarded_at: str | None = None
    launch_webhook: bool = False
    modalities: list[CropType] = Field(default_factory=lambda: [CropType.face])


class CameraCaptureRequest(BaseModel):
    """Installer notes about a lens. Recognition does not read them."""

    view: str = ""
    resolution: str = ""
    shutter: str = ""
    picture: str = ""
    light: str = ""
    note: str = ""


class UpsertCameraRequest(BaseModel):
    device_id: str = Field(..., min_length=1, max_length=128)
    venue_id: str = Field(..., min_length=1, max_length=128)
    label: str | None = None
    active: bool = True
    capture: CameraCaptureRequest | None = None


class SetRoleRequest(BaseModel):
    role: UserRole


class SetProfileRequest(BaseModel):
    display_name: str | None = Field(default=None, max_length=80)
    comment: str | None = Field(default=None, max_length=500)


class IngestRequest(BaseModel):
    venue_id: str
    camera_id: str | None = None
    crop_type: CropType = CropType.face
    image_base64: str
    filename: str | None = None
    external_event_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    # default role when creating a new identity
    default_role: UserRole = UserRole.visitor
    index_on_match: bool = True
    match_threshold: float | None = None
    notify: bool = True


class ScanDuplicatesRequest(BaseModel):
    venue_id: str | None = None
    limit_users: int = Field(default=100, ge=5, le=250)


class PromoteGalleriesRequest(BaseModel):
    venue_id: str | None = None
    dry_run: bool = False


class BackfillStaffNamesRequest(BaseModel):
    venue_id: str | None = None
    dry_run: bool = False


class SyncHostaiFaceLinksRequest(BaseModel):
    venue_id: str
    links: list[dict[str, Any]] = Field(default_factory=list)
    dry_run: bool = False
    # True means `links` is the whole active Справочник, not a partial promote.
    roster_complete: bool = False
    # Required together with an empty `links` list, so a failed sheet read
    # cannot turn every staff face into a visitor.
    allow_empty: bool = False


class ResolveReviewRequest(BaseModel):
    same: bool
    actor: str = "ops"


class MergeUsersRequest(BaseModel):
    user_a: str
    user_b: str
    actor: str = "ops"


def _collection_name(venue_id: str, crop_type: CropType) -> str:
    """Production index name: hostai_{canonical_venue}_{crop}."""
    return face_collection_name(venue_id, crop_type.value)


def _search_collections(venue_id: str, crop_type: CropType) -> list[str]:
    """Primary hostai_* collection first, then legacy sjtv_* aliases."""
    primary = _collection_name(venue_id, crop_type)
    names = [primary]
    for legacy in legacy_face_collections(venue_id, crop_type.value):
        if legacy not in names:
            names.append(legacy)
    return names


def _threshold(
    crop_type: CropType,
    override: float | None,
    *,
    policy: dict[str, Any] | None = None,
) -> float:
    if override is not None:
        return override
    if crop_type == CropType.face and policy and policy.get("match_threshold") is not None:
        return float(policy["match_threshold"])
    return FACE_MATCH_THRESHOLD if crop_type == CropType.face else BODY_MATCH_THRESHOLD


def _decode_image(image_base64: str) -> bytes:
    raw = image_base64.strip()
    if raw.startswith("data:") and "," in raw:
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=False)
    except Exception as exc:
        raise HTTPException(400, f"invalid image_base64: {exc}") from exc
    if not data:
        raise HTTPException(400, "empty image")
    return data


def _pose_distance_deg(a: dict[str, float], b: dict[str, float]) -> float:
    """Angular distance proxy across yaw/pitch/roll (degrees)."""
    keys = ("yaw", "pitch", "roll")
    acc = 0.0
    for k in keys:
        da = abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0)))
        da = min(da, 360.0 - da)
        acc += da * da
    return math.sqrt(acc)


def _should_associate(
    *,
    existing: list[dict[str, Any]],
    new_pose: dict[str, float] | None,
    index_on_match: bool,
    new_sharpness: float | None = None,
    new_quality: float | None = None,
    condition_band_min_delta: int = CONDITION_BAND_MIN_DELTA,
) -> tuple[bool, str]:
    if not index_on_match:
        return False, "index_on_match_disabled"
    if not new_pose:
        # no pose available — allow only if gallery empty-ish or under half limit
        if len(existing) == 0:
            return True, "no_pose_first"
        return False, "no_pose_skip_duplicate_risk"

    new_band = sharpness_band(new_sharpness) if new_sharpness is not None else None
    try:
        new_q = float(new_quality) if new_quality is not None else None
    except (TypeError, ValueError):
        new_q = None

    pose_similar: list[dict[str, Any]] = []
    for item in existing:
        old = item.get("pose") or {}
        if not old:
            continue
        if _pose_distance_deg(new_pose, old) < MIN_POSE_DELTA_DEG:
            pose_similar.append(item)

    if not pose_similar:
        # Cap handled by replace-weakest on the associate path (Phase B).
        if len(existing) >= MAX_ASSOCIATIONS:
            return True, "pose_novel_at_cap"
        return True, "pose_novel"

    # Pose-similar: allow only if condition is novel vs all of them and quality is strong.
    for item in pose_similar:
        if conditions_similar(
            new_band,
            point_sharpness_band(item),
            min_delta=condition_band_min_delta,
        ):
            return False, f"condition_duplicate:<{condition_band_min_delta}band"

    if new_q is None:
        return False, f"pose_too_similar:<{MIN_POSE_DELTA_DEG}deg"
    best_similar_q = max(gallery_point_quality(p) for p in pose_similar)
    if new_q + 1e-9 < best_similar_q:
        return False, (
            f"condition_weak:q_new={new_q:.4f}:q_pose={best_similar_q:.4f}"
        )

    if len(existing) >= MAX_ASSOCIATIONS:
        return True, "condition_novel_at_cap"
    return True, "condition_novel"


def _ensure_collection(venue_id: str, crop_type: CropType) -> str:
    name = _collection_name(venue_id, crop_type)
    if not vectors.collection_exists(name):
        if not AUTO_CREATE_VENUE:
            raise HTTPException(404, f"collection missing venue={venue_id} crop={crop_type}")
        vectors.ensure_collection(name, dim=embedders.dim_for(crop_type.value))
    return name


@app.on_event("startup")
def _warmup() -> None:
    # Schema first — port is already bound; heavy model load must not block readiness
    users.ensure_schema()
    tenants.ensure_schema()
    vectors.bind_firestore(users.firestore_client)
    try:
        cleared = tenants.clear_capture_event_pending_devices()
        if cleared:
            LOG.info("cleared %s capture-event pending device rows", cleared)
    except Exception as exc:
        LOG.warning("pending capture-id cleanup failed: %s", exc)

    def _bg() -> None:
        try:
            try:
                seed_res = tenants.seed_default_quality_policies(force=False)
                if seed_res.get("seeded"):
                    LOG.info("seeded default quality_policy venues=%s", seed_res["seeded"])
            except Exception as exc:
                LOG.warning("default quality_policy seed failed: %s", exc)
            started = time.time()
            embedders.warmup()
            LOG.info(
                "warmed %s in %.1fs face_backend=%s vectors=%s max_assoc=%s pose_delta=%s",
                APP_NAME,
                time.time() - started,
                embedders.status().get("face"),
                vectors.backend,
                MAX_ASSOCIATIONS,
                MIN_POSE_DELTA_DEG,
            )
        except Exception as exc:
            LOG.exception("background warmup failed: %s", exc)

    threading.Thread(target=_bg, name="sjtv-warmup", daemon=True).start()


def _internal_job_secret() -> str:
    return os.getenv("INTERNAL_JOB_SECRET", "").strip()


def _provided_internal_job_secret(request: Request) -> str:
    header = (request.headers.get("x-internal-job-secret") or "").strip()
    if header:
        return header
    auth = (request.headers.get("authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def require_internal_job(request: Request) -> None:
    """Shared-secret gate for Cloud Scheduler / ops jobs (service is publicly invokable)."""
    expected = _internal_job_secret()
    if not expected:
        raise HTTPException(503, "INTERNAL_JOB_SECRET not configured")
    provided = _provided_internal_job_secret(request)
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(401, "unauthorized")


def _has_internal_job_secret(request: Request) -> bool:
    expected = _internal_job_secret()
    provided = _provided_internal_job_secret(request)
    return bool(expected) and bool(provided) and hmac.compare_digest(provided, expected)


# Console pages and console API calls need a signed-in admin; scripts may use
# the internal job secret for the API instead.
admin_auth.install(app, machine_ok=_has_internal_job_secret)


@app.get("/startup")
def startup() -> dict[str, Any]:
    """Cloud Run startup probe. An instance gets camera frames only after this
    passes, so no frame waits behind a face model that is still loading."""
    if not embedders.status().get("warm"):
        raise HTTPException(503, "face model is loading")
    return {"ok": True, "service": APP_NAME}


@app.get("/health")
def health() -> dict[str, Any]:
    # Keep liveness cheap: no calls to other services
    return {
        "ok": True,
        "service": APP_NAME,
        "embedders": embedders.status(),
        "limits": {
            "max_associations_per_user": MAX_ASSOCIATIONS,
            "min_pose_delta_deg": MIN_POSE_DELTA_DEG,
            "face_match_threshold": FACE_MATCH_THRESHOLD,
            "gallery_quality_ranked": True,
            "gallery_replace_weakest": True,
            "gallery_condition_diversity": True,
            "condition_band_min_delta": CONDITION_BAND_MIN_DELTA,
        },
    }


@app.post("/internal/scan-duplicates")
def scan_duplicates_job(
    request: Request, body: ScanDuplicatesRequest | None = None
) -> dict[str, Any]:
    """Nightly (or on-demand) offline duplicate scan — fills FIFO review_pairs queue.

    Auth: header ``X-Internal-Job-Secret`` or ``Authorization: Bearer <INTERNAL_JOB_SECRET>``.
    Does not send Telegram; managers get pairs instantly via Дубли.
    """
    require_internal_job(request)
    req = body or ScanDuplicatesRequest()
    target = normalize_venue_id(req.venue_id) if req.venue_id else ""
    venues = tenants.list_venues()
    if target:
        venues = [v for v in venues if str(v.get("venue_id")) == target]
        if not venues:
            raw = tenants.get_venue(target)
            if not raw:
                raise HTTPException(404, f"venue not found: {target}")
            venues = [tenants._public_venue(raw)]

    started = time.time()
    results: list[dict[str, Any]] = []
    totals = {
        "auto_merged": 0,
        "enqueued": 0,
        "already_pending": 0,
        "pending": 0,
        "venues": 0,
        "errors": 0,
    }
    for venue in venues:
        venue_id = str(venue.get("venue_id") or "").strip()
        if not venue_id:
            continue
        if venue.get("active") is False:
            continue
        collection = _collection_name(venue_id, CropType.face)
        try:
            scanned = identity.scan_duplicate_pairs(
                users,
                vectors,
                venue_id=venue_id,
                collection=collection,
                limit_users=int(req.limit_users),
            )
            tenants.set_last_duplicate_scan_at(venue_id, started)
            pending_count = int(scanned.get("pending_count") or len(scanned.get("pending") or []))
            row = {
                "venue_id": venue_id,
                "ok": True,
                "auto_merged": int(scanned.get("auto_merged") or 0),
                "enqueued": int(scanned.get("enqueued") or 0),
                "already_pending": int(scanned.get("already_pending") or 0),
                "pending": pending_count,
            }
            LOG.info(
                "scan-duplicates venue=%s auto_merged=%s enqueued=%s already_pending=%s pending=%s",
                venue_id,
                row["auto_merged"],
                row["enqueued"],
                row["already_pending"],
                row["pending"],
            )
        except Exception as exc:
            LOG.exception("scan-duplicates failed venue=%s: %s", venue_id, exc)
            row = {"venue_id": venue_id, "ok": False, "error": str(exc)}
            totals["errors"] += 1
        else:
            totals["auto_merged"] += row["auto_merged"]
            totals["enqueued"] += row["enqueued"]
            totals["already_pending"] += row["already_pending"]
            totals["pending"] += row["pending"]
            totals["venues"] += 1
        results.append(row)

    return {
        "ok": totals["errors"] == 0,
        "scanned_at": started,
        "elapsed_sec": round(time.time() - started, 2),
        "limit_users": int(req.limit_users),
        "totals": totals,
        "venues": results,
    }


@app.post("/internal/promote-galleries")
def promote_galleries_job(
    request: Request, body: PromoteGalleriesRequest | None = None
) -> dict[str, Any]:
    """Rewrite sjtv_* + hostai-* import ids into canonical hostai_{venue}_face UUIDs.

    Auth: ``X-Internal-Job-Secret``.
    """
    require_internal_job(request)
    req = body or PromoteGalleriesRequest()
    fs = users.firestore_client
    if fs is None:
        raise HTTPException(503, "firestore unavailable")
    target = normalize_venue_id(req.venue_id) if req.venue_id else ""
    venues = tenants.list_venues()
    if target:
        venues = [v for v in venues if str(v.get("venue_id")) == target]
        if not venues:
            raw = tenants.get_venue(target)
            if not raw:
                raise HTTPException(404, f"venue not found: {target}")
            venues = [tenants._public_venue(raw)]
    started = time.time()
    results: list[dict[str, Any]] = []
    for venue in venues:
        venue_id = str(venue.get("venue_id") or "").strip()
        if not venue_id or venue.get("active") is False:
            continue
        try:
            row = promote_venue_galleries(
                fs,
                venue_id=venue_id,
                max_associations=MAX_ASSOCIATIONS,
                dry_run=bool(req.dry_run),
                expected_dim=int(embedders.dim_for(CropType.face.value)),
            )
            row["ok"] = True
        except Exception as exc:
            LOG.exception("promote-galleries failed venue=%s: %s", venue_id, exc)
            row = {"venue_id": venue_id, "ok": False, "error": str(exc)}
        results.append(row)
    return {
        "ok": all(bool(r.get("ok")) for r in results) if results else True,
        "elapsed_sec": round(time.time() - started, 2),
        "dry_run": bool(req.dry_run),
        "venues": results,
    }


@app.post("/internal/backfill-staff-names")
def backfill_staff_names_job(
    request: Request, body: BackfillStaffNamesRequest | None = None
) -> dict[str, Any]:
    """Fill blank employee display_name from alias docs + HostAI face_users.

    Auth: ``X-Internal-Job-Secret``.
    """
    require_internal_job(request)
    req = body or BackfillStaffNamesRequest()
    fs = users.firestore_client
    if fs is None:
        raise HTTPException(503, "firestore unavailable")
    target = normalize_venue_id(req.venue_id) if req.venue_id else ""
    venues = tenants.list_venues()
    if target:
        venues = [v for v in venues if str(v.get("venue_id")) == target]
        if not venues:
            raw = tenants.get_venue(target)
            if not raw:
                raise HTTPException(404, f"venue not found: {target}")
            venues = [tenants._public_venue(raw)]
    started = time.time()
    results: list[dict[str, Any]] = []
    for venue in venues:
        venue_id = str(venue.get("venue_id") or "").strip()
        if not venue_id or venue.get("active") is False:
            continue
        try:
            row = backfill_venue_staff_names(
                fs,
                venue_id=venue_id,
                dry_run=bool(req.dry_run),
            )
            row["ok"] = True
        except Exception as exc:
            LOG.exception("backfill-staff-names failed venue=%s: %s", venue_id, exc)
            row = {"venue_id": venue_id, "ok": False, "error": str(exc)}
        results.append(row)
    return {
        "ok": all(bool(r.get("ok")) for r in results) if results else True,
        "elapsed_sec": round(time.time() - started, 2),
        "dry_run": bool(req.dry_run),
        "venues": results,
    }


@app.post("/internal/sync-hostai-face-links")
def sync_hostai_face_links_job(
    request: Request, body: SyncHostaiFaceLinksRequest
) -> dict[str, Any]:
    """Apply the HoReCa staff directory onto Vision faces.

    Auth: ``X-Internal-Job-Secret``. HostAI Core posts this after a successful
    Справочник import. ``roster_complete`` retires faces that are no longer
    active employees. Admin and Analytics read the resulting role; they do
    not keep a second staff flag.
    """
    require_internal_job(request)
    venue_id = normalize_venue_id(body.venue_id)
    if not venue_id:
        raise HTTPException(400, "venue_id required")
    venue = tenants.get_venue(venue_id)
    if venue is None:
        raise HTTPException(404, f"venue not found: {venue_id}")
    if body.roster_complete and not is_horeca(venue, venue_id=venue_id):
        raise HTTPException(400, "roster_complete applies to HoReCa venues only")
    started = time.time()
    stats = apply_hostai_face_links(
        users,
        venue_id=venue_id,
        links=list(body.links or []),
        dry_run=bool(body.dry_run),
        roster_complete=bool(body.roster_complete),
        allow_empty=bool(body.allow_empty),
    )
    if stats.get("refused"):
        stats["ok"] = False
        stats["elapsed_sec"] = round(time.time() - started, 2)
        return stats
    stats["ok"] = True
    stats["elapsed_sec"] = round(time.time() - started, 2)
    return stats


@app.get("/ready")
def ready() -> dict[str, Any]:
    v = vectors.ping()
    u = users.ping()
    ok = bool(v.get("ok")) and bool(u.get("ok"))
    return {"ok": ok, "service": APP_NAME, "vectors": v, "users": u, "embedders": embedders.status()}


def _public_base_url(request: Request) -> str:
    configured = os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if configured:
        return configured
    return str(request.base_url).rstrip("/")


def _role_value(role: UserRole | str) -> str:
    value = role.value if isinstance(role, UserRole) else str(role)
    return "visitor" if value == "guest" else value


@app.post("/v1/venues")
def create_venue(req: CreateVenueRequest, request: Request) -> dict[str, Any]:
    line = normalize_product_line(req.product_line, venue_id=req.venue_id)
    backend = normalize_vision_backend(
        req.vision_backend, product_line=line, venue_id=req.venue_id
    )
    venue = tenants.upsert_venue(
        venue_id=req.venue_id,
        name=req.name or req.venue_id,
        telegram_bot_token=req.telegram_bot_token,
        telegram_chat_id=req.telegram_chat_id,
        product_line=line,
        vision_backend=backend,
        hostai_slug=req.hostai_slug,
        quality_policy=req.quality_policy,
    )
    created = []
    for modality in req.modalities:
        name = _collection_name(venue["venue_id"], modality)
        vectors.ensure_collection(name, dim=embedders.dim_for(modality.value))
        created.append(name)
    webhook = None
    # HoReCa bots + Sheet sync stay on fast-api-backend — never steal their webhook.
    if (
        req.launch_webhook
        and uses_vision_telegram(venue)
        and venue.get("telegram_bot_token")
        and venue.get("telegram_webhook_secret")
    ):
        url = f"{_public_base_url(request)}/v1/telegram/webhook/{venue['venue_id']}"
        webhook = set_telegram_webhook(
            bot_token=str(venue["telegram_bot_token"]),
            webhook_url=url,
            secret_token=str(venue["telegram_webhook_secret"]),
        )
    return {
        "ok": True,
        "venue": tenants._public_venue(venue),
        "collections": created,
        "webhook": webhook,
    }


@app.get("/v1/venues")
def list_venues() -> dict[str, Any]:
    return {"ok": True, "venues": tenants.list_venues()}


@app.get("/v1/venues/{venue_id}")
def get_venue(venue_id: str, request: Request) -> dict[str, Any]:
    """Venue name and settings for the owner dashboard, which sends the dashboard key.

    The camera list is added only for a signed-in admin or a script with the
    internal job key: a camera's device id is all a sender needs to post
    frames into the venue, so it is never given to anyone else.
    """
    is_admin = bool(admin_auth.session_from_request(request)) or _has_internal_job_secret(request)
    if not is_admin:
        _check_dashboard_key(request)
    venue = tenants.get_venue(venue_id)
    if not venue:
        raise HTTPException(404, "venue not found")
    out = {
        "ok": True,
        "venue": tenants._public_venue(venue),
        "effective_quality_policy": resolve_quality_policy(
            venue.get("quality_policy"),
            default_match_threshold=FACE_MATCH_THRESHOLD,
        ),
    }
    if is_admin:
        out["cameras"] = tenants.list_cameras(venue_id)
    return out


@app.patch("/v1/venues/{venue_id}/quality-policy")
def update_venue_quality_policy(
    venue_id: str, req: QualityPolicyUpdateRequest
) -> dict[str, Any]:
    venue = tenants.set_quality_policy(venue_id, req.quality_policy)
    if not venue:
        raise HTTPException(404, "venue not found")
    return {
        "ok": True,
        "venue": tenants._public_venue(venue),
        "effective_quality_policy": resolve_quality_policy(
            venue.get("quality_policy"),
            default_match_threshold=FACE_MATCH_THRESHOLD,
        ),
    }


@app.post("/v1/cameras")
def upsert_camera(req: UpsertCameraRequest) -> dict[str, Any]:
    try:
        camera = tenants.upsert_camera(
            device_id=req.device_id,
            venue_id=req.venue_id,
            label=req.label or "",
            active=req.active,
            capture=None if req.capture is None else req.capture.model_dump(),
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True, "camera": camera}


@app.get("/v1/cameras")
def list_cameras(venue_id: str | None = None) -> dict[str, Any]:
    return {"ok": True, "cameras": tenants.list_cameras(venue_id)}


@app.delete("/v1/cameras/{device_id}")
def delete_camera(device_id: str) -> dict[str, Any]:
    ok = tenants.delete_camera(device_id)
    if not ok:
        raise HTTPException(404, "camera not found")
    return {"ok": True}


@app.get("/v1/pending-devices")
def list_pending_devices() -> dict[str, Any]:
    return {"ok": True, "devices": tenants.list_pending_devices()}


@app.delete("/v1/pending-devices/{device_id}")
def dismiss_pending_device(device_id: str) -> dict[str, Any]:
    ok = tenants.clear_pending_device(device_id)
    if not ok:
        raise HTTPException(404, "pending device not found")
    return {"ok": True}


@app.post("/v1/venues/{venue_id}/launch")
def launch_venue_bot(venue_id: str, request: Request) -> dict[str, Any]:
    venue = tenants.get_venue(venue_id)
    if not venue:
        raise HTTPException(404, "venue not found")
    if not uses_vision_telegram(venue):
        raise HTTPException(
            400,
            "Telegram delivery uses the HostAI guest-arrival bridge; "
            "do not launch sj-test-vision webhooks for Vision venues",
        )
    token = str(venue.get("telegram_bot_token") or "").strip()
    secret = str(venue.get("telegram_webhook_secret") or "").strip()
    if not token or not secret:
        raise HTTPException(400, "telegram bot token and webhook secret required")
    url = f"{_public_base_url(request)}/v1/telegram/webhook/{venue['venue_id']}"
    webhook = set_telegram_webhook(bot_token=token, webhook_url=url, secret_token=secret)
    return {"ok": bool(webhook.get("ok")), "webhook_url": url, "telegram": webhook}


def _ops_public_user(
    row: dict[str, Any] | None,
    *,
    etalon_count: int | None = None,
    user_id: str | None = None,
) -> dict[str, Any] | None:
    if not row:
        return None
    face = users.face_bytes(row)
    uid = str(user_id or row.get("user_id") or "").strip()
    short = str(row.get("short_key") or "").strip()
    if not short and uid:
        short = uid.replace("-", "").lower()[:8]
    out = {
        "user_id": uid or None,
        "short_key": short,
        "display_name": row.get("display_name") or "",
        "comment": row.get("comment") or "",
        "role": row.get("role") or "visitor",
        "face_quality": float(row.get("face_quality") or 0.0),
        "has_face": bool(face),
        "face_usable": thumb_looks_usable(face),
        "gender": row.get("gender") or "",
        "age_range": row.get("age_range") or "",
        "merged_into": row.get("merged_into") or "",
        "updated_at": row.get("updated_at"),
        "created_at": row.get("created_at"),
    }
    if etalon_count is not None:
        out["etalon_count"] = int(etalon_count)
    return out


def _ops_etalon_count(venue_id: str, user_id: str) -> int:
    """Gallery face vectors (etalons) for this identity in the venue face collection."""
    if not user_id:
        return 0
    collection = _collection_name(venue_id, CropType.face)
    try:
        return len(
            vectors.list_user_points(
                collection, user_id, limit=max(MAX_ASSOCIATIONS + 5, 24)
            )
        )
    except Exception:
        LOG.warning("etalon_count failed venue=%s user=%s", venue_id, user_id, exc_info=True)
        return 0


def _ops_etalon_counts(venue_id: str, user_ids: list[str]) -> dict[str, int]:
    """Gallery sizes for a page of people. Each one is a network read, so they
    run side by side instead of one after another."""
    wanted = list(dict.fromkeys(uid for uid in user_ids if uid))
    if not wanted:
        return {}
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="sjtv-etalons") as pool:
        counts = pool.map(lambda uid: _ops_etalon_count(venue_id, uid), wanted)
        return dict(zip(wanted, counts))


def _follow_merged_user(
    venue_id: str, user_id: str
) -> tuple[str, dict[str, Any] | None]:
    """Walk merged_into to the live profile (stops on a cycle)."""
    seen: set[str] = set()
    current = str(user_id or "").strip()
    row: dict[str, Any] | None = None
    while current and current not in seen:
        seen.add(current)
        row = users.get(venue_id, current)
        if not row:
            return current, None
        nxt = str(row.get("merged_into") or "").strip()
        if not nxt or nxt == current:
            return current, row
        current = nxt
    return str(user_id or "").strip(), users.get(venue_id, user_id)


def _resolve_venue_user(venue_id: str, query: str) -> dict[str, Any] | None:
    """Resolve full UUID or short_key (8 hex) within a venue.

    Merged-away ids still resolve: search returns the survivor.
    """
    raw = str(query or "").strip()
    if not raw:
        return None
    row = users.get(venue_id, raw)
    if row:
        _live_id, live = _follow_merged_user(venue_id, str(row.get("user_id") or raw))
        return live or row
    short = users.find_by_short_key(venue_id, raw)
    if short:
        _live_id, live = _follow_merged_user(
            venue_id, str(short.get("user_id") or "")
        )
        return live or short
    cleaned = raw.replace("-", "").lower()
    if len(cleaned) >= 8:
        short = users.find_by_short_key(venue_id, cleaned[:8])
        if short:
            _live_id, live = _follow_merged_user(
                venue_id, str(short.get("user_id") or "")
            )
            return live or short
        # Telegram HoReCa key is user_id[:8], which can differ from short_key.
        by_id = users.find_by_user_id_prefix(venue_id, cleaned[:8])
        if by_id:
            _live_id, live = _follow_merged_user(
                venue_id, str(by_id.get("user_id") or "")
            )
            return live or by_id
    return None


# Etalon crops live on every gallery vector so /admin can audit mixed-person IDs.
ETALON_THUMB_MAX_B64 = int(os.getenv("ETALON_THUMB_MAX_B64", "24000"))


def _gallery_thumb_b64(image: bytes, embed_meta: dict[str, Any] | None) -> str:
    """Always produce a JPEG thumb for a gallery etalon (required architecture).

    Tries face crop, then roomier crop, then full-frame downscale. Returns ""
    only if the source image cannot be decoded at all.
    """
    meta = embed_meta if isinstance(embed_meta, dict) else {}
    bbox = meta.get("bbox") if isinstance(meta.get("bbox"), list) else None
    attempts = (
        {"bbox": bbox, "max_side": 192, "max_b64": ETALON_THUMB_MAX_B64, "full_frame": False},
        {"bbox": bbox, "max_side": 240, "max_b64": ETALON_THUMB_MAX_B64, "full_frame": False},
        {"bbox": None, "max_side": 192, "max_b64": ETALON_THUMB_MAX_B64, "full_frame": True},
        {"bbox": None, "max_side": 128, "max_b64": ETALON_THUMB_MAX_B64, "full_frame": True},
    )
    for opts in attempts:
        thumb = encode_face_thumb(image, opts["bbox"], max_side=int(opts["max_side"]), max_b64=int(opts["max_b64"]), full_frame=bool(opts["full_frame"]))
        if thumb:
            return base64.b64encode(thumb).decode("ascii")
    LOG.error("gallery etalon thumb encode failed — face vector would be blind in /admin")
    return ""


def _face_gallery_payload(
    *,
    venue_id: str,
    user_id: str,
    camera_id: str | None,
    crop_type: CropType,
    filename: str | None,
    external_event_id: str | None,
    metadata: dict[str, Any] | None,
    pose: Any,
    source: str,
    image: bytes,
    embed_meta: dict[str, Any] | None,
    gallery_meta: dict[str, Any],
) -> dict[str, Any]:
    """Canonical face-gallery point payload — always includes etalon thumb_b64 when possible."""
    thumb_b64 = _gallery_thumb_b64(image, embed_meta)
    payload: dict[str, Any] = {
        "user_id": user_id,
        "venue_id": venue_id,
        "camera_id": camera_id,
        "crop_type": crop_type.value,
        "filename": filename,
        "external_event_id": external_event_id,
        "metadata": metadata,
        "pose": pose,
        "source": source,
        **gallery_meta,
    }
    if thumb_b64:
        payload["thumb_b64"] = thumb_b64
        payload["has_etalon_thumb"] = True
    else:
        payload["has_etalon_thumb"] = False
    return payload


def _pose_brief(pose: Any) -> dict[str, float] | None:
    if not isinstance(pose, dict):
        return None
    out: dict[str, float] = {}
    for key in ("yaw", "pitch", "roll"):
        try:
            if pose.get(key) is not None:
                out[key] = round(float(pose[key]), 1)
        except (TypeError, ValueError):
            continue
    return out or None


def _ops_etalon_entries(
    venue_id: str,
    user_id: str,
    *,
    has_profile_face: bool = False,
) -> list[dict[str, Any]]:
    collection = _collection_name(venue_id, CropType.face)
    points = vectors.list_user_points(
        collection, user_id, limit=max(MAX_ASSOCIATIONS + 5, 24)
    )
    out: list[dict[str, Any]] = []
    for pt in points:
        payload = pt.get("payload") if isinstance(pt.get("payload"), dict) else {}
        has_thumb = bool(str(payload.get("thumb_b64") or "").strip())
        pid = str(pt.get("id") or "")
        # Legacy gallery points only stored the vector — serve profile avatar as
        # a fallback so /admin isn't an empty grid (unique crops need thumb_b64).
        if has_thumb and pid:
            image_url = f"/v1/admin/venues/{venue_id}/users/{user_id}/etalons/{pid}.jpg"
            image_is_fallback = False
        elif has_profile_face and pid:
            image_url = f"/v1/admin/venues/{venue_id}/users/{user_id}/etalons/{pid}.jpg"
            image_is_fallback = True
        else:
            image_url = None
            image_is_fallback = False
        q = float(pt.get("face_quality") or 0.0)
        if q <= 0:
            try:
                q = float(payload.get("face_quality") or payload.get("det_score") or 0.0)
            except (TypeError, ValueError):
                q = 0.0
        out.append(
            {
                "point_id": pid,
                "face_quality": q,
                "pose": _pose_brief(pt.get("pose") or payload.get("pose")),
                "associated_at": pt.get("associated_at"),
                "source": payload.get("source") or "",
                "has_thumb": has_thumb,
                "image_is_fallback": image_is_fallback,
                "image_url": image_url,
            }
        )
    return out


def _ops_nearest_neighbors(
    venue_id: str,
    user_id: str,
    *,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Top other identities by best cosine to any of this user's gallery vectors."""
    collection = _collection_name(venue_id, CropType.face)
    points = vectors.list_user_points(
        collection, user_id, limit=5, with_vectors=True
    )
    best: dict[str, float] = {}
    probes = [pt.get("vector") for pt in points if pt.get("vector")]
    galleries = _search_collections(venue_id, CropType.face)
    # One search per etalon; they run together because each is a network call.
    with ThreadPoolExecutor(max_workers=5, thread_name_prefix="sjtv-neighbors") as pool:
        found = list(pool.map(lambda vec: vectors.search_across(galleries, vec, limit=24), probes))
    for hits in found:
        for hit in hits:
            payload = hit.get("payload") or {}
            other = str(payload.get("user_id") or payload.get("person_id") or "")
            if not other or other == user_id:
                continue
            score = float(hit.get("score") or 0.0)
            prev = best.get(other)
            if prev is None or score > prev:
                best[other] = score
    ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)[:limit]
    neighbors: list[dict[str, Any]] = []
    for other_id, score in ranked:
        row = users.get(venue_id, other_id)
        if row and row.get("merged_into"):
            continue
        profile = _ops_public_user(
            row or {"user_id": other_id},
            etalon_count=_ops_etalon_count(venue_id, other_id),
        )
        neighbors.append(
            {
                "score": round(float(score), 6),
                "user": profile,
                "face_url": (
                    f"/v1/admin/venues/{venue_id}/users/{other_id}/face.jpg"
                    if profile and profile.get("has_face")
                    else None
                ),
            }
        )
    return neighbors


@app.get("/v1/admin/sheet-tenants")
def ops_sheet_tenants(force: bool = False) -> dict[str, Any]:
    """Tenant Management sheet rows for /admin venue picker context."""
    from .sheet_tenants import fetch_tenant_rows

    return fetch_tenant_rows(force=force)


# Where HostAI Core's own web pages are served. Admin links to them for the
# venue settings Core owns (staff sheet, schedule layout, opening hours, bot).
HOSTAI_CORE_WEB_URL = os.getenv("HOSTAI_CORE_WEB_URL", "http://35.244.54.180").strip().rstrip("/")


def _signed_in_admin(request: Request) -> dict[str, Any]:
    session = admin_auth.session_from_request(request) or {}
    return {"email": session.get("email"), "name": session.get("name")}


@app.get("/v1/admin/overview")
def ops_overview(request: Request, fresh: bool = False) -> dict[str, Any]:
    """Everything the /admin venue list shows, in one answer.

    The page used to make one call per venue, one after another, each waiting
    its turn behind camera frames. ``fresh`` re-reads the owners sheet first;
    the page asks for that right after it has saved something.
    """
    from .sheet_tenants import fetch_tenant_rows

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="sjtv-overview") as pool:
        venues_job = pool.submit(tenants.list_venues)
        sheet_job = pool.submit(fetch_tenant_rows, force=fresh, allow_stale=not fresh)
        flow_job = pool.submit(
            flow_stats.snapshot,
            fs=_flow_fs(),
        )
        cameras = tenants.list_cameras()
        pending = tenants.list_pending_devices(
            mapped_device_ids=[str(camera.get("device_id") or "") for camera in cameras]
        )
        venue_rows = venues_job.result()
        sheet = sheet_job.result()
        try:
            flow = flow_job.result()
        except Exception:
            LOG.warning("overview flow snapshot failed", exc_info=True)
            flow = {
                "day": flow_stats.almaty_day(),
                "tz": "Asia/Almaty",
                "day_open": "06:00",
                "counts_from": "",
                "total": 0,
                "venues": [],
                "endpoints": {},
                "gates": {},
                "finals": {},
                "links": [],
            }
    for venue in venue_rows:
        venue["effective_quality_policy"] = resolve_quality_policy(
            venue.get("quality_policy"),
            default_match_threshold=FACE_MATCH_THRESHOLD,
        )
    names = {
        str(v.get("venue_id") or ""): str(v.get("name") or v.get("venue_id") or "")
        for v in venue_rows
    }
    if flow.get("venues"):
        for node in flow["venues"]:
            node["label"] = names.get(node.get("id"), node.get("label") or node.get("id"))
    return {
        "ok": True,
        "admin": _signed_in_admin(request),
        "venues": venue_rows,
        "sheet": sheet,
        "cameras": cameras,
        "pending_devices": pending,
        "core_web_url": HOSTAI_CORE_WEB_URL,
        "flow": flow,
    }


@app.post("/v1/admin/tenants")
def ops_upsert_tenant(req: AdminTenantUpsertRequest, request: Request) -> dict[str, Any]:
    """Admin create/edit venue → Firestore runtime + push ledger row into Google Sheet."""
    from datetime import date

    from .sheet_tenants import upsert_tenant_ledger

    line = normalize_product_line(req.product_line, venue_id=req.venue_id)
    backend = normalize_vision_backend(
        req.vision_backend, product_line=line, venue_id=req.venue_id
    )
    name = (req.venue_name or req.venue_id).strip()
    # HoReCa must not steal VM Telegram; retail may set runtime token/chat.
    tg_token = None if line == "horeca" else req.telegram_bot_token
    tg_chat = "" if line == "horeca" else (req.telegram_chat_id or "")
    venue = tenants.upsert_venue(
        venue_id=req.venue_id,
        name=name,
        telegram_bot_token=tg_token if tg_token is not None else ("" if line == "horeca" else None),
        telegram_chat_id=tg_chat if line == "horeca" else (req.telegram_chat_id if req.telegram_chat_id is not None else None),
        active=req.active,
        product_line=line,
        vision_backend=backend,
        hostai_slug=req.hostai_slug,
        quality_policy=req.quality_policy,
    )
    for modality in req.modalities:
        vectors.ensure_collection(
            _collection_name(venue["venue_id"], modality),
            dim=embedders.dim_for(modality.value),
        )
    webhook = None
    if (
        req.launch_webhook
        and line != "horeca"
        and uses_vision_telegram(venue)
        and venue.get("telegram_bot_token")
        and venue.get("telegram_webhook_secret")
    ):
        url = f"{_public_base_url(request)}/v1/telegram/webhook/{venue['venue_id']}"
        webhook = set_telegram_webhook(
            bot_token=str(venue["telegram_bot_token"]),
            webhook_url=url,
            secret_token=str(venue["telegram_webhook_secret"]),
        )
    sheet_fields = {
        "venue_id": venue["venue_id"],
        "venue_name": name,
        "email": req.email.strip().lower(),
        "password": req.password,
        "owner_name": req.owner_name,
        "owner_phone": req.owner_phone,
        "city": req.city,
        "address": req.address,
        "device_id": req.device_id,
        "cameras_note": req.cameras_note,
        "telegram_chat_id": req.telegram_chat_id,
        "telegram_bot": req.telegram_bot,
        "active": "true" if req.active else "false",
        "timezone": req.timezone or "Asia/Almaty",
        "notes": req.notes
        or (
            f"product_line={line} vision_backend={backend}"
            + (" · HoReCa Telegram via HostAI bridge" if line == "horeca" and backend == "sj-test-vision" else "")
            + (" · HoReCa runtime on VM" if line == "horeca" and backend != "sj-test-vision" else "")
        ),
        "onboarded_at": req.onboarded_at or date.today().isoformat(),
    }
    try:
        sheet = upsert_tenant_ledger(sheet_fields)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        LOG.exception("admin tenant sheet upsert failed")
        raise HTTPException(502, f"sheet sync failed: {exc}") from exc
    return {
        "ok": True,
        "venue": tenants._public_venue(venue),
        "sheet": sheet.get("row"),
        "sheet_created": bool(sheet.get("created")),
        "webhook": webhook,
        "product_line": line,
    }


@app.post("/v1/admin/sheet-tenants/upload")
async def ops_sheet_tenants_upload(request: Request) -> dict[str, Any]:
    """Optional bulk CSV import — primary writes are Admin → Sheet via /v1/admin/tenants."""
    from .sheet_tenants import upload_tenant_csv

    content_type = (request.headers.get("content-type") or "").lower()
    text = ""
    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file") or form.get("csv")
        if upload is None:
            raise HTTPException(400, "multipart field 'file' required")
        raw = await upload.read()  # type: ignore[union-attr]
        text = raw.decode("utf-8-sig", errors="replace")
    else:
        body = await request.body()
        text = body.decode("utf-8-sig", errors="replace")
    if not text.strip():
        raise HTTPException(400, "empty CSV")
    try:
        result = upload_tenant_csv(text)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        LOG.exception("sheet upload failed")
        raise HTTPException(502, f"sheet upload failed: {exc}") from exc
    return {
        "ok": True,
        "sheet_id": result.get("sheet_id"),
        "rows_written": result.get("rows_written"),
        "rows": result.get("rows") or [],
    }


@app.get("/v1/admin/venues/{venue_id}/context")
def ops_venue_context(venue_id: str) -> dict[str, Any]:
    """Venue-scoped debug bundle: sheet ledger, cameras, last frames, scan meta."""
    from .sheet_tenants import row_for_venue

    vid = normalize_venue_id(venue_id)
    venue = tenants.get_venue(vid)
    if not venue:
        raise HTTPException(404, "venue not found")
    cameras = [c for c in tenants.list_cameras() if str(c.get("venue_id")) == vid]
    pending = tenants.list_pending_devices()
    reject = tenants.get_last_reject(include_image=False) or {}
    if reject and str(reject.get("venue_id") or "") not in {"", vid}:
        reject = {}
    event = tenants.get_last_event(vid, include_image=False) or {}
    sheet = row_for_venue(vid)
    pending_pairs = identity.pairs_above_review_min(
        users.list_review_pairs(vid, status="pending", limit=200)
    )
    return {
        "ok": True,
        "venue": tenants._public_venue(venue),
        "effective_quality_policy": resolve_quality_policy(
            venue.get("quality_policy"),
            default_match_threshold=FACE_MATCH_THRESHOLD,
        ),
        "sheet": sheet,
        "cameras": cameras,
        "pending_devices": pending,
        "last_reject": {k: v for k, v in reject.items() if k != "image"} if reject else None,
        "last_event": {k: v for k, v in event.items() if k != "image"} if event else None,
        "review": {
            "pending_count": len(pending_pairs),
            "last_duplicate_scan_at": (tenants._public_venue(venue) or {}).get(
                "last_duplicate_scan_at"
            ),
        },
    }


@app.get("/v1/admin/venues/{venue_id}/last-event.jpg")
def ops_last_event_image(venue_id: str) -> Response:
    event = tenants.get_last_event(normalize_venue_id(venue_id), include_image=True)
    raw = (event or {}).get("image") if event else None
    if not raw:
        raise HTTPException(404, "no last event image")
    return Response(content=raw, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/v1/admin/venues/{venue_id}/recent-events")
def ops_recent_events(venue_id: str, limit: int = 10) -> dict[str, Any]:
    """Last N pipeline frames for venue debugging (match / create / reject)."""
    vid = normalize_venue_id(venue_id)
    if not tenants.get_venue(vid):
        raise HTTPException(404, "venue not found")
    rows = tenants.list_pipeline_events(vid, limit=limit, include_image=False)
    # Enrich older events that lack role/name so /admin can debug merge/delete faster.
    enriched: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        uid = str(item.get("user_id") or "").strip()
        if uid and (
            not str(item.get("display_name") or "").strip()
            or not str(item.get("role") or "").strip()
        ):
            profile = users.get(vid, uid) or {}
            if not str(item.get("display_name") or "").strip():
                item["display_name"] = str(profile.get("display_name") or "")
            if not str(item.get("role") or "").strip():
                item["role"] = str(profile.get("role") or "visitor")
            if not str(item.get("short_key") or "").strip():
                item["short_key"] = str(profile.get("short_key") or "")
        enriched.append(item)
    return {"ok": True, "venue_id": vid, "events": enriched, "count": len(enriched)}


@app.get("/v1/admin/venues/{venue_id}/recent-events/{event_id}.jpg")
def ops_recent_event_image(venue_id: str, event_id: str) -> Response:
    row = tenants.get_pipeline_event(
        normalize_venue_id(venue_id), event_id, include_image=True
    )
    raw = (row or {}).get("image") if row else None
    if not raw:
        raise HTTPException(404, "event image not found")
    # A frame never changes once stored, so the browser may keep it.
    return Response(
        content=raw, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"}
    )


@app.get("/v1/admin/venues/{venue_id}/last-reject.jpg")
def ops_last_reject_image(venue_id: str) -> Response:
    stored = tenants.get_last_reject(include_image=True)
    if not stored or str(stored.get("venue_id") or "") != normalize_venue_id(venue_id):
        raise HTTPException(404, "no last reject for venue")
    raw = stored.get("image")
    if not raw:
        raise HTTPException(404, "no reject image")
    return Response(content=raw, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/v1/admin/venues/{venue_id}/users/{user_id}/face.jpg")
def ops_user_face(venue_id: str, user_id: str, v: str | None = None) -> Response:
    """Profile photo. ``v`` is the profile's last-change time: the page sends it
    so the address changes when the photo does, and the browser can keep the
    picture in between instead of fetching it on every update of the page."""
    row = users.get(normalize_venue_id(venue_id), user_id)
    if not row:
        raise HTTPException(404, "user not found")
    raw = users.face_bytes(row)
    if not raw:
        raise HTTPException(404, "no face")
    # Legacy hairline thumbs → square letterbox so the ops queue is readable.
    normalized = normalize_review_jpeg(raw, size=320) or raw
    return Response(
        content=normalized,
        media_type="image/jpeg",
        headers={"Cache-Control": f"private, max-age={300 if v else 15}"},
    )


@app.get("/v1/admin/venues/{venue_id}/users/{user_id}/etalons/{point_id}.jpg")
def ops_user_etalon_face(venue_id: str, user_id: str, point_id: str) -> Response:
    vid = normalize_venue_id(venue_id)
    collection = _collection_name(vid, CropType.face)
    points = vectors.list_user_points(
        collection, user_id, limit=max(MAX_ASSOCIATIONS + 5, 24)
    )
    target = next((p for p in points if str(p.get("id")) == str(point_id)), None)
    if not target:
        raise HTTPException(404, "etalon not found")
    payload = target.get("payload") if isinstance(target.get("payload"), dict) else {}
    raw_b64 = str(payload.get("thumb_b64") or "").strip()
    raw: bytes | None = None
    if raw_b64:
        try:
            raw = base64.b64decode(raw_b64)
        except Exception:
            raw = None
    if not raw:
        # Pre-thumb gallery vectors: fall back to profile avatar so ops can still show a face.
        row = users.get(vid, user_id) or {}
        raw = users.face_bytes(row)
    if not raw:
        raise HTTPException(404, "etalon thumb missing")
    normalized = normalize_review_jpeg(raw, size=320) or raw
    return Response(
        content=normalized,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=30"},
    )


@app.get("/v1/admin/venues/{venue_id}/identity-lookup")
def ops_identity_lookup(
    venue_id: str,
    q: str,
    neighbors: int = 5,
) -> dict[str, Any]:
    """Search by user UUID or short_key → profile, etalon thumbs, top similar ids."""
    vid = normalize_venue_id(venue_id)
    if not tenants.get_venue(vid):
        raise HTTPException(404, "venue not found")
    query = str(q or "").strip()
    if not query:
        raise HTTPException(400, "q required")
    row = _resolve_venue_user(vid, query)
    if not row:
        raise HTTPException(404, "user not found")
    uid = str(row.get("user_id") or "")
    profile = _ops_public_user(row)
    has_face = bool(profile and profile.get("has_face"))
    etalons = _ops_etalon_entries(vid, uid, has_profile_face=has_face)
    if profile is not None:
        profile["etalon_count"] = len(etalons)
    near = _ops_nearest_neighbors(
        vid, uid, limit=max(1, min(int(neighbors), 10))
    )
    with_unique = sum(1 for e in etalons if e.get("has_thumb"))
    return {
        "ok": True,
        "venue_id": vid,
        "query": query,
        "user": profile,
        "face_url": (
            f"/v1/admin/venues/{vid}/users/{uid}/face.jpg" if has_face else None
        ),
        "etalons": etalons,
        "etalons_with_unique_thumb": with_unique,
        "neighbors": near,
    }


@app.get("/v1/admin/venues/{venue_id}/staff")
def ops_list_staff(venue_id: str, limit: int = 100) -> dict[str, Any]:
    """Staff list: role=employee face ids (one identity; name primary, short_key debug)."""
    vid = normalize_venue_id(venue_id)
    if not tenants.get_venue(vid):
        raise HTTPException(404, "venue not found")
    limit = max(1, min(int(limit), 500))
    staff_rows = users.list_staff(vid, limit=limit)
    etalon_counts = _ops_etalon_counts(
        vid, [str(row.get("user_id") or "").strip() for row in staff_rows]
    )
    enriched: list[dict[str, Any]] = []
    for row in staff_rows:
        uid = str(row.get("user_id") or "").strip()
        if not uid:
            continue
        has_face = bool(row.get("has_face"))
        if not has_face:
            profile = users.get(vid, uid)
            has_face = bool(str((profile or {}).get("last_face_b64") or "").strip())
        enriched.append(
            {
                "user_id": uid,
                "short_key": row.get("short_key") or "",
                "display_name": row.get("display_name") or "",
                "role": "employee",
                "etalon_count": etalon_counts.get(uid, 0),
                "has_face": has_face,
                "face_url": (
                    f"/v1/admin/venues/{vid}/users/{uid}/face.jpg" if has_face else None
                ),
                "updated_at": row.get("updated_at"),
            }
        )
    return {"ok": True, "venue_id": vid, "total": len(enriched), "staff": enriched}


@app.get("/v1/admin/venues/{venue_id}/review-pairs")
def ops_list_review_pairs(
    venue_id: str,
    status: str = "pending",
    limit: int = 8,
    offset: int = 0,
    order: str = "score_desc",
) -> dict[str, Any]:
    """Batch of Дубли pairs for /admin (same queue as Telegram)."""
    vid = normalize_venue_id(venue_id)
    if not tenants.get_venue(vid):
        raise HTTPException(404, "venue not found")
    limit = max(1, min(int(limit), 20))
    offset = max(0, int(offset))
    pairs = users.list_review_pairs(vid, status=status or "pending", limit=500)
    if (status or "pending") == "pending":
        pairs = identity.pairs_above_review_min(pairs)
    mode = str(order or "score_desc").strip().lower()
    if mode in {"score", "score_desc", "highest", "high"}:
        mode = "score_desc"
        pairs.sort(key=lambda row: float(row.get("score") or 0), reverse=True)
    elif mode in {"score_asc", "lowest", "low"}:
        mode = "score_asc"
        pairs.sort(key=lambda row: float(row.get("score") or 0))
    else:
        mode = "fifo"
        # keep store FIFO (oldest first) for Telegram-compatible order
    total = len(pairs)
    page = pairs[offset : offset + limit]
    etalon_counts = _ops_etalon_counts(
        vid, [str(pair.get(side) or "") for pair in page for side in ("user_a", "user_b")]
    )
    enriched = []
    for pair in page:
        uid_a = str(pair.get("user_a") or "")
        uid_b = str(pair.get("user_b") or "")
        user_a = users.get(vid, uid_a)
        user_b = users.get(vid, uid_b)
        enriched.append(
            {
                **pair,
                "user_a_profile": _ops_public_user(
                    user_a, etalon_count=etalon_counts.get(uid_a, 0), user_id=uid_a
                ),
                "user_b_profile": _ops_public_user(
                    user_b, etalon_count=etalon_counts.get(uid_b, 0), user_id=uid_b
                ),
            }
        )
    return {
        "ok": True,
        "venue_id": vid,
        "status": status or "pending",
        "total": total,
        "offset": offset,
        "limit": limit,
        "order": mode,
        "pairs": enriched,
    }


@app.get("/v1/admin/venues/{venue_id}/debug")
def ops_venue_debug(
    venue_id: str,
    request: Request,
    limit: int = 8,
    offset: int = 0,
    order: str = "score_desc",
) -> dict[str, Any]:
    """Everything the venue debug page shows, in one answer: the venue, its
    cameras, staff, one page of the duplicate queue and the last frames. The
    parts are read side by side. Also lists all venues for the venue switcher.
    """
    from .sheet_tenants import fetch_tenant_rows

    vid = normalize_venue_id(venue_id)
    pair_order = str(order or "score_desc").strip().lower() or "score_desc"
    with ThreadPoolExecutor(max_workers=7, thread_name_prefix="sjtv-debug") as pool:
        venue_job = pool.submit(tenants.get_venue, vid)
        venues_job = pool.submit(tenants.list_venues)
        cameras_job = pool.submit(tenants.list_cameras, vid)
        sheet_job = pool.submit(fetch_tenant_rows, allow_stale=True)
        pairs_job = pool.submit(
            ops_list_review_pairs, vid, "pending", limit, offset, pair_order
        )
        feed_job = pool.submit(ops_recent_events, vid, 10)
        staff_job = pool.submit(ops_list_staff, vid, 500)
        venue = venue_job.result()
        if not venue:
            raise HTTPException(404, "venue not found")
        pairs = pairs_job.result()

        def _rows(job: Any, key: str) -> list[Any]:
            # The feed and the staff list are extras: the page still opens without them.
            try:
                return list(job.result().get(key) or [])
            except Exception:
                LOG.warning("venue debug: %s unavailable venue=%s", key, vid, exc_info=True)
                return []

        events = _rows(feed_job, "events")
        staff = _rows(staff_job, "staff")
        sheet_rows = sheet_job.result().get("rows") or []
        venue_rows = venues_job.result()
        cameras = cameras_job.result()
    return {
        "ok": True,
        "venue_id": vid,
        "admin": _signed_in_admin(request),
        "venue": tenants._public_venue(venue),
        "sheet": next(
            (row for row in sheet_rows if str(row.get("venue_id") or "").strip() == vid), None
        ),
        "cameras": cameras,
        "venues": [
            {
                "venue_id": row.get("venue_id"),
                "name": row.get("name") or "",
                "product_line": row.get("product_line"),
            }
            for row in venue_rows
        ],
        "pairs": pairs,
        "events": events,
        "staff": staff,
    }


def _promote_legacy_templates(venue_id: str, user_ids: list[str]) -> str:
    """Move leftover sjtv_* templates for these users onto hostai_{venue}_face."""
    vid = normalize_venue_id(venue_id)
    collection = _collection_name(vid, CropType.face)
    dim = embedders.dim_for(CropType.face.value)
    vectors.ensure_collection(collection, dim=dim)
    for legacy in legacy_face_collections(vid, CropType.face.value):
        if legacy == collection or not vectors.collection_exists(legacy):
            continue
        for uid in user_ids:
            if not uid:
                continue
            for point in vectors.list_user_points(legacy, uid, limit=100, with_vectors=True):
                vec = point.get("vector") or []
                if len(vec) != dim:
                    continue
                payload = dict(point.get("payload") or {})
                payload["user_id"] = uid
                payload["person_id"] = uid
                payload["migrated_from"] = legacy
                vectors.upsert(collection, [float(v) for v in vec], payload)
                vectors.delete_point(legacy, str(point.get("id") or ""))
    return collection


@app.post("/v1/admin/venues/{venue_id}/review-pairs/{pair_id}/resolve")
def ops_resolve_review_pair(
    venue_id: str, pair_id: str, req: ResolveReviewRequest
) -> dict[str, Any]:
    vid = normalize_venue_id(venue_id)
    pair = users.get_review_pair(pair_id) if hasattr(users, "get_review_pair") else None
    if pair is None:
        # Fall back to pending list lookup when store has no direct getter.
        pair = next(
            (
                row
                for row in users.list_review_pairs(vid, status="pending", limit=200)
                if str(row.get("pair_id")) == str(pair_id)
            ),
            None,
        )
    user_ids = []
    if pair:
        user_ids = [str(pair.get("user_a") or ""), str(pair.get("user_b") or "")]
    collection = _promote_legacy_templates(vid, user_ids)
    result = identity.resolve_review(
        users,
        vectors,
        venue_id=vid,
        collection=collection,
        pair_id=pair_id,
        same=bool(req.same),
        actor=str(req.actor or "ops"),
    )
    if not result.get("ok"):
        raise HTTPException(400, result.get("error") or "resolve_failed")
    return result


@app.post("/v1/admin/venues/{venue_id}/scan-duplicates")
def ops_scan_duplicates(venue_id: str, body: ScanDuplicatesRequest | None = None) -> dict[str, Any]:
    """On-demand fill of the same review_pairs queue Telegram Дубли reads."""
    vid = normalize_venue_id(venue_id)
    if not tenants.get_venue(vid):
        raise HTTPException(404, "venue not found")
    req = body or ScanDuplicatesRequest()
    collection = _collection_name(vid, CropType.face)
    scanned = identity.scan_duplicate_pairs(
        users,
        vectors,
        venue_id=vid,
        collection=collection,
        limit_users=int(req.limit_users or 100),
    )
    tenants.set_last_duplicate_scan_at(vid)
    return {"ok": True, "venue_id": vid, **scanned}


@app.post("/v1/admin/venues/{venue_id}/refresh-duplicates")
def ops_refresh_duplicates(
    venue_id: str, body: ScanDuplicatesRequest | None = None
) -> dict[str, Any]:
    """Clear hairline legacy thumbs, drop unusable Dubli pairs, re-scan for clean cards."""
    vid = normalize_venue_id(venue_id)
    if not tenants.get_venue(vid):
        raise HTTPException(404, "venue not found")
    req = body or ScanDuplicatesRequest()
    collection = _collection_name(vid, CropType.face)
    result = identity.refresh_review_queue(
        users,
        vectors,
        venue_id=vid,
        collection=collection,
        limit_users=int(req.limit_users or 120),
    )
    tenants.set_last_duplicate_scan_at(vid)
    users.write_audit(
        vid,
        "refresh_duplicates",
        actor="ops",
        detail={
            "cleared_faces": result.get("cleared_faces"),
            "skipped_pairs": result.get("skipped_pairs"),
            "enqueued": result.get("enqueued"),
            "pending_count": result.get("pending_count"),
        },
    )
    return {"ok": True, "venue_id": vid, **result}


def _merge_faces_core(
    venue_id: str,
    *,
    user_a: str,
    user_b: str,
    actor: str,
) -> dict[str, Any]:
    """Single merge implementation for Telegram, the Admin console, and future clients."""
    vid = normalize_venue_id(venue_id)
    if not tenants.get_venue(vid):
        raise HTTPException(404, "venue not found")
    collection = _promote_legacy_templates(vid, [str(user_a), str(user_b)])
    result = identity.merge_users(
        users,
        vectors,
        venue_id=vid,
        collection=collection,
        user_a=str(user_a),
        user_b=str(user_b),
        actor=str(actor or "api"),
    )
    if not result.get("ok"):
        raise HTTPException(400, result.get("error") or "merge_failed")
    result["venue_id"] = vid
    result["collection"] = collection
    return result


@app.post("/v1/venues/{venue_id}/faces/merge")
def merge_faces(venue_id: str, req: MergeUsersRequest) -> dict[str, Any]:
    """Canonical duplicate-merge API (Telegram, the Admin console, future clients)."""
    return _merge_faces_core(
        venue_id,
        user_a=str(req.user_a),
        user_b=str(req.user_b),
        actor=str(req.actor or "api"),
    )


@app.post("/v1/admin/venues/{venue_id}/users/merge")
def ops_merge_users(venue_id: str, req: MergeUsersRequest) -> dict[str, Any]:
    """Alias of POST /v1/venues/{venue_id}/faces/merge for the Admin console UI."""
    return _merge_faces_core(
        venue_id,
        user_a=str(req.user_a),
        user_b=str(req.user_b),
        actor=str(req.actor or "ops"),
    )


def _delete_face_user_core(
    venue_id: str,
    user_id: str,
    *,
    actor: str = "api",
) -> dict[str, Any]:
    """Permanently delete a profile: drop gallery vectors, visits, and user row."""
    vid = normalize_venue_id(venue_id)
    uid = str(user_id or "").strip()
    if not uid:
        raise HTTPException(400, "user_id required")
    row = users.get(vid, uid)
    if not row or row.get("merged_into"):
        raise HTTPException(404, "user not found")
    collection = _collection_name(vid, CropType.face)
    removed = 0
    for point in vectors.list_user_points(collection, uid, limit=100):
        if vectors.delete_point(collection, str(point.get("id") or "")):
            removed += 1
    # Close pending pairs involving this user.
    for pair in users.list_review_pairs(vid, status="pending", limit=200):
        if uid in {str(pair.get("user_a")), str(pair.get("user_b"))}:
            users.set_review_status(str(pair["pair_id"]), "skipped")
    purged = users.purge_user(vid, uid)
    users.write_audit(
        vid,
        "purge_user",
        actor=str(actor or "api"),
        detail={
            "user_id": uid,
            "vectors_removed": removed,
            "visits_removed": purged.get("visits_removed"),
        },
    )
    return {
        "ok": True,
        "venue_id": vid,
        "user_id": uid,
        "vectors_removed": removed,
        "visits_removed": purged.get("visits_removed"),
        "permanent": True,
    }


@app.post("/v1/venues/{venue_id}/faces/{user_id}")
@app.delete("/v1/venues/{venue_id}/faces/{user_id}")
def delete_face_user(venue_id: str, user_id: str) -> dict[str, Any]:
    """Canonical face-identity delete (Telegram, the Admin console, future clients)."""
    return _delete_face_user_core(venue_id, user_id, actor="api")


@app.post("/v1/admin/venues/{venue_id}/users/{user_id}/delete")
def ops_delete_user(venue_id: str, user_id: str) -> dict[str, Any]:
    """Alias of POST/DELETE /v1/venues/{venue_id}/faces/{user_id} for the Admin console UI."""
    return _delete_face_user_core(venue_id, user_id, actor="ops")


@app.patch("/v1/users/{user_id}/role")
def set_user_role(user_id: str, req: SetRoleRequest, venue_id: str) -> dict[str, Any]:
    row = users.set_role(venue_id=venue_id, user_id=user_id, role=req.role.value)
    if not row:
        raise HTTPException(404, "user not found")
    return {"ok": True, "user": row}


@app.get("/v1/users/{user_id}")
def get_user(user_id: str, venue_id: str) -> dict[str, Any]:
    row = users.get(venue_id=venue_id, user_id=user_id)
    if not row:
        raise HTTPException(404, "user not found")
    return {"ok": True, "user": row}


@app.patch("/v1/users/{user_id}/profile")
def set_user_profile(user_id: str, req: SetProfileRequest, venue_id: str) -> dict[str, Any]:
    row = users.set_profile(
        venue_id=venue_id,
        user_id=user_id,
        display_name=req.display_name,
        comment=req.comment,
    )
    if not row:
        raise HTTPException(404, "user not found")
    return {"ok": True, "user": row}


_LAB_HTML = Path(__file__).resolve().parent / "static" / "lab.html"
_ADMIN_HTML = Path(__file__).resolve().parent / "static" / "admin.html"


@app.get("/admin")
@app.get("/admin/venue/{venue_id}")
def admin_ui(venue_id: str | None = None) -> FileResponse:
    """HostAI Admin console: /admin provisions venues, cameras and Telegram;
    /admin/venue/{id} is the per-venue debug view. Sign-in is enforced by
    ``admin_auth.AdminGate``."""
    if not _ADMIN_HTML.is_file():
        raise HTTPException(404, "admin ui missing")
    return FileResponse(
        _ADMIN_HTML,
        media_type="text/html; charset=utf-8",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )


# The console lived at /ops until 2026-11-21. Old bookmarks and old API paths
# are sent to their new address; the sign-in check happens there.
@app.get("/ops", include_in_schema=False)
@app.get("/ops/main", include_in_schema=False)
@app.get("/ui", include_in_schema=False)
def legacy_console_redirect() -> Response:
    return Response(status_code=307, headers={"Location": "/admin"})


@app.get("/ops/main/{venue_id}", include_in_schema=False)
def legacy_console_venue_redirect(venue_id: str) -> Response:
    return Response(status_code=307, headers={"Location": f"/admin/venue/{quote(venue_id, safe='')}"})


@app.api_route(
    "/v1/ops/{rest:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
def legacy_console_api_redirect(rest: str, request: Request) -> Response:
    query = f"?{request.url.query}" if request.url.query else ""
    return Response(status_code=308, headers={"Location": f"/v1/admin/{quote(rest, safe='/')}{query}"})


@app.get("/v1/monitoring/last-reject")
@app.get("/v1/debug/last-reject")
def last_reject_meta() -> dict[str, Any]:
    """Latest no_face / quality reject metadata (image at …/last-reject.jpg)."""
    stored = tenants.get_last_reject(include_image=False)
    if stored:
        return {"ok": True, **stored}
    if _LAST_REJECT:
        return {"ok": True, **{k: v for k, v in _LAST_REJECT.items() if k != "image"}}
    return {"ok": False, "error": "no_reject_yet"}


@app.get("/v1/monitoring/last-reject.jpg")
@app.get("/v1/debug/last-reject.jpg")
def last_reject_image() -> Response:
    stored = tenants.get_last_reject(include_image=True)
    raw = (stored or {}).get("image") if stored else None
    if not raw and _LAST_REJECT:
        raw = _LAST_REJECT.get("image")
    if not raw:
        raise HTTPException(404, "no_reject_image")
    return Response(
        content=raw,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


_LAST_REJECT: dict[str, Any] = {}


def _pipeline_debug_thumb(image: bytes | None) -> bytes:
    if not image:
        return b""
    try:
        return (
            encode_face_thumb(
                image,
                None,
                full_frame=True,
                max_side=320,
                max_b64=80000,
            )
            or b""
        )
    except Exception:
        return b""


def _fmt_stage_sec(seconds: float | None, *, pending: bool = False, skipped: bool = False) -> str:
    if skipped:
        return "пропущено"
    if pending:
        return "ещё идёт"
    if seconds is None:
        return "—"
    return f"{max(float(seconds), 0.0):.1f} с"


def _flow_fs() -> Any | None:
    try:
        if users.backend == "firestore":
            return users.firestore_client
    except Exception:
        return None
    return None


def _record_admin_flow(
    *,
    venue_id: str,
    endpoint: str,
    gate: str | None = None,
    final: str | None = None,
    count_hit: bool = True,
) -> None:
    """Cheap daily counters for the /admin Sankey. Never raises into ingest.

    A hit is one image at the endpoint. The gate is recorded later, without a
    second hit, so repeats of the same person stay in the hit total.
    """
    try:
        flow_stats.record_flow(
            venue_id=venue_id,
            endpoint=endpoint,
            gate=gate,
            final=final,
            count_hit=count_hit,
            fs=_flow_fs(),
        )
    except Exception:
        LOG.warning("admin flow counter failed", exc_info=True)


def _record_pipeline_event(
    *,
    venue_id: str,
    camera_id: str | None,
    filename: str | None,
    status: str,
    status_label: str,
    details: str,
    stages: dict[str, Any],
    image: bytes | None,
    user_id: str = "",
    short_key: str = "",
    action: str = "",
    similarity: float | None = None,
    role: str = "",
    display_name: str = "",
    ts: float | None = None,
) -> None:
    venue = tenants.get_venue(venue_id) or {}
    cam = tenants.get_camera(camera_id) if camera_id else None
    try:
        tenants.append_pipeline_event(
            venue_id=venue_id,
            venue_name=str(venue.get("name") or venue_id),
            camera_id=camera_id or "",
            camera_label=str((cam or {}).get("label") or camera_id or "—"),
            filename=filename or "",
            status=status,
            status_label=status_label,
            details=details,
            stages=stages,
            user_id=user_id,
            short_key=short_key,
            action=action,
            similarity=similarity,
            role=role,
            display_name=display_name,
            image_bytes=_pipeline_debug_thumb(image),
            ts=ts,
        )
    except Exception as exc:
        LOG.warning("pipeline event persist failed: %s", exc)


def _remember_reject(
    *,
    venue_id: str,
    camera_id: str | None,
    reason: str,
    reasons: list[Any] | None,
    metrics: dict[str, Any] | None,
    image: bytes | None,
    filename: str | None,
    stages: dict[str, Any] | None = None,
) -> None:
    """Keep the latest rejected / no-face frame for admin monitoring."""
    global _LAST_REJECT
    thumb = b""
    if image and len(image) <= 400_000:
        thumb = image
    elif image:
        LOG.warning("last-reject image too large (%s bytes); meta only", len(image))
    now = time.time()
    _LAST_REJECT = {
        "ts": now,
        "venue_id": venue_id,
        "camera_id": camera_id or "",
        "reason": reason,
        "reasons": list(reasons or []),
        "metrics": dict(metrics or {}),
        "filename": filename or "",
        "image": thumb,
        "image_bytes": len(image or b""),
        "has_image": bool(thumb),
    }
    try:
        tenants.save_last_reject(
            venue_id=venue_id,
            camera_id=camera_id or "",
            reason=reason,
            reasons=list(reasons or []),
            metrics=dict(metrics or {}),
            filename=filename or "",
            image_bytes=thumb or None,
            ts=now,
        )
    except Exception as exc:
        LOG.warning("last-reject persist failed: %s", exc)
    reason_txt = reason or "reject"
    why = ", ".join(str(r) for r in (reasons or [])[:4]) or reason_txt
    _record_pipeline_event(
        venue_id=venue_id,
        camera_id=camera_id,
        filename=filename,
        status="rejected",
        status_label="Отклонён",
        details=f"Кадр отклонён: {why}",
        stages=stages
        or {
            "receive": "—",
            "recognize": "—",
            "notify": "пропущено",
            "total": "—",
        },
        image=image,
        action=reason_txt,
        ts=now,
    )


def _ingest(
    *,
    venue_id: str,
    camera_id: str | None,
    crop_type: CropType,
    image: bytes,
    filename: str | None,
    external_event_id: str | None,
    metadata: dict[str, Any],
    default_role: UserRole,
    index_on_match: bool,
    match_threshold: float | None,
    notify: bool,
    require_face: bool = False,
    endpoint: str = "unknown",
) -> dict[str, Any]:
    t0 = time.time()
    # Edge may still send legacy ids (ng7hills) — canonicalize onto HostAI slug.
    venue_id = normalize_venue_id(venue_id)
    ingest_endpoint = flow_stats.normalize_endpoint(endpoint)
    # One image arriving at the endpoint. Not a unique visitor.
    _record_admin_flow(venue_id=venue_id, endpoint=ingest_endpoint, count_hit=True)
    vector, embed_meta = embedders.embed(crop_type.value, image)
    t_embed = time.time()
    faces_detected = embed_meta.get("faces_detected")
    if require_face and faces_detected == 0:
        LOG.info(
            "reject_no_face venue=%s camera=%s filename=%s embed=%s",
            venue_id,
            camera_id,
            filename,
            {k: v for k, v in embed_meta.items() if k not in {"pose", "bbox", "kps"}},
        )
        total_s = time.time() - t0
        _remember_reject(
            venue_id=venue_id,
            camera_id=camera_id,
            reason="no_face",
            reasons=["no_face"],
            metrics={k: v for k, v in embed_meta.items() if k not in {"pose", "bbox", "kps"}},
            image=image,
            filename=filename,
            stages={
                "receive": _fmt_stage_sec(0.0),
                "recognize": _fmt_stage_sec(t_embed - t0),
                "notify": _fmt_stage_sec(None, skipped=True),
                "total": _fmt_stage_sec(total_s),
            },
        )
        if crop_type == CropType.face:
            _record_admin_flow(
                venue_id=venue_id, endpoint=ingest_endpoint, gate="rejected", count_hit=False
            )
        return {
            "ok": False,
            "error": "no_face",
            "pipeline": APP_NAME,
            "faces_detected": 0,
            "venue_id": venue_id,
            "camera_id": camera_id,
            "crop_type": crop_type.value,
            "embed": {k: v for k, v in embed_meta.items() if k not in {"pose", "bbox", "kps"}},
            "latency_ms": int((time.time() - t0) * 1000),
        }
    collection = _ensure_collection(venue_id, crop_type)
    venue_row = tenants.get_venue(venue_id)
    effective_policy = resolve_quality_policy(
        (venue_row or {}).get("quality_policy"),
        default_match_threshold=FACE_MATCH_THRESHOLD,
    )
    gate_create = bool(effective_policy.get("gate_create", FACE_QUALITY_GATE_CREATE))
    gate_match_associate = bool(
        effective_policy.get("gate_match_associate", FACE_QUALITY_GATE_MATCH_ASSOCIATE)
    )
    pose = embed_meta.get("pose")
    threshold = _threshold(crop_type, match_threshold, policy=effective_policy)
    quality = (
        evaluate_face_quality(embed_meta, policy=effective_policy)
        if crop_type == CropType.face
        else {"ok": True, "reasons": [], "metrics": {}}
    )

    hits = vectors.search_across(_search_collections(venue_id, crop_type), vector, limit=5)
    top = hits[0] if hits else None
    matched = bool(top and top["score"] >= threshold)

    associated = False
    associate_reason = "n/a"
    point_id = None
    user: dict[str, Any] | None = None
    user_id = ""
    action = "reject_quality"

    if matched:
        user_id = str(top["payload"].get("user_id") or top["payload"].get("person_id"))
        action = "match"
        live_id, live_user = _follow_merged_user(venue_id, user_id)
        if live_id and live_id != user_id:
            # Leftover gallery point still names a merged-away id — retarget it.
            point_id_hit = str(top.get("id") or "")
            if point_id_hit:
                try:
                    vectors.set_point_user_id(collection, point_id_hit, live_id)
                except Exception as exc:
                    LOG.warning(
                        "retarget merged point failed %s -> %s: %s",
                        user_id,
                        live_id,
                        exc,
                    )
            user_id = live_id
        user = live_user or users.get(venue_id=venue_id, user_id=user_id) or users.upsert(
            venue_id=venue_id, user_id=user_id, role=_role_value(default_role)
        )
        existing = vectors.list_user_points(collection, user_id=user_id, limit=MAX_ASSOCIATIONS + 5)
        if not existing:
            # Self-heal: pull leftover sjtv_* templates into hostai_* before associate.
            _promote_legacy_templates(venue_id, [user_id])
            existing = vectors.list_user_points(
                collection, user_id=user_id, limit=MAX_ASSOCIATIONS + 5
            )
        gallery_meta = gallery_metrics_from_embed(embed_meta)
        new_q = float(gallery_meta.get("face_quality") or 0.0)
        do_assoc, associate_reason = _should_associate(
            existing=existing,
            new_pose=pose,
            index_on_match=index_on_match,
            new_sharpness=gallery_meta.get("sharpness"),
            new_quality=new_q,
        )
        if do_assoc and gate_match_associate and not quality.get("ok"):
            do_assoc = False
            associate_reason = "quality_skip:" + ",".join(quality.get("reasons") or [])
        if do_assoc:
            victims, evict_reason = plan_gallery_evictions(
                existing,
                new_quality=new_q,
                new_pose=pose,
                max_associations=MAX_ASSOCIATIONS,
            )
            if evict_reason and not victims:
                do_assoc = False
                associate_reason = evict_reason
            else:
                for victim in victims:
                    vid = str(victim.get("id") or "")
                    if vid:
                        vectors.delete_point(collection, vid)
                if victims:
                    associate_reason = evict_reason or associate_reason
                point_id = vectors.upsert(
                    collection,
                    vector=vector,
                    payload=_face_gallery_payload(
                        venue_id=venue_id,
                        user_id=user_id,
                        camera_id=camera_id,
                        crop_type=crop_type,
                        filename=filename,
                        external_event_id=external_event_id,
                        metadata=metadata if isinstance(metadata, dict) else {},
                        pose=pose,
                        source="associate",
                        image=image,
                        embed_meta=embed_meta,
                        gallery_meta=gallery_meta,
                    ),
                )
                associated = True
    elif crop_type == CropType.face and gate_create and not quality.get("ok"):
        # Side-walk / blurry / tiny faces: do not enroll a new guest or add etalons.
        LOG.info(
            "reject_create_quality venue=%s reasons=%s metrics=%s",
            venue_id,
            quality.get("reasons"),
            quality.get("metrics"),
        )
        t_recognize_reject = time.time()
        reject_notify = _notify_quality_reject(
            venue_id=venue_id,
            camera_id=camera_id,
            venue_row=venue_row,
            notify=notify,
            image=image,
        )
        t_end_reject = time.time()
        notify_skipped = bool(reject_notify.get("skipped")) or not bool(reject_notify.get("ok"))
        notify_s = (
            None
            if reject_notify.get("skipped")
            else max(t_end_reject - t_recognize_reject, 0.0)
        )
        total_s = t_end_reject - t0
        _remember_reject(
            venue_id=venue_id,
            camera_id=camera_id,
            reason="quality_reject",
            reasons=list(quality.get("reasons") or []),
            metrics=dict(quality.get("metrics") or {}),
            image=image,
            filename=filename,
            stages={
                "receive": _fmt_stage_sec(0.0),
                "recognize": _fmt_stage_sec(t_recognize_reject - t0),
                "notify": _fmt_stage_sec(notify_s, skipped=bool(reject_notify.get("skipped"))),
                "total": _fmt_stage_sec(total_s),
            },
        )
        _record_admin_flow(
            venue_id=venue_id, endpoint=ingest_endpoint, gate="rejected", count_hit=False
        )
        return {
            "ok": True,
            "pipeline": APP_NAME,
            "action": "reject_quality",
            "user_id": None,
            "short_key": "",
            "role": None,
            "similarity": None if not top else round(float(top["score"]), 6),
            "threshold": threshold,
            "associated": False,
            "associate_reason": "quality_reject",
            "quality": quality,
            "pose": pose,
            "venue_id": venue_id,
            "camera_id": camera_id,
            "crop_type": crop_type.value,
            "collection": collection,
            "point_id": None,
            "candidates": [
                {
                    "user_id": h["payload"].get("user_id") or h["payload"].get("person_id"),
                    "score": round(float(h["score"]), 6),
                }
                for h in hits[:3]
            ],
            "display_name": "",
            "comment": "",
            "faces_detected": faces_detected,
            "embed": {k: v for k, v in embed_meta.items() if k not in {"pose", "bbox", "kps"}},
            "notify": reject_notify,
            "latency_ms": int((t_end_reject - t0) * 1000),
        }
    else:
        user_id = str(uuid.uuid4())
        action = "create"
        user = users.upsert(venue_id=venue_id, user_id=user_id, role=_role_value(default_role))
        gallery_meta = gallery_metrics_from_embed(embed_meta)
        point_id = vectors.upsert(
            collection,
            vector=vector,
            payload=_face_gallery_payload(
                venue_id=venue_id,
                user_id=user_id,
                camera_id=camera_id,
                crop_type=crop_type,
                filename=filename,
                external_event_id=external_event_id,
                metadata=metadata if isinstance(metadata, dict) else {},
                pose=pose,
                source="create",
                image=image,
                embed_meta=embed_meta,
                gallery_meta=gallery_meta,
            ),
        )
        associated = True
        associate_reason = "new_user"

    role = _role_value((user or {}).get("role", default_role.value))
    if crop_type == CropType.face:
        device_id = ""
        if isinstance(metadata, dict):
            device_id = str(metadata.get("device_id") or "")
        users.record_visit(
            venue_id=venue_id,
            user_id=user_id,
            camera_id=camera_id,
            device_id=device_id or None,
            action=action,
            similarity=None if not top else float(top["score"]),
            external_event_id=external_event_id,
        )
        try:
            match_sim = float(top["score"]) if top else None
            # Falling back to the full frame is unsafe (multi-person door crops).
            allow_avatar = should_update_avatar(action, match_sim)
            if allow_avatar:
                bbox = embed_meta.get("bbox") if isinstance(embed_meta.get("bbox"), list) else None
                thumb = encode_face_thumb(image, bbox)
                if thumb:
                    avatar_quality = face_quality_score(
                        embed_meta.get("det_score"),
                        embed_meta.get("face_px"),
                        embed_meta.get("sharpness"),
                    )
                    gender = str(embed_meta.get("gender") or "").strip() or None
                    age_range = str(embed_meta.get("age_range") or "").strip() or None
                    users.set_last_face(
                        venue_id,
                        user_id,
                        thumb,
                        quality=avatar_quality,
                        gender=gender,
                        age_range=age_range,
                    )
                else:
                    LOG.warning(
                        "set_last_face skipped empty thumb venue=%s user=%s",
                        venue_id,
                        user_id,
                    )
            elif action == "match":
                LOG.info(
                    "set_last_face skipped weak match venue=%s user=%s sim=%s min=%s",
                    venue_id,
                    user_id,
                    None if match_sim is None else round(match_sim, 4),
                    FACE_AVATAR_MIN_SIM,
                )
            # Near-miss create: best hit was close but below match → Дубли for humans.
            if action == "create" and top is not None:
                neighbor = str(
                    (top.get("payload") or {}).get("user_id")
                    or (top.get("payload") or {}).get("person_id")
                    or ""
                )
                try:
                    queued = identity.enqueue_near_miss_pair(
                        users,
                        venue_id=venue_id,
                        new_user_id=user_id,
                        neighbor_user_id=neighbor,
                        score=float(top["score"]),
                    )
                    if queued:
                        LOG.info(
                            "near_miss_review_enqueued venue=%s new=%s neighbor=%s score=%s",
                            venue_id,
                            user_id,
                            neighbor,
                            round(float(top["score"]), 4),
                        )
                except Exception as exc:
                    LOG.warning("near_miss enqueue failed: %s", exc)
        except Exception as exc:
            LOG.warning("set_last_face failed: %s", exc)
        try:
            # Ops debug: prefer downscaled full frame (no face-strip crop).
            debug_thumb = (
                encode_face_thumb(
                    image,
                    None,
                    full_frame=True,
                    max_side=640,
                    max_b64=120000,
                )
                or b""
            )
            if debug_thumb:
                tenants.save_last_event(
                    venue_id=venue_id,
                    camera_id=camera_id or "",
                    user_id=user_id,
                    action=action,
                    similarity=None if not top else float(top["score"]),
                    filename=filename or "",
                    image_bytes=debug_thumb,
                )
        except Exception as exc:
            LOG.warning("save_last_event failed: %s", exc)
    t_recognize = time.time()
    notify_result = None
    if venue_row is None:
        venue_row = tenants.get_venue(venue_id)
    alert_mode = str((venue_row or {}).get("employee_alert_mode") or "all").lower()
    if alert_mode not in {"all", "guests", "off"}:
        alert_mode = "all" if NOTIFY_EMPLOYEES else "guests"
    if alert_mode == "off":
        should_notify = False
    elif alert_mode == "guests":
        should_notify = notify and role != "employee"
    else:
        should_notify = bool(notify)
    # Independent checkbox: when mode is «Все», only the first employee sighting
    # after 06:00 local gets a card; later hits in the same work day are silent.
    first_checkin = bool((venue_row or {}).get("employee_first_checkin"))
    if (
        should_notify
        and first_checkin
        and alert_mode == "all"
        and role == "employee"
        and crop_type == CropType.face
    ):
        window_start = employee_workday_window_start()
        claimed = users.claim_employee_alert_window(venue_id, user_id, window_start)
        if not claimed:
            should_notify = False
            notify_result = {
                "ok": False,
                "skipped": True,
                "reason": "employee_first_checkin",
            }
    bot_token = str((venue_row or {}).get("telegram_bot_token") or "").strip() or None
    chat_id = str((venue_row or {}).get("telegram_chat_id") or "").strip() or None
    # HoReCa Vision cutover → HostAI guest-arrival. Retail → queued Vision card.
    # Both are enqueue-only so /admin «Отправка» stays ~0s.
    hostai_bridged = False
    retail_queued = False
    if should_notify and uses_hostai_telegram_bridge(venue_row, venue_id=venue_id):
        if crop_type != CropType.face:
            notify_result = {
                "ok": False,
                "skipped": True,
                "reason": "hostai_bridge_face_only",
            }
        else:
            # Near-miss creates (sim in Дубли band) already enqueue review pairs —
            # do not also spam HostAI Telegram as a brand-new guest.
            near_miss_create = (
                str(action or "") == "create"
                and top is not None
                and float(top.get("score") or 0.0) >= FACE_MERGE_REVIEW_MIN
            )
            if near_miss_create:
                notify_result = {
                    "ok": False,
                    "skipped": True,
                    "reason": "near_miss_create_no_alert",
                    "similarity": round(float(top["score"]), 4),
                }
            elif not _claim_visitor_card_slot(venue_id, user_id):
                notify_result = {
                    "ok": False,
                    "skipped": True,
                    "reason": "visitor_card_cooldown",
                }
            else:
                # Do not block ingest on HostAI/Telegram — queue GCS+webhook off-thread.
                notify_result = queue_forward_arrival_to_hostai(
                    place_id=hostai_place_id(venue_row, venue_id=venue_id),
                    camera_id=str(camera_id or "camera"),
                    image=image,
                    user_id=str(user_id or ""),
                    action=str(action or ""),
                    similarity=None if not top else float(top["score"]),
                    display_name=str((user or {}).get("display_name") or ""),
                    comment=str((user or {}).get("comment") or ""),
                    role=str(role or "visitor"),
                    external_event_id=external_event_id,
                )
                hostai_bridged = True
        should_notify = False
    elif should_notify and not uses_vision_telegram(venue_row, venue_id=venue_id):
        should_notify = False
        notify_result = {
            "ok": False,
            "skipped": True,
            "reason": "horeca_runtime_on_vm",
        }
    if should_notify and crop_type == CropType.face:
        profile = user or {"user_id": user_id, "display_name": "", "comment": "", "role": role}
        if not _claim_visitor_card_slot(venue_id, user_id):
            notify_result = {
                "ok": False,
                "skipped": True,
                "reason": "visitor_card_cooldown",
            }
        else:
            # Host short-lived JPEG; Telegram fetch via hostai.kz first, run.app backup.
            card_image = compress_telegram_jpeg(image) if image else b""
            photo_urls = _build_telegram_photo_urls(card_image or image or b"")
            notify_result = queue_send_visitor_card(
                image_bytes=card_image or image,
                caption=visitor_caption(profile),
                reply_markup=visitor_keyboard(profile),
                chat_id=chat_id,
                bot_token=bot_token,
                photo_url=photo_urls[0] if photo_urls else None,
                photo_urls=photo_urls,
            )
            retail_queued = True
            should_notify = False
    elif should_notify:
        notify_result = send_telegram_alert(
            {
                "pipeline": APP_NAME,
                "action": action,
                "user_id": user_id,
                "role": role,
                "venue_id": venue_id,
                "camera_id": camera_id,
                "crop_type": crop_type.value,
                "similarity": None if not top else round(float(top["score"]), 4),
                "associated": associated,
                "associate_reason": associate_reason,
                "pose": pose,
            },
            image_bytes=image if crop_type == CropType.face else None,
        )
    t_end = time.time()
    notify_skipped = (not should_notify) and (not hostai_bridged) and (not retail_queued)
    notify_s = None if notify_skipped else max(t_end - t_recognize, 0.0)
    if crop_type == CropType.face:
        short_key = str((user or {}).get("short_key") or "")
        sim = None if not top else float(top["score"])
        if action == "create":
            status, status_label = "created", "Новый гость"
        elif action == "match":
            status, status_label = "matched", "Распознан"
        else:
            status, status_label = str(action or "ok"), str(action or "ok")
        detail_bits = [
            f"action={action}",
            f"key={short_key}" if short_key else None,
            None if sim is None else f"sim={sim:.3f}",
            f"assoc={associate_reason}" if associate_reason else None,
        ]
        if isinstance(notify_result, dict):
            if notify_result.get("skipped"):
                detail_bits.append(f"notify={notify_result.get('reason') or 'skipped'}")
            elif notify_result.get("ok"):
                via = str(notify_result.get("via") or "ok")
                if notify_result.get("photo_failed"):
                    detail_bits.append(f"telegram={via}:nophoto")
                elif notify_result.get("uncertain"):
                    detail_bits.append(f"telegram={via}")
                else:
                    detail_bits.append(f"telegram={via}")
            else:
                detail_bits.append("telegram=fail")
        elif notify_skipped:
            detail_bits.append("telegram=skipped")
        _record_pipeline_event(
            venue_id=venue_id,
            camera_id=camera_id,
            filename=filename,
            status=status,
            status_label=status_label,
            details=" · ".join(b for b in detail_bits if b),
            stages={
                "receive": _fmt_stage_sec(0.0),
                "recognize": _fmt_stage_sec(t_recognize - t0),
                "notify": _fmt_stage_sec(notify_s, skipped=notify_skipped),
                "total": _fmt_stage_sec(t_end - t0),
            },
            image=image,
            user_id=user_id,
            short_key=short_key,
            action=action,
            similarity=sim,
            role=str(role or (user or {}).get("role") or "visitor"),
            display_name=str((user or {}).get("display_name") or ""),
            ts=t_end,
        )
        # Sankey outcome only. The hit was already counted when the image arrived.
        final = None
        reason = ""
        if isinstance(notify_result, dict) and notify_result.get("skipped"):
            reason = str(notify_result.get("reason") or "")
        if reason == "visitor_card_cooldown":
            final = "cooldown"
        elif hostai_bridged or retail_queued:
            final = "employee" if str(role or "").lower() == "employee" else "visitor"
        _record_admin_flow(
            venue_id=venue_id,
            endpoint=ingest_endpoint,
            gate="telegram_ready",
            final=final,
            count_hit=False,
        )

    return {
        "ok": True,
        "pipeline": APP_NAME,
        "action": action,
        "user_id": user_id,
        "short_key": (user or {}).get("short_key") or "",
        "role": role,
        "similarity": None if not top else round(float(top["score"]), 6),
        "threshold": threshold,
        "associated": associated,
        "associate_reason": associate_reason,
        "association_count": len(vectors.list_user_points(collection, user_id=user_id, limit=100)),
        "max_associations": MAX_ASSOCIATIONS,
        "pose": pose,
        "venue_id": venue_id,
        "camera_id": camera_id,
        "crop_type": crop_type.value,
        "collection": collection,
        "point_id": point_id,
        "candidates": [
            {
                "user_id": h["payload"].get("user_id") or h["payload"].get("person_id"),
                "score": round(float(h["score"]), 6),
            }
            for h in hits[:3]
        ],
        "display_name": (user or {}).get("display_name") or "",
        "comment": (user or {}).get("comment") or "",
        "faces_detected": faces_detected,
        "quality": quality,
        "embed": {k: v for k, v in embed_meta.items() if k not in {"pose", "bbox", "kps"}},
        "notify": notify_result,
        "latency_ms": int((time.time() - t0) * 1000),
    }


@app.post("/v1/ingest")
def ingest_json(req: IngestRequest) -> dict[str, Any]:
    return _ingest(
        venue_id=req.venue_id,
        camera_id=req.camera_id,
        crop_type=req.crop_type,
        image=_decode_image(req.image_base64),
        filename=req.filename,
        external_event_id=req.external_event_id,
        metadata=req.metadata,
        default_role=req.default_role,
        index_on_match=req.index_on_match,
        match_threshold=req.match_threshold,
        notify=req.notify,
        require_face=False,
        endpoint="/v1/ingest",
    )


@app.post("/v1/ingest/multipart")
async def ingest_multipart(
    venue_id: str = Form(...),
    crop_type: CropType = Form(CropType.face),
    camera_id: str | None = Form(None),
    external_event_id: str | None = Form(None),
    default_role: UserRole = Form(UserRole.guest),
    index_on_match: bool = Form(True),
    match_threshold: float | None = Form(None),
    notify: bool = Form(True),
    require_face: bool = Form(False),
    image: UploadFile = File(...),
) -> dict[str, Any]:
    data = await image.read()
    if not data:
        raise HTTPException(400, "empty upload")
    return _ingest(
        venue_id=venue_id,
        camera_id=camera_id,
        crop_type=crop_type,
        image=data,
        filename=image.filename,
        external_event_id=external_event_id,
        metadata={},
        default_role=default_role,
        index_on_match=index_on_match,
        match_threshold=match_threshold,
        notify=notify,
        require_face=require_face,
        endpoint="/v1/ingest/multipart",
    )


FACE_INGEST_PUBLIC_URL = (
    "https://hostai-face-ingest-91739urc.an.gateway.dev/api/v1/face-ingest"
)
MISSING_DEVICE_ID = "(missing-device-id)"

# Prefer stable camera identity fields. Never treat capture/event ids or filenames as device_id.
_STABLE_DEVICE_KEYS = (
    "did",
    "device_id",
    "deviceId",
    "deviceID",
    "DeviceID",
    "deviceSerial",
    "DeviceSerial",
    "serial",
    "SerialNumber",
    "serialNumber",
    "device_sn",
    "deviceSn",
    "device_no",
    "deviceNo",
)
_FALLBACK_DEVICE_KEYS = (
    "macAddress",
    "MacAddress",
    "mac",
    "channelName",
    "ChannelName",
    "ipAddress",
    "IpAddress",
)
# Per-hit / media identifiers — never use these as camera device_id.
_EVENT_ID_KEYS = {
    "alarmId",
    "alarm_id",
    "pId",
    "pid",
    "uid",
    "taskid",
    "taskId",
    "traceUuid",
    "trace_uuid",
    "contentID",
    "contentId",
    "token",
    "external_event_id",
    "event_id",
    "eventId",
    "id",
}


def _xml_event_to_dict(text: str) -> dict[str, Any]:
    """Flatten Hikvision EventNotificationAlert-style XML into a tag→text map."""
    import xml.etree.ElementTree as ET

    text = (text or "").strip()
    if not text or "<" not in text:
        return {}
    try:
        root = ET.fromstring(text)
    except Exception:
        # Best-effort for truncated/malformed camera XML.
        out: dict[str, Any] = {}
        for key in (
            "macAddress",
            "MacAddress",
            "ipAddress",
            "eventType",
            "deviceID",
            "deviceId",
            "did",
            "channelName",
            "channelID",
        ):
            m = re.search(rf"<{key}>\s*([^<]+?)\s*</{key}>", text, flags=re.I)
            if m:
                out[key] = m.group(1).strip()
        return out
    out = {}
    for el in root.iter():
        tag = str(el.tag).split("}")[-1]
        if tag and el.text and str(el.text).strip() and len(list(el)) == 0:
            # Prefer first occurrence (outer notification fields over nested noise).
            out.setdefault(tag, str(el.text).strip())
    return out


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, (bytes, bytearray)):
        try:
            value = bytes(value).decode("utf-8", errors="replace")
        except Exception:
            return {}
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
        if raw.startswith("<") or raw.startswith("<?xml"):
            return _xml_event_to_dict(raw)
    return {}


# Hikvision alarm smart-event form field names (JSON + matching image parts).
_EVENT_JSON_KEYS = (
    "faceCapture",
    "FaceCapture",
    "EventNotificationAlert",
    "regionEntrance",
    "regionExiting",
    "linedetection",
    "lineDetection",
    "fielddetection",
    "fieldDetection",
    "VMD",
    "shelteralarm",
    "unattendedBaggage",
    "attendedBaggage",
    "scenechangedetection",
    "group",
    "peopleCounting",
)


def _event_looks_like_device_notification(obj: dict[str, Any]) -> bool:
    """True when JSON looks like a camera event notification carrying identity fields."""
    return any(
        k in obj
        for k in (
            "macAddress",
            "MacAddress",
            "did",
            "deviceID",
            "deviceId",
            "device_id",
            "eventType",
            "ipAddress",
            "IpAddress",
        )
    )


def _face_capture_objects(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect Hikvision/Imou event JSON objects (faceCapture + other smart events)."""
    out: list[dict[str, Any]] = []
    seen: set[int] = set()

    def _add(parsed: dict[str, Any]) -> None:
        if not parsed or not _event_looks_like_device_notification(parsed):
            return
        marker = id(parsed)
        if marker in seen:
            return
        seen.add(marker)
        out.append(parsed)

    for key in _EVENT_JSON_KEYS:
        raw = payload.get(key)
        parsed = _as_dict(raw)
        if parsed:
            _add(parsed)
    # Any other top-level JSON string/dict that looks like an event notification.
    for key, raw in payload.items():
        if key in {"_files", *_EVENT_JSON_KEYS}:
            continue
        parsed = _as_dict(raw) if not isinstance(raw, dict) else raw
        if isinstance(parsed, dict):
            _add(parsed)
    files = payload.get("_files") if isinstance(payload.get("_files"), dict) else {}
    for name, meta in files.items():
        if not isinstance(meta, dict):
            continue
        lname = str(name).lower()
        fname = str(meta.get("filename") or "").lower()
        known = any(k.lower() == lname for k in _EVENT_JSON_KEYS)
        if (
            not known
            and "facecapture" not in lname
            and "eventnotification" not in lname
            and "region" not in lname
            and "line" not in lname
            and "field" not in lname
            and not fname.endswith((".json", ".txt", ".xml"))
        ):
            continue
        content = meta.get("content")
        parsed = _as_dict(content)
        if parsed:
            _add(parsed)
    return out


def _iter_nested_dicts(root: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten useful nested dicts (targetAttrs, nested faceCapture array items, content)."""
    found: list[dict[str, Any]] = [root]
    for nest_key in ("metadata", "content", "data", "payload", "targetAttrs", "TargetAttrs"):
        nested = root.get(nest_key)
        parsed = _as_dict(nested) if not isinstance(nested, dict) else nested
        if isinstance(parsed, dict) and parsed:
            found.append(parsed)
    for arr_key in ("faceCapture", "FaceCapture", "faceCaptureEvent", "FaceCaptureEvent", "events", "eventList"):
        arr = root.get(arr_key)
        if isinstance(arr, dict):
            found.append(arr)
            found.extend(_iter_nested_dicts(arr)[1:])
        elif isinstance(arr, list):
            for item in arr:
                if isinstance(item, dict):
                    found.append(item)
                    found.extend(_iter_nested_dicts(item)[1:])
    event = root.get("event")
    if isinstance(event, dict):
        found.append(event)
    return found


def _candidate_device_fields(obj: dict[str, Any]) -> list[tuple[str, Any]]:
    pairs: list[tuple[str, Any]] = []
    for key in _STABLE_DEVICE_KEYS:
        if key in obj and obj[key] not in (None, ""):
            pairs.append((key, obj[key]))
    for key in _FALLBACK_DEVICE_KEYS:
        if key in obj and obj[key] not in (None, ""):
            pairs.append((key, obj[key]))
    return pairs


def _accept_device_value(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        text = str(int(value)) if float(value).is_integer() else str(value)
    else:
        text = normalize_device_id(str(value or ""))
    if not text or text.lower() in {"null", "none", "unknown", "n/a"}:
        return ""
    # channelID / numeric-only channel indexes are not device serials
    if text.isdigit() and len(text) <= 4:
        return ""
    if looks_like_capture_event_id(text):
        return ""
    return text[:128]


def _device_id_from_payload(payload: dict[str, Any]) -> tuple[str, str]:
    """Pull stable camera serial / did. Returns (device_id, source_field)."""
    scopes: list[tuple[str, dict[str, Any]]] = [("payload", payload)]
    nested = _as_dict(payload.get("metadata"))
    if nested:
        scopes.append(("metadata", nested))
    content = _as_dict(payload.get("content"))
    if content:
        scopes.append(("content", content))
    for idx, event_obj in enumerate(_face_capture_objects(payload)):
        event_type = str(event_obj.get("eventType") or event_obj.get("EventType") or "event")
        prefix = event_type if idx == 0 else f"{event_type}[{idx}]"
        for nested_obj in _iter_nested_dicts(event_obj):
            scopes.append((prefix, nested_obj))

    for scope, obj in scopes:
        for key, raw in _candidate_device_fields(obj):
            if key in _EVENT_ID_KEYS:
                continue
            device_id = _accept_device_value(raw)
            if device_id:
                return device_id, f"{scope}.{key}"
    return "", ""


async def _camera_alarm_handler(request: Request, *, face_ingest: bool = False) -> dict[str, Any]:
    """Parse camera bodies. Recognition + pending devices run only for face-ingest."""
    body = await request.body()
    headers = {k: v for k, v in request.headers.items()}
    LOG.info(
        "camera_hit method=%s face_ingest=%s ct=%s ua=%s len=%s ip=%s",
        request.method,
        face_ingest,
        headers.get("content-type", ""),
        (headers.get("user-agent") or "")[:120],
        len(body or b""),
        request.client.host if request.client else None,
    )
    event = {
        "headers": headers,
        "body": base64.b64encode(body).decode("ascii") if body else None,
        "isBase64Encoded": True if body else False,
        "queryStringParameters": dict(request.query_params) or None,
    }
    try:
        result = camera_webhook.process_camera_event(event, notify=False)
    except Exception as exc:
        LOG.exception("camera process failed")
        # Cameras treat 4xx/5xx as "unavailable/forbidden" — always acknowledge
        return {
            "ok": True,
            "pipeline": APP_NAME,
            "resource": "face_ingest" if face_ingest else "camera_alarm",
            "acked": True,
            "error": str(exc),
        }

    if not face_ingest:
        # Legacy paths (/v1/camera/alarm, /detection, …) only ACK.
        # Live tenant flow is face-ingest gateway only.
        ack_payload = result.get("payload") or {}
        ack_device, ack_device_field = _device_id_from_payload(
            ack_payload if isinstance(ack_payload, dict) else {}
        )
        ack_venue = ""
        if isinstance(ack_payload, dict):
            for key in ("venue_id", "venueId", "venue", "store_id", "storeId"):
                raw = ack_payload.get(key)
                if raw:
                    ack_venue = normalize_venue_id(str(raw))
                    break
        if not ack_venue and ack_device:
            mapped = tenants.resolve_venue_for_device(ack_device)
            if mapped:
                # Only the id: the venue row also holds its Telegram bot token.
                ack_venue = str(mapped.get("venue_id") or "")
        LOG.warning(
            "camera_alarm_ack_only venue_id=%s device_id=%s field=%s "
            "reason=use_face_ingest_only use=%s",
            ack_venue or "-",
            (ack_device[:64] if ack_device else "-"),
            ack_device_field or "-",
            FACE_INGEST_PUBLIC_URL,
        )
        result.pop("payload", None)
        result["reid"] = {
            "ok": False,
            "skipped": True,
            "reason": "use_face_ingest_only",
            "use": FACE_INGEST_PUBLIC_URL,
            "venue_id": ack_venue or None,
            "device_id": ack_device or None,
        }
        result["acked"] = True
        result["ingest"] = "disabled"
        return result

    # Search the face and send the visitor card. A photo with no face is not stored.
    reid = None
    payload = result.pop("payload", None) or {}
    debug = result.get("debug") or {}
    image_bytes = None
    filename = debug.get("filename") or "detection.jpg"
    try:
        image_bytes, filename, _, extract_debug = camera_webhook.extract_alarm_image(payload)
        if isinstance(extract_debug, dict):
            debug = {**debug, **extract_debug}
    except Exception as exc:
        LOG.warning("camera re-extract failed: %s", exc)

    src = str(debug.get("image_source") or "")
    source_hint = str(getattr(request.state, "face_ingest_source_hint", "") or "")
    device_id, device_field = _device_id_from_payload(payload)
    if not device_id:
        for q_key in ("did", "deviceId", "device_id", "deviceSerial"):
            q_val = _accept_device_value(request.query_params.get(q_key) or "")
            if q_val:
                device_id, device_field = q_val, f"query.{q_key}"
                break
    if not device_id:
        hint_val = _accept_device_value(source_hint)
        if hint_val and not looks_like_capture_event_id(hint_val):
            device_id, device_field = hint_val, "path.source_hint"
    device_id = normalize_device_id(device_id)
    # Never promote image filename stems / capture ids into pending map
    if looks_like_capture_event_id(device_id):
        LOG.warning(
            "face_ingest_parse rejected capture-event id device_id=%s field=%s",
            device_id[:48],
            device_field or "-",
        )
        device_id, device_field = "", ""

    payload_keys = sorted(
        str(k) for k in payload.keys() if k != "_files"
    )[:40]
    file_fields = sorted(
        str(k) for k in ((payload.get("_files") or {}) if isinstance(payload.get("_files"), dict) else {})
    )[:20]
    face_objs = _face_capture_objects(payload)
    face_keys = sorted({k for obj in face_objs for k in obj.keys()})[:40]
    face_preview = ""
    if face_objs:
        try:
            face_preview = json.dumps(face_objs[0], ensure_ascii=False)[:240]
        except Exception:
            face_preview = str(face_objs[0])[:240]
    raw_event_preview = ""
    if not face_preview:
        for key in (*_EVENT_JSON_KEYS, "raw_xml"):
            if key not in payload:
                continue
            raw = payload.get(key)
            if isinstance(raw, (bytes, bytearray)):
                try:
                    raw = bytes(raw).decode("utf-8", errors="replace")
                except Exception:
                    raw = str(raw)
            if isinstance(raw, str) and raw.strip():
                raw_event_preview = raw.strip()[:240]
                break
            if isinstance(raw, dict):
                try:
                    raw_event_preview = json.dumps(raw, ensure_ascii=False)[:240]
                except Exception:
                    raw_event_preview = str(raw)[:240]
                break
    LOG.info(
        "face_ingest_parse device_id=%s field=%s image_source=%s keys=%s files=%s "
        "faceCapture_keys=%s faceCapture_preview=%s raw_event_preview=%s has_image=%s",
        (device_id[:64] if device_id else "-"),
        device_field or "-",
        src or "-",
        payload_keys,
        file_fields,
        face_keys,
        face_preview or "-",
        raw_event_preview or "-",
        bool(image_bytes),
    )

    # Always record unmapped traffic for admin, even if image/face parse fails.
    pending_id = device_id or MISSING_DEVICE_ID
    mapped = tenants.resolve_venue_for_device(device_id) if device_id else None
    if mapped is None:
        tenants.touch_pending_device(
            pending_id,
            source="face-ingest",
            path=_ingest_path(request),
        )

    if image_bytes and not src.startswith("none"):
        venue_id = str(
            (mapped or {}).get("venue_id")
            or request.query_params.get("venue_id")
            or payload.get("venue_id")
            or ""
        )
        if not venue_id:
            reid = {
                "ok": False,
                "error": "camera_not_mapped",
                "device_id": device_id or None,
                "hint": "Register device_id → venue_id in /admin",
                "image_source": src,
                "payload_keys": payload_keys,
            }
        else:
            camera_id = str(
                payload.get("camera_id")
                or payload.get("did")
                or payload.get("deviceId")
                or payload.get("dname")
                or device_id
                or "camera"
            )
            event_meta = {k: payload.get(k) for k in ("msgType", "labelType", "did", "dname") if k in payload}
            if device_id:
                event_meta["device_id"] = device_id
            face_capture = hikvision_event.face_event(payload)
            external_event_id = str(
                payload.get("alarmId")
                or payload.get("id")
                or payload.get("external_event_id")
                or payload.get("token")
                or ""
            ) or hikvision_event.track_id(
                face_capture,
                face_picture=hikvision_event.is_face_picture(filename, face_capture),
            )
            try:
                reid = _ingest(
                    venue_id=normalize_venue_id(venue_id),
                    camera_id=camera_id,
                    crop_type=CropType.face,
                    image=image_bytes,
                    filename=str(filename),
                    external_event_id=external_event_id or None,
                    metadata=event_meta,
                    default_role=UserRole.visitor,
                    index_on_match=True,
                    match_threshold=None,
                    notify=True,
                    require_face=True,
                    endpoint=(
                        _ingest_path(request)
                        if face_ingest
                        else "/v1/camera/alarm"
                    ),
                )
            except Exception as exc:
                LOG.exception("camera reid ingest failed")
                reid = {"ok": False, "error": str(exc)}
    else:
        reid = {
            "ok": False,
            "error": "no_image",
            "device_id": device_id or None,
            "image_source": src or "none",
            "payload_keys": payload_keys,
            "file_fields": file_fields,
        }

    result["reid"] = reid
    result["acked"] = True
    return result


def _ingest_path(request: Request) -> str:
    """Public address the camera used, shown next to a device waiting for approval."""
    path = str(request.url.path or "")
    return "/api/v1/camera-ingest" if path.startswith("/api/v1/camera-ingest") else "/api/v1/face-ingest"


async def _face_ingest_handler(request: Request, source_hint: str = "") -> JSONResponse:
    """The live camera path. Both public gateways (face-ingest and camera-ingest) end here."""
    # Cameras often Test with empty GET; ack without writing a guest.
    raw = await request.body()
    query_device = ""
    for q_key, raw in (
        ("did", request.query_params.get("did")),
        ("deviceId", request.query_params.get("deviceId")),
        ("device_id", request.query_params.get("device_id")),
        ("deviceSerial", request.query_params.get("deviceSerial")),
        ("source_hint", source_hint),
    ):
        cand = _accept_device_value(raw or "")
        if cand and not looks_like_capture_event_id(cand):
            query_device = cand
            break
    if query_device and tenants.resolve_venue_for_device(query_device) is None:
        tenants.touch_pending_device(
            query_device,
            source="face-ingest-query",
            path=_ingest_path(request),
        )
    if request.method == "GET" and not raw.strip() and not request.query_params:
        return JSONResponse({"status": "ok"}, status_code=200)
    request.state.face_ingest_source_hint = (source_hint or "").strip()
    result = await _camera_alarm_handler(request, face_ingest=True)
    reid = result.get("reid") or {}
    return JSONResponse(
        {
            "ok": True,
            "acked": True,
            "pipeline": "sj-test-vision",
            "resource": "face_ingest",
            "source_hint": (source_hint or "").strip() or None,
            "action": reid.get("action"),
            "user_id": reid.get("user_id"),
            "short_key": reid.get("short_key") or "",
            "venue_id": reid.get("venue_id"),
            "display_name": reid.get("display_name") or "",
            "comment": reid.get("comment") or "",
            "similarity": reid.get("similarity"),
            "error": reid.get("error"),
            "quality": reid.get("quality"),
            "device_id": reid.get("device_id") or query_device or None,
            "image_source": reid.get("image_source"),
            "payload_keys": reid.get("payload_keys"),
            "file_fields": reid.get("file_fields"),
        },
        status_code=202,
    )


@app.api_route(
    "/api/v1/face-ingest",
    methods=["GET", "POST", "PUT"],
)
@app.api_route(
    "/api/v1/face-ingest/{source_hint}",
    methods=["GET", "POST", "PUT"],
)
async def face_ingest(request: Request, source_hint: str = "") -> JSONResponse:
    """Camera frames from the hostai-face-ingest gateway."""
    return await _face_ingest_handler(request, source_hint=source_hint)


@app.api_route(
    "/api/v1/camera-ingest",
    methods=["GET", "POST", "PUT"],
)
@app.api_route(
    "/api/v1/camera-ingest/{source_hint}",
    methods=["GET", "POST", "PUT"],
)
async def camera_ingest(request: Request, source_hint: str = "") -> JSONResponse:
    """Camera frames from the hostai-camera-ingest gateway.

    Cameras set up with the older address are recognized here directly, with no
    hop through HostAI Admin.
    """
    return await _face_ingest_handler(request, source_hint=source_hint)


@app.post("/v1/telegram/webhook")
@app.post("/v1/telegram/webhook/{venue_id}")
async def telegram_webhook(request: Request, venue_id: str | None = None) -> dict[str, Any]:
    provided = request.headers.get("x-telegram-bot-api-secret-token", "")
    venue = tenants.get_venue(venue_id) if venue_id else None
    if venue_id and not venue:
        raise HTTPException(404, "venue not found")
    if venue:
        expected = str(venue.get("telegram_webhook_secret") or "").strip()
        bot_token = str(venue.get("telegram_bot_token") or "").strip()
        resolved_venue = str(venue.get("venue_id"))
    else:
        expected = os.getenv("TELEGRAM_WEBHOOK_SECRET", "").strip()
        bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        resolved_venue = os.getenv("DEFAULT_VENUE_ID", "venue_demo")
    if expected and provided != expected:
        raise HTTPException(403, "invalid telegram secret")
    if not bot_token:
        raise HTTPException(503, "telegram bot token not configured for venue")
    try:
        update = await request.json()
    except Exception as exc:
        raise HTTPException(400, "invalid telegram update") from exc
    if not isinstance(update, dict):
        raise HTTPException(400, "invalid telegram update")
    try:
        handled = handle_telegram_update(
            users,
            update,
            venue_id=resolved_venue,
            bot_token=bot_token,
            vectors=vectors,
            tenants=tenants,
            collection_name=_collection_name(resolved_venue, CropType.face),
        )
    except Exception as exc:
        LOG.exception("telegram update failed")
        handled = {"ok": False, "error": str(exc)}
    return {"ok": True, "result": handled}


def _check_dashboard_key(request: Request) -> None:
    """Optional shared secret for owner-dashboard reads (set DASHBOARD_API_KEY)."""
    expected = (os.environ.get("DASHBOARD_API_KEY") or "").strip()
    if not expected:
        return
    got = (request.headers.get("X-Dashboard-Key") or "").strip()
    if not got or not hmac.compare_digest(got, expected):
        raise HTTPException(401, "unauthorized")


@app.get("/v1/analytics/visitors")
def visitor_analytics(
    request: Request,
    venue_id: str,
    since: float | None = None,
    device_id: str | None = None,
) -> dict[str, Any]:
    _check_dashboard_key(request)
    report = users.visitor_analytics(venue_id, since=since, device_id=device_id)
    return {"ok": True, **report}


@app.get("/v1/analytics/export")
def analytics_export(
    request: Request,
    venue_id: str,
    since: float | None = None,
) -> dict[str, Any]:
    """Guests + flat visits for hostai.kz/analytics dashboards."""
    _check_dashboard_key(request)
    venue = tenants.get_venue(venue_id)
    if not venue:
        raise HTTPException(404, "venue not found")
    payload = users.analytics_export(venue_id, since=since)
    return {
        "ok": True,
        "venue": {
            "venue_id": venue.get("venue_id") or venue_id,
            "name": venue.get("name") or venue_id,
            "active": bool(venue.get("active", True)),
            "product_line": venue.get("product_line") or "retail",
        },
        **payload,
    }


@app.get("/v1/telegram/media/{token}.jpg")
def telegram_media_image(token: str) -> Response:
    """Short-lived public JPEG for Telegram sendPhoto-by-URL (retail visitor cards)."""
    raw = tenants.get_telegram_media(token)
    if not raw:
        raise HTTPException(404, "media not found or expired")
    return Response(
        content=raw,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=120"},
    )


@app.get("/v1/users/{user_id}/face.jpg")
def user_face_image(request: Request, user_id: str, venue_id: str) -> Response:
    _check_dashboard_key(request)
    row = users.get(venue_id, user_id)
    if not row:
        raise HTTPException(404, "user not found")
    raw = users.face_bytes(row)
    if not raw:
        raise HTTPException(404, "no face")
    return Response(content=raw, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=60"})


def _hikvision_ok_xml(request_url: str = "") -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<ResponseStatus xmlns="http://www.hikvision.com/ver20/XMLSchema" version="2.0">'
        f"<requestURL>{request_url}</requestURL>"
        "<statusCode>1</statusCode>"
        "<statusString>OK</statusString>"
        "<subStatusCode>ok</subStatusCode>"
        "</ResponseStatus>"
    )


def _camera_probe_response(request_url: str = "/v1/camera/alarm") -> Response:
    # Hikvision Alarm Server expects ISAPI-style ResponseStatus XML on Test
    return Response(
        content=_hikvision_ok_xml(request_url),
        status_code=200,
        media_type="application/xml",
    )


@app.api_route(
    "/v1/camera/alarm",
    methods=["GET", "HEAD", "POST", "PUT", "PATCH", "OPTIONS", "DELETE"],
)
@app.api_route(
    "/detection",
    methods=["GET", "HEAD", "POST", "PUT", "PATCH", "OPTIONS", "DELETE"],
)
@app.api_route(
    "/sj-tests",
    methods=["GET", "HEAD", "POST", "PUT", "PATCH", "OPTIONS", "DELETE"],
)
@app.api_route(
    "/",
    methods=["POST", "PUT", "PATCH"],
)
async def camera_alarm_any(request: Request):
    path = request.url.path or "/v1/camera/alarm"
    if request.method in ("GET", "HEAD", "OPTIONS"):
        if request.method == "OPTIONS":
            return Response(
                status_code=200,
                headers={
                    "Allow": "GET, HEAD, POST, PUT, PATCH, OPTIONS",
                    "Access-Control-Allow-Origin": "*",
                    "Access-Control-Allow-Methods": "GET, HEAD, POST, PUT, PATCH, OPTIONS",
                    "Access-Control-Allow-Headers": "*",
                },
            )
        return _camera_probe_response(path)
    # Any body shape — JSON / multipart / XML / form-urlencoded / raw image / empty
    result = await _camera_alarm_handler(request)
    # Return Hikvision XML so Test / Alarm Server accept the ACK; include debug in header
    xml = _hikvision_ok_xml(path)
    return Response(
        content=xml,
        status_code=200,
        media_type="application/xml",
        headers={"X-SJ-Vision-Ok": "true", "X-SJ-Debug-Source": str((result.get("debug") or {}).get("image_source") or "")},
    )
