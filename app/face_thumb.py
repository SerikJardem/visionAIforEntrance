"""Encode a compact face thumbnail for owner-dashboard avatars."""
from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np

LOG = logging.getLogger("sj-test-vision.face_thumb")

AGE_BUCKETS = (
    (26, "18-25"),
    (36, "26-35"),
    (46, "36-45"),
    (56, "46-55"),
)


def face_quality_score(
    det_score: float | None,
    face_px: float | None,
    sharpness: float | None,
) -> float:
    """Higher is better; used for avatars and gallery vector ranking."""
    ds = max(float(det_score or 0.0), 0.0)
    fp = max(float(face_px or 0.0), 0.0)
    sh = max(float(sharpness or 0.0), 0.0)
    return ds * math.log1p(fp) * math.log1p(sh)


def gallery_metrics_from_embed(embed_meta: dict[str, Any] | None, *, now: float | None = None) -> dict[str, Any]:
    """Payload fields stored on each Qdrant/Firestore gallery point (Phase A)."""
    meta = embed_meta if isinstance(embed_meta, dict) else {}
    det = meta.get("det_score")
    face_px = meta.get("face_px")
    sharp = meta.get("sharpness")
    try:
        det_f = float(det) if det is not None else 0.0
    except (TypeError, ValueError):
        det_f = 0.0
    try:
        face_f = float(face_px) if face_px is not None else 0.0
    except (TypeError, ValueError):
        face_f = 0.0
    try:
        sharp_f = float(sharp) if sharp is not None else 0.0
    except (TypeError, ValueError):
        sharp_f = 0.0
    return {
        "face_quality": face_quality_score(det_f, face_f, sharp_f),
        "det_score": det_f,
        "face_px": face_f,
        "sharpness": sharp_f,
        "sharpness_band": sharpness_band(sharp_f),
        "associated_at": float(now if now is not None else time.time()),
    }


def sharpness_band(sharpness: float | None) -> int:
    """Log-spaced Laplacian-var band for condition diversity (Phase C)."""
    s = max(float(sharpness or 0.0), 0.0)
    # width 1.2 → ~0..6 across typical 0..2000 sharpness
    return int(math.log1p(s) / 1.2)


def point_sharpness_band(point: dict[str, Any] | None) -> int | None:
    """Stored band, or derive from sharpness; None if legacy/missing."""
    if not point:
        return None
    payload = point.get("payload") if isinstance(point.get("payload"), dict) else {}
    raw_band = point.get("sharpness_band", payload.get("sharpness_band"))
    if raw_band is not None:
        try:
            return int(raw_band)
        except (TypeError, ValueError):
            pass
    raw_sh = point.get("sharpness", payload.get("sharpness"))
    if raw_sh is None:
        return None
    try:
        return sharpness_band(float(raw_sh))
    except (TypeError, ValueError):
        return None


def conditions_similar(
    band_a: int | None,
    band_b: int | None,
    *,
    min_delta: int = 1,
) -> bool:
    """True when bands match (or either unknown — cannot prove diversity)."""
    if band_a is None or band_b is None:
        return True
    return abs(int(band_a) - int(band_b)) < max(int(min_delta), 1)


def gallery_point_quality(point: dict[str, Any] | None) -> float:
    """Read quality from a list_user_points row; missing → 0 (evict-first later)."""
    if not point:
        return 0.0
    if point.get("face_quality") is not None:
        try:
            return float(point["face_quality"])
        except (TypeError, ValueError):
            pass
    payload = point.get("payload") if isinstance(point.get("payload"), dict) else {}
    try:
        return float(payload.get("face_quality") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _gallery_associated_at(point: dict[str, Any]) -> float:
    payload = point.get("payload") if isinstance(point.get("payload"), dict) else {}
    raw = point.get("associated_at", payload.get("associated_at"))
    try:
        return float(raw or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _gallery_pose(point: dict[str, Any]) -> dict[str, float]:
    raw = point.get("pose")
    if not raw:
        payload = point.get("payload") if isinstance(point.get("payload"), dict) else {}
        raw = payload.get("pose")
    return raw if isinstance(raw, dict) else {}


def _pose_distance_deg(a: dict[str, float], b: dict[str, float]) -> float:
    keys = ("yaw", "pitch", "roll")
    acc = 0.0
    for k in keys:
        da = abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0)))
        da = min(da, 360.0 - da)
        acc += da * da
    return math.sqrt(acc)


def sort_gallery_points(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Best quality first; tie-break newer associated_at."""
    return sorted(
        points,
        key=lambda p: (gallery_point_quality(p), _gallery_associated_at(p)),
        reverse=True,
    )


def pick_evict_candidate(
    points: list[dict[str, Any]],
    *,
    new_pose: dict[str, float] | None = None,
    quality_tie_eps: float = 1e-6,
) -> dict[str, Any] | None:
    """Lowest face_quality; among near-ties prefer pose-redundant with new_pose."""
    if not points:
        return None
    min_q = min(gallery_point_quality(p) for p in points)
    weak = [p for p in points if gallery_point_quality(p) <= min_q + quality_tie_eps]
    if len(weak) == 1:
        return weak[0]
    if new_pose:

        def _redundancy(p: dict[str, Any]) -> tuple[float, float]:
            old = _gallery_pose(p)
            # Prefer deleting the most pose-similar to the new view; no-pose last.
            if not old:
                return (float("inf"), _gallery_associated_at(p))
            return (_pose_distance_deg(new_pose, old), _gallery_associated_at(p))

        return min(weak, key=_redundancy)
    # No new pose: evict oldest among weakest.
    return min(weak, key=_gallery_associated_at)


def plan_gallery_evictions(
    existing: list[dict[str, Any]],
    *,
    new_quality: float,
    new_pose: dict[str, float] | None,
    max_associations: int,
) -> tuple[list[dict[str, Any]], str]:
    """At/over cap: points to delete before insert, or [] + skip reason.

    Returns (victims, reason). Empty victims + non-empty reason ⇒ do not associate.
    """
    if max_associations <= 0:
        return [], "limit_reached:0"
    if len(existing) < max_associations:
        return [], ""

    try:
        new_q = float(new_quality)
    except (TypeError, ValueError):
        new_q = 0.0

    remaining = list(existing)
    victims: list[dict[str, Any]] = []
    # Make room for one insert: need len(remaining) <= max-1 after deletions.
    while len(remaining) >= max_associations:
        victim = pick_evict_candidate(remaining, new_pose=new_pose)
        if victim is None:
            return [], f"limit_reached:{max_associations}"
        old_q = gallery_point_quality(victim)
        # First (weakest) slot must not degrade the gallery; extras (overfill) always go.
        if not victims and new_q + 1e-9 < old_q:
            return [], f"weaker_than_gallery:q_new={new_q:.4f}:q_old={old_q:.4f}"
        victims.append(victim)
        vid = str(victim.get("id") or "")
        remaining = [p for p in remaining if str(p.get("id") or "") != vid]

    first = victims[0]
    old_q = gallery_point_quality(first)
    reason = f"replaced_weakest:q_old={old_q:.4f}:q_new={new_q:.4f}:n={len(victims)}"
    return victims, reason


def age_to_range(age: Any) -> str:
    if age is None:
        return ""
    try:
        years = int(round(float(age)))
    except (TypeError, ValueError):
        return ""
    if years < 0:
        return ""
    for upper, label in AGE_BUCKETS:
        if years < upper:
            return label
    return "56+"


def gender_from_face(face: Any) -> str:
    sex = str(getattr(face, "sex", "") or "").strip().upper()
    if sex in {"M", "MALE"}:
        return "male"
    if sex in {"F", "FEMALE"}:
        return "female"
    raw = getattr(face, "gender", None)
    try:
        if raw is None:
            return ""
        # InsightFace: 1 = male, 0 = female
        return "male" if int(raw) == 1 else "female"
    except (TypeError, ValueError):
        return ""


def letterbox_to_square(
    img: np.ndarray,
    *,
    size: int = 320,
    fill: tuple[int, int, int] = (16, 16, 20),
) -> np.ndarray:
    """Center image on a square canvas (no content crop), then resize to size."""
    import cv2

    h, w = img.shape[:2]
    side = max(int(h), int(w), 1)
    canvas = np.full((side, side, 3), fill, dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = img
    if side != size:
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return canvas


def thumb_looks_usable(image_bytes: bytes | None) -> bool:
    """False for hairline strips that cannot support human review."""
    import cv2

    if not image_bytes:
        return False
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return False
    h, w = img.shape[:2]
    if min(h, w) < 48:
        return False
    aspect = w / float(h)
    return 0.55 <= aspect <= 1.85


def normalize_review_jpeg(image_bytes: bytes, *, size: int = 320) -> bytes | None:
    """Upscale + letterbox skinny legacy thumbs so ops UI is not a hairline."""
    import cv2

    if not image_bytes:
        return None
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    square = letterbox_to_square(img, size=size)
    ok, buf = cv2.imencode(".jpg", square, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return bytes(buf) if ok else None


def encode_face_thumb(
    image_bytes: bytes,
    bbox: list[float] | None,
    *,
    max_b64: int = 60000,
    pad: float = 0.55,
    max_side: int = 320,
    square: bool = True,
    full_frame: bool = False,
) -> bytes | None:
    """Crop around face (square + pad) or downscale full frame; JPEG under max_b64.

    Output is letterboxed to a square when ``square=True`` so review UIs never
    get thin vertical strips. ``full_frame=True`` skips bbox crop (ops debug).
    """
    import base64
    import cv2

    if not image_bytes:
        return None
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    work = img
    h, w = img.shape[:2]
    if (not full_frame) and bbox and len(bbox) >= 4:
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        except (TypeError, ValueError):
            x1 = y1 = x2 = y2 = 0.0
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)
        x1p = max(0, int(x1 - bw * pad))
        y1p = max(0, int(y1 - bh * pad))
        x2p = min(w, int(x2 + bw * pad))
        y2p = min(h, int(y2 + bh * pad))
        if square and x2p > x1p and y2p > y1p:
            cw = x2p - x1p
            ch = y2p - y1p
            # Prefer a roomy square: at least ~2.2× face and ≥35% of short side.
            side_px = max(
                cw,
                ch,
                int(max(bw, bh) * 2.2),
                int(min(w, h) * 0.35),
                96,
            )
            if side_px > min(w, h):
                # Cannot fit a square crop — keep the full frame instead of a strip.
                work = img
            else:
                cx = (x1p + x2p) // 2
                cy = (y1p + y2p) // 2
                x1s = max(0, cx - side_px // 2)
                y1s = max(0, cy - side_px // 2)
                x2s = min(w, x1s + side_px)
                y2s = min(h, y1s + side_px)
                if x2s - x1s < side_px:
                    x1s = max(0, x2s - side_px)
                if y2s - y1s < side_px:
                    y1s = max(0, y2s - side_px)
                work = img[y1s:y2s, x1s:x2s]
        elif x2p > x1p and y2p > y1p:
            work = img[y1p:y2p, x1p:x2p]

    # Legacy / edge case: still a hairline → fall back to full frame.
    wh, ww = work.shape[:2]
    if min(wh, ww) > 0 and (ww / float(wh) < 0.55 or wh / float(ww) < 0.55):
        work = img

    if square:
        work = letterbox_to_square(work, size=max_side)
    else:
        side = max(work.shape[0], work.shape[1])
        if side > max_side:
            scale = max_side / float(side)
            work = cv2.resize(
                work,
                (max(1, int(work.shape[1] * scale)), max(1, int(work.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )

    for quality in (85, 70, 55, 40, 28):
        ok, buf = cv2.imencode(".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            continue
        raw = bytes(buf)
        if len(base64.b64encode(raw)) <= max_b64:
            return raw

    # Last resort: shrink further
    for scale in (0.75, 0.5, 0.35):
        small = cv2.resize(
            work,
            (max(1, int(work.shape[1] * scale)), max(1, int(work.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 28])
        if not ok:
            continue
        raw = bytes(buf)
        if len(base64.b64encode(raw)) <= max_b64:
            return raw

    LOG.warning("encode_face_thumb could not fit under max_b64=%s", max_b64)
    return None
