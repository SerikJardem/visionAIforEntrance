"""Entrance-approach face quality gates for enrollment (create).

Create gating is occlusion-first: InsightFace 5-point landmarks must still look
like two eyes / nose / mouth. Absolute yaw/pitch/roll are only a hard ceiling
for extreme profiles — mild three-quarter walk-ins with healthy landmarks
should enroll. Novel-pose association on match stays pose-driven in main.py.
"""

from __future__ import annotations

import math
import os
from typing import Any

# Hard ceilings only (occlusion/landmarks are the primary create gate).
# 51–52° three-quarter with both eyes visible should still enroll.
MAX_YAW_DEG = float(os.getenv("FACE_QUALITY_MAX_YAW_DEG", "60"))
MAX_PITCH_DEG = float(os.getenv("FACE_QUALITY_MAX_PITCH_DEG", "45"))
MAX_ROLL_DEG = float(os.getenv("FACE_QUALITY_MAX_ROLL_DEG", "35"))
MIN_DET_SCORE = float(os.getenv("FACE_QUALITY_MIN_DET_SCORE", "0.60"))
MIN_SHARPNESS = float(os.getenv("FACE_QUALITY_MIN_SHARPNESS", "45"))
MIN_FACE_PX = float(os.getenv("FACE_QUALITY_MIN_FACE_PX", "20"))
# Landmark geometry (InsightFace kps: L-eye, R-eye, nose, L-mouth, R-mouth).
MIN_EYE_DIST_RATIO = float(os.getenv("FACE_QUALITY_MIN_EYE_DIST_RATIO", "0.22"))
MIN_MOUTH_DIST_RATIO = float(os.getenv("FACE_QUALITY_MIN_MOUTH_DIST_RATIO", "0.12"))
MAX_NOSE_LATERAL_RATIO = float(os.getenv("FACE_QUALITY_MAX_NOSE_LATERAL_RATIO", "0.35"))
MIN_LANDMARK_SPAN_RATIO = float(os.getenv("FACE_QUALITY_MIN_LANDMARK_SPAN_RATIO", "0.28"))
REQUIRE_LANDMARKS = os.getenv("FACE_QUALITY_REQUIRE_LANDMARKS", "true").lower() == "true"
GATE_CREATE = os.getenv("FACE_QUALITY_GATE_CREATE", "true").lower() == "true"
GATE_MATCH_ASSOCIATE = os.getenv("FACE_QUALITY_GATE_MATCH_ASSOCIATE", "true").lower() == "true"
DEFAULT_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.45"))

# Initial per-venue quality policies calibrated from 6h CV audit (safe floors).
DEFAULT_VENUE_QUALITY_POLICIES: dict[str, dict[str, Any]] = {
    # Retail overhead entrance cam: sharp crops (median ~180), reject hooded ~55° walk-bys.
    "akula-jubanovyh": {
        "sharpness_min": 60.0,
        "det_score_min": 0.65,
        "face_px_min": 32.0,
        "max_yaw_deg": 50.0,
        "max_pitch_deg": 40.0,
        "max_roll_deg": 35.0,
        "match_threshold": 0.45,
        "gate_create": True,
        "gate_match_associate": True,
    },
    # HoReCa indoor intercom/domophone: large soft-focus frontal faces (sharpness 15-38, px 147-302).
    "ng-7hills": {
        "sharpness_min": 16.0,
        "det_score_min": 0.62,
        "face_px_min": 55.0,
        "max_yaw_deg": 50.0,
        "max_pitch_deg": 40.0,
        "max_roll_deg": 35.0,
        "match_threshold": 0.45,
        "gate_create": True,
        "gate_match_associate": True,
    },
    # HoReCa steep high-overhead doorway: natural downward pitch 25-55°, noisy crisp sensor.
    "shishka-markova": {
        "sharpness_min": 55.0,
        "det_score_min": 0.62,
        "face_px_min": 35.0,
        "max_yaw_deg": 55.0,
        "max_pitch_deg": 55.0,
        "max_roll_deg": 35.0,
        "match_threshold": 0.45,
        "gate_create": True,
        "gate_match_associate": True,
    },
    # HoReCa bright angled lobby cam: off-axis yaw/roll + downward tilt.
    "hookahplace-estet-2": {
        "sharpness_min": 60.0,
        "det_score_min": 0.62,
        "face_px_min": 32.0,
        "max_yaw_deg": 55.0,
        "max_pitch_deg": 50.0,
        "max_roll_deg": 42.0,
        "match_threshold": 0.45,
        "gate_create": True,
        "gate_match_associate": True,
    },
}

_FLOAT_POLICY_BOUNDS: dict[str, tuple[float, float]] = {
    "sharpness_min": (0.0, 5000.0),
    "det_score_min": (0.1, 0.99),
    "face_px_min": (12.0, 1000.0),
    "max_yaw_deg": (15.0, 90.0),
    "max_pitch_deg": (15.0, 90.0),
    "max_roll_deg": (10.0, 90.0),
    "match_threshold": (0.2, 0.95),
    "landmark_min_eye_dist_ratio": (0.05, 0.6),
    "landmark_min_mouth_dist_ratio": (0.02, 0.5),
    "landmark_max_nose_lateral_ratio": (0.1, 0.8),
    "landmark_min_span_ratio": (0.05, 0.8),
    "sharpness_percentile": (0.0, 100.0),
}

_POLICY_KEY_ALIASES: dict[str, str] = {
    "min_sharpness": "sharpness_min",
    "min_det_score": "det_score_min",
    "min_face_px": "face_px_min",
    "min_eye_dist_ratio": "landmark_min_eye_dist_ratio",
    "min_mouth_dist_ratio": "landmark_min_mouth_dist_ratio",
    "max_nose_lateral_ratio": "landmark_max_nose_lateral_ratio",
    "min_landmark_span_ratio": "landmark_min_span_ratio",
    "landmark_min_landmark_span_ratio": "landmark_min_span_ratio",
    "require_landmarks": "landmark_require",
}

_BOOL_POLICY_KEYS = frozenset({"gate_create", "gate_match_associate", "landmark_require"})


def normalize_quality_policy(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize sparse per-venue quality_policy overrides."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None:
            continue
        key = _POLICY_KEY_ALIASES.get(str(k).strip(), str(k).strip())
        if key in _FLOAT_POLICY_BOUNDS:
            try:
                num = float(v)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(num):
                continue
            lo, hi = _FLOAT_POLICY_BOUNDS[key]
            out[key] = round(max(lo, min(hi, num)), 4)
        elif key in _BOOL_POLICY_KEYS:
            if isinstance(v, str):
                out[key] = v.strip().lower() in {"1", "true", "yes", "on"}
            else:
                out[key] = bool(v)
    return out


def resolve_quality_policy(
    policy: dict[str, Any] | None = None,
    *,
    default_match_threshold: float | None = None,
) -> dict[str, Any]:
    """Merge global env defaults with per-venue quality_policy overrides."""
    base: dict[str, Any] = {
        "sharpness_min": MIN_SHARPNESS,
        "det_score_min": MIN_DET_SCORE,
        "face_px_min": MIN_FACE_PX,
        "max_yaw_deg": MAX_YAW_DEG,
        "max_pitch_deg": MAX_PITCH_DEG,
        "max_roll_deg": MAX_ROLL_DEG,
        "match_threshold": (
            DEFAULT_MATCH_THRESHOLD
            if default_match_threshold is None
            else float(default_match_threshold)
        ),
        "gate_create": GATE_CREATE,
        "gate_match_associate": GATE_MATCH_ASSOCIATE,
        "landmark_require": REQUIRE_LANDMARKS,
        "landmark_min_eye_dist_ratio": MIN_EYE_DIST_RATIO,
        "landmark_min_mouth_dist_ratio": MIN_MOUTH_DIST_RATIO,
        "landmark_max_nose_lateral_ratio": MAX_NOSE_LATERAL_RATIO,
        "landmark_min_span_ratio": MIN_LANDMARK_SPAN_RATIO,
        "sharpness_percentile": None,
    }
    overrides = normalize_quality_policy(policy)
    base.update(overrides)
    return base

def _dist(a: list[float], b: list[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _landmark_geometry(
    kps: list[list[float]],
    bbox: list[float] | None,
    *,
    min_eye_dist_ratio: float = MIN_EYE_DIST_RATIO,
    min_mouth_dist_ratio: float = MIN_MOUTH_DIST_RATIO,
    max_nose_lateral_ratio: float = MAX_NOSE_LATERAL_RATIO,
    min_landmark_span_ratio: float = MIN_LANDMARK_SPAN_RATIO,
) -> tuple[list[str], dict[str, float | None]]:
    """Reject extreme side/back profiles via 5-point landmark geometry.

    InsightFace order: left_eye, right_eye, nose, left_mouth, right_mouth.
    Profile / back-of-head shots collapse eye distance, shove the nose to the
    box edge, or lose a coherent eye→nose→mouth stack.
    """
    reasons: list[str] = []
    metrics: dict[str, float | None] = {
        "eye_dist_ratio": None,
        "mouth_dist_ratio": None,
        "nose_lateral_ratio": None,
        "landmark_span_ratio": None,
    }
    if len(kps) < 5:
        reasons.append("kps_incomplete")
        return reasons, metrics

    left_eye, right_eye, nose, left_mouth, right_mouth = kps[:5]
    eye_dist = _dist(left_eye, right_eye)
    mouth_dist = _dist(left_mouth, right_mouth)

    face_w = None
    face_h = None
    if bbox is not None and len(bbox) >= 4:
        face_w = max(float(bbox[2]) - float(bbox[0]), 1.0)
        face_h = max(float(bbox[3]) - float(bbox[1]), 1.0)
    # Fall back to landmark span if bbox missing.
    xs = [float(p[0]) for p in kps[:5]]
    ys = [float(p[1]) for p in kps[:5]]
    span_w = max(max(xs) - min(xs), 1e-6)
    span_h = max(max(ys) - min(ys), 1e-6)
    ref_w = face_w if face_w is not None else span_w
    ref_h = face_h if face_h is not None else span_h

    eye_ratio = eye_dist / ref_w
    mouth_ratio = mouth_dist / ref_w
    span_ratio = span_w / ref_w
    eye_mid_x = 0.5 * (float(left_eye[0]) + float(right_eye[0]))
    eye_mid_y = 0.5 * (float(left_eye[1]) + float(right_eye[1]))
    mouth_mid_y = 0.5 * (float(left_mouth[1]) + float(right_mouth[1]))
    nose_lateral = abs(float(nose[0]) - eye_mid_x) / ref_w

    metrics["eye_dist_ratio"] = round(eye_ratio, 4)
    metrics["mouth_dist_ratio"] = round(mouth_ratio, 4)
    metrics["nose_lateral_ratio"] = round(nose_lateral, 4)
    metrics["landmark_span_ratio"] = round(span_ratio, 4)

    if eye_ratio < min_eye_dist_ratio:
        reasons.append(f"eye_dist:{eye_ratio:.3f}<{min_eye_dist_ratio}")
    if mouth_ratio < min_mouth_dist_ratio:
        reasons.append(f"mouth_dist:{mouth_ratio:.3f}<{min_mouth_dist_ratio}")
    if nose_lateral > max_nose_lateral_ratio:
        reasons.append(f"nose_lateral:{nose_lateral:.3f}>{max_nose_lateral_ratio}")
    if span_ratio < min_landmark_span_ratio:
        reasons.append(f"landmark_span:{span_ratio:.3f}<{min_landmark_span_ratio}")

    # Frontal-ish stack: eyes above nose above mouth (allow mild pitch slack).
    if not (eye_mid_y < float(nose[1]) < mouth_mid_y):
        reasons.append("landmark_order")

    # Both eyes should sit inside the face box (profiles shove one out / on edge).
    if face_w is not None and face_h is not None and bbox is not None:
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        margin_x = 0.02 * face_w
        margin_y = 0.02 * face_h
        for label, pt in (("left_eye", left_eye), ("right_eye", right_eye)):
            px, py = float(pt[0]), float(pt[1])
            if not (x1 + margin_x <= px <= x2 - margin_x and y1 + margin_y <= py <= y2 - margin_y):
                reasons.append(f"{label}_oob")

    # Collapsed / mirrored junk: eyes nearly on top of each other vertically
    # while horizontal span is tiny relative to height → back/side of head.
    if eye_dist < 0.08 * ref_h:
        reasons.append(f"eye_collapse:{eye_dist:.1f}")

    return reasons, metrics


def evaluate_face_quality(
    embed_meta: dict[str, Any] | None,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return {ok, reasons[], metrics{}} for enrollment quality.

    Landmarks / occlusion decide first. Absolute pose angles are a hard
    ceiling only — three-quarter faces with both eyes visible should pass
    even when yaw is in the 40–55° band. Pose novelty for extra vectors is
    handled separately at associate time.
    """
    eff = resolve_quality_policy(policy)
    max_yaw_deg = float(eff["max_yaw_deg"])
    max_pitch_deg = float(eff["max_pitch_deg"])
    max_roll_deg = float(eff["max_roll_deg"])
    min_det_score = float(eff["det_score_min"])
    min_sharpness = float(eff["sharpness_min"])
    min_face_px = float(eff["face_px_min"])
    min_eye_dist_ratio = float(eff["landmark_min_eye_dist_ratio"])
    min_mouth_dist_ratio = float(eff["landmark_min_mouth_dist_ratio"])
    max_nose_lateral_ratio = float(eff["landmark_max_nose_lateral_ratio"])
    min_landmark_span_ratio = float(eff["landmark_min_span_ratio"])
    require_landmarks = bool(eff["landmark_require"])

    meta = embed_meta or {}
    pose = meta.get("pose") if isinstance(meta.get("pose"), dict) else {}
    yaw = abs(float(pose.get("yaw") or 0.0))
    pitch = abs(float(pose.get("pitch") or 0.0))
    roll = abs(float(pose.get("roll") or 0.0))
    det_score = float(meta.get("det_score") or 0.0)
    sharpness = meta.get("sharpness")
    face_px = meta.get("face_px")
    bbox = meta.get("bbox") if isinstance(meta.get("bbox"), (list, tuple)) else None
    kps = meta.get("kps")

    reasons: list[str] = []
    if meta.get("faces_detected") == 0:
        reasons.append("no_face")
    if det_score and det_score < min_det_score:
        reasons.append(f"det_score:{det_score:.3f}<{min_det_score}")
    if sharpness is not None and float(sharpness) < min_sharpness:
        reasons.append(f"sharpness:{float(sharpness):.1f}<{min_sharpness}")
    if face_px is not None and float(face_px) < min_face_px:
        reasons.append(f"face_px:{float(face_px):.0f}<{min_face_px}")

    landmark_metrics: dict[str, float | None] = {
        "eye_dist_ratio": None,
        "mouth_dist_ratio": None,
        "nose_lateral_ratio": None,
        "landmark_span_ratio": None,
    }
    # Real InsightFace detections always set faces_detected to 0/1. Stub leaves None.
    if require_landmarks and meta.get("faces_detected") == 1:
        if not isinstance(kps, list) or len(kps) < 5:
            reasons.append("kps_missing")
        else:
            try:
                pts = [[float(p[0]), float(p[1])] for p in kps[:5]]
            except (TypeError, ValueError, IndexError):
                reasons.append("kps_invalid")
                pts = []
            if pts:
                bbox_list = [float(v) for v in bbox[:4]] if bbox is not None and len(bbox) >= 4 else None
                lm_reasons, landmark_metrics = _landmark_geometry(
                    pts,
                    bbox_list,
                    min_eye_dist_ratio=min_eye_dist_ratio,
                    min_mouth_dist_ratio=min_mouth_dist_ratio,
                    max_nose_lateral_ratio=max_nose_lateral_ratio,
                    min_landmark_span_ratio=min_landmark_span_ratio,
                )
                reasons.extend(lm_reasons)

    # Hard pose ceiling only. Healthy landmarks ⇒ allow three-quarter yaw;
    # collapsed landmarks already rejected above. Association novelty uses pose
    # separately in _should_associate.
    if pose:
        if yaw > max_yaw_deg:
            reasons.append(f"yaw:{yaw:.1f}>{max_yaw_deg}")
        if pitch > max_pitch_deg:
            reasons.append(f"pitch:{pitch:.1f}>{max_pitch_deg}")
        if roll > max_roll_deg:
            reasons.append(f"roll:{roll:.1f}>{max_roll_deg}")
    elif meta.get("faces_detected"):
        reasons.append("pose_missing")

    return {
        "ok": not reasons,
        "reasons": reasons,
        "metrics": {
            "yaw": round(yaw, 2) if pose else None,
            "pitch": round(pitch, 2) if pose else None,
            "roll": round(roll, 2) if pose else None,
            "det_score": round(det_score, 4) if det_score else None,
            "sharpness": None if sharpness is None else round(float(sharpness), 2),
            "face_px": None if face_px is None else round(float(face_px), 1),
            **landmark_metrics,
            "limits": {
                "max_yaw_deg": max_yaw_deg,
                "max_pitch_deg": max_pitch_deg,
                "max_roll_deg": max_roll_deg,
                "min_det_score": min_det_score,
                "min_sharpness": min_sharpness,
                "min_face_px": min_face_px,
                "min_eye_dist_ratio": min_eye_dist_ratio,
                "min_mouth_dist_ratio": min_mouth_dist_ratio,
                "max_nose_lateral_ratio": max_nose_lateral_ratio,
                "min_landmark_span_ratio": min_landmark_span_ratio,
                "match_threshold": float(eff["match_threshold"]),
                "sharpness_percentile": eff.get("sharpness_percentile"),
                "create_gate": "occlusion_primary",
            },
        },
    }
