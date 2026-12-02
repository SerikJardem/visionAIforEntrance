from __future__ import annotations

import hashlib
import logging
import os
from typing import Any

import numpy as np

LOG = logging.getLogger("sj-test-vision.embed")

FACE_DIM = int(os.getenv("FACE_EMBED_DIM", "512"))
BODY_DIM = int(os.getenv("BODY_EMBED_DIM", "512"))
USE_INSIGHTFACE = os.getenv("USE_INSIGHTFACE", "true").lower() == "true"
FACE_ENHANCE = os.getenv("FACE_ENHANCE", "false").lower() == "true"


class EmbedderRouter:
    def __init__(self) -> None:
        self._face = None
        self._face_backend = "stub"
        self._warm = False

    def warmup(self) -> None:
        if self._warm:
            return
        if USE_INSIGHTFACE:
            try:
                from insightface.app import FaceAnalysis

                providers = os.getenv("ONNX_PROVIDERS", "CPUExecutionProvider").split(",")
                root = os.getenv("INSIGHTFACE_HOME", "/tmp/insightface")
                fa = FaceAnalysis(
                    name=os.getenv("INSIGHTFACE_MODEL", "buffalo_l"),
                    root=root,
                    providers=providers,
                )
                fa.prepare(ctx_id=int(os.getenv("INSIGHTFACE_CTX_ID", "-1")), det_size=(640, 640))
                self._face = fa
                self._face_backend = "insightface_buffalo_l"
                # one dummy pass to load kernels
                dummy = np.zeros((64, 64, 3), dtype=np.uint8)
                try:
                    fa.get(dummy)
                except Exception:
                    pass
                LOG.info("InsightFace warmed")
            except Exception as exc:
                LOG.warning("InsightFace unavailable (%s); stub embeddings", exc)
        self._warm = True

    def status(self) -> dict[str, Any]:
        return {
            "face": self._face_backend,
            "body": "stub_hash",
            "full": "stub_hash",
            "warm": self._warm,
            "face_dim": FACE_DIM,
            "body_dim": BODY_DIM,
            "face_enhance": FACE_ENHANCE,
        }

    def dim_for(self, modality: str) -> int:
        return FACE_DIM if modality == "face" else BODY_DIM

    def embed(self, modality: str, image_bytes: bytes) -> tuple[list[float], dict[str, Any]]:
        self.warmup()
        if modality == "face" and self._face is not None:
            return self._embed_face_insight(image_bytes)
        return self._embed_stub(image_bytes, self.dim_for(modality), modality)

    def _embed_face_insight(self, image_bytes: bytes) -> tuple[list[float], dict[str, Any]]:
        import cv2

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not decode image")
        variants = [("original", img)]
        if FACE_ENHANCE:
            variants.append(("enhanced", enhance_low_quality_face(img)))
        best_face = None
        best_source = "original"
        best_img = img
        best_score = -1.0
        for source, candidate in variants:
            found = self._face.get(candidate)
            if not found:
                continue
            face = max(found, key=lambda f: float(getattr(f, "det_score", 0.0)))
            score = float(getattr(face, "det_score", 0.0))
            if score > best_score:
                best_face = face
                best_source = source
                best_img = candidate
                best_score = score
        if best_face is None:
            vec, meta = self._embed_stub(image_bytes, FACE_DIM, "face_noface_stub")
            meta["faces_detected"] = 0
            meta["pose"] = None
            meta["kps"] = None
            meta["enhance"] = "none"
            return vec, meta
        face = best_face
        emb = np.asarray(face.normed_embedding, dtype=np.float32)
        out = np.zeros(FACE_DIM, dtype=np.float32)
        n = min(FACE_DIM, emb.shape[0])
        out[:n] = emb[:n]
        pose = None
        raw_pose = getattr(face, "pose", None)
        if raw_pose is not None:
            # InsightFace: typically pitch, yaw, roll in degrees
            vals = [float(x) for x in list(raw_pose)[:3]]
            while len(vals) < 3:
                vals.append(0.0)
            pose = {"pitch": vals[0], "yaw": vals[1], "roll": vals[2]}
        face_px, sharpness, bbox = _face_crop_quality(best_img, face)
        kps = _face_kps(face)
        # Detection may run on an upscaled enhance() frame — map geometry back to
        # the original decode so avatar crops (encode_face_thumb on raw bytes) align.
        oh, ow = img.shape[:2]
        eh, ew = best_img.shape[:2]
        if (oh, ow) != (eh, ew) and eh > 0 and ew > 0:
            sx = ow / float(ew)
            sy = oh / float(eh)
            if bbox and len(bbox) >= 4:
                bbox = [bbox[0] * sx, bbox[1] * sy, bbox[2] * sx, bbox[3] * sy]
            if kps:
                kps = [[p[0] * sx, p[1] * sy] for p in kps]
        from app.face_thumb import age_to_range, gender_from_face

        gender = gender_from_face(face)
        age_raw = getattr(face, "age", None)
        try:
            age_val = float(age_raw) if age_raw is not None else None
        except (TypeError, ValueError):
            age_val = None
        return out.tolist(), {
            "backend": self._face_backend,
            "faces_detected": 1,
            "det_score": float(getattr(face, "det_score", 0.0)),
            "pose": pose,
            "enhance": best_source,
            "face_px": face_px,
            "sharpness": sharpness,
            "bbox": bbox,
            "kps": kps,
            "gender": gender,
            "age": age_val,
            "age_range": age_to_range(age_val),
        }

    def _embed_stub(self, image_bytes: bytes, dim: int, label: str) -> tuple[list[float], dict[str, Any]]:
        h = hashlib.sha256(image_bytes).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
        vec = rng.standard_normal(dim).astype(np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        pose = {
            "yaw": float((int.from_bytes(h[8:10], "big") % 120) - 60),
            "pitch": float((int.from_bytes(h[10:12], "big") % 60) - 30),
            "roll": float((int.from_bytes(h[12:14], "big") % 40) - 20),
        }
        return vec.tolist(), {"backend": f"stub:{label}", "faces_detected": None, "pose": pose}


def _face_kps(face: Any) -> list[list[float]] | None:
    """InsightFace 5-point landmarks: L-eye, R-eye, nose, L-mouth, R-mouth."""
    raw = getattr(face, "kps", None)
    if raw is None:
        return None
    try:
        pts = [[float(p[0]), float(p[1])] for p in list(raw)[:5]]
    except Exception:
        return None
    return pts if len(pts) == 5 else None


def _face_crop_quality(img: np.ndarray, face: Any) -> tuple[float | None, float | None, list[float] | None]:
    """Return (min_side_px, laplacian_var, bbox_xyxy) for enrollment gates."""
    import cv2

    raw_bbox = getattr(face, "bbox", None)
    if raw_bbox is None:
        return None, None, None
    try:
        x1, y1, x2, y2 = [float(v) for v in list(raw_bbox)[:4]]
    except Exception:
        return None, None, None
    h, w = img.shape[:2]
    x1i = max(0, int(x1))
    y1i = max(0, int(y1))
    x2i = min(w, int(x2))
    y2i = min(h, int(y2))
    if x2i <= x1i or y2i <= y1i:
        return None, None, [x1, y1, x2, y2]
    crop = img[y1i:y2i, x1i:x2i]
    face_px = float(min(crop.shape[0], crop.shape[1]))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return face_px, sharpness, [x1, y1, x2, y2]


def enhance_low_quality_face(img: np.ndarray) -> np.ndarray:
    """Lift the small, dark, and soft frames these entrance cameras actually send.

    buffalo_l still embeds the face. This only makes the detector more likely to
    find one: upscale a tiny frame, soften compression noise, and open the shadows.
    """
    import cv2

    height, width = img.shape[:2]
    work = img
    short_side = min(height, width)
    if short_side < 480:
        scale = 2.0 if short_side < 240 else 1.5
        work = cv2.resize(work, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    work = cv2.bilateralFilter(work, d=5, sigmaColor=35, sigmaSpace=35)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    lightness, green_red, blue_yellow = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lightness = clahe.apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, green_red, blue_yellow)), cv2.COLOR_LAB2BGR)
