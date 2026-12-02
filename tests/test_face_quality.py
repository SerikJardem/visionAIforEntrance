import unittest

from app.face_quality import evaluate_face_quality


def _frontal_kps(bbox: list[float]) -> list[list[float]]:
    """Synthetic InsightFace-style 5-point landmarks inside bbox (frontal-ish)."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return [
        [x1 + 0.30 * w, y1 + 0.38 * h],  # left eye
        [x1 + 0.70 * w, y1 + 0.38 * h],  # right eye
        [x1 + 0.50 * w, y1 + 0.55 * h],  # nose
        [x1 + 0.35 * w, y1 + 0.75 * h],  # left mouth
        [x1 + 0.65 * w, y1 + 0.75 * h],  # right mouth
    ]


def _profile_kps(bbox: list[float]) -> list[list[float]]:
    """Collapsed landmarks typical of extreme yaw / near-back-of-head."""
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    # Eyes nearly stacked on the visible edge; nose shoved laterally; tiny mouth.
    return [
        [x1 + 0.82 * w, y1 + 0.40 * h],
        [x1 + 0.88 * w, y1 + 0.41 * h],
        [x1 + 0.95 * w, y1 + 0.55 * h],
        [x1 + 0.84 * w, y1 + 0.70 * h],
        [x1 + 0.90 * w, y1 + 0.70 * h],
    ]


class FaceQualityTest(unittest.TestCase):
    def test_frontal_ok(self) -> None:
        bbox = [100.0, 80.0, 260.0, 280.0]
        q = evaluate_face_quality(
            {
                "faces_detected": 1,
                "det_score": 0.9,
                "pose": {"yaw": 8.0, "pitch": -12.0, "roll": 3.0},
                "sharpness": 120.0,
                "face_px": 140.0,
                "bbox": bbox,
                "kps": _frontal_kps(bbox),
            }
        )
        self.assertTrue(q["ok"], q["reasons"])
        self.assertEqual(q["reasons"], [])

    def test_three_quarter_yaw_with_healthy_landmarks_accepts(self) -> None:
        """User ref: yaw ~52° but both eyes visible — must enroll (occlusion-first)."""
        bbox = [100.0, 80.0, 260.0, 280.0]
        q = evaluate_face_quality(
            {
                "faces_detected": 1,
                "det_score": 0.75,
                "pose": {"yaw": 51.8, "pitch": 14.4, "roll": 5.0},
                "sharpness": 100.0,
                "face_px": 34.0,
                "bbox": bbox,
                "kps": _frontal_kps(bbox),
            }
        )
        self.assertTrue(q["ok"], q["reasons"])

    def test_hard_yaw_ceiling_rejects(self) -> None:
        """Absolute profile beyond hard yaw ceiling fails even with frontal kps."""
        bbox = [100.0, 80.0, 260.0, 280.0]
        q = evaluate_face_quality(
            {
                "faces_detected": 1,
                "det_score": 0.85,
                "pose": {"yaw": 62.0, "pitch": -10.0, "roll": 5.0},
                "sharpness": 100.0,
                "face_px": 120.0,
                "bbox": bbox,
                "kps": _frontal_kps(bbox),
            }
        )
        self.assertFalse(q["ok"])
        self.assertTrue(any(r.startswith("yaw:") for r in q["reasons"]))

    def test_walkin_yaw_pitch_accepts(self) -> None:
        """Natural entrance walk-in (~36° yaw, ~31° pitch) must enroll."""
        bbox = [100.0, 80.0, 260.0, 280.0]
        q = evaluate_face_quality(
            {
                "faces_detected": 1,
                "det_score": 0.71,
                "pose": {"yaw": 35.7, "pitch": 31.0, "roll": 4.0},
                "sharpness": 110.0,
                "face_px": 81.0,
                "bbox": bbox,
                "kps": _frontal_kps(bbox),
            }
        )
        self.assertTrue(q["ok"], q["reasons"])

    def test_entrance_profile_refs_reject_create(self) -> None:
        """Measured extreme side-views from entrance cam must fail CREATE quality.

        Live InsightFace metrics (2026-11-04) for the three user-provided refs.
        Match of known users stays allowed separately; only create is gated here.
        """
        # Approximate collapsed landmark geometry matching measured eye/mouth ratios.
        cases = [
            # photo_2026-11-04_20-30-43 — yaw 81.6, eye_dist 0.024, mouth 0.002
            {"yaw": 81.57, "pitch": 26.07, "roll": 1.6, "det": 0.6969, "sharp": 504.0, "px": 54.0, "kps": _profile_kps},
            # photo_2026-11-04_20-30-48 — yaw 63.3, eye_dist 0.122, mouth 0.050
            {"yaw": 63.27, "pitch": 27.05, "roll": 5.47, "det": 0.659, "sharp": 113.0, "px": 94.0, "kps": _profile_kps},
            # photo_2026-11-04_20-32-25 — yaw 81.2, roll 38, eye_dist 0.112, mouth 0.085
            {"yaw": 81.22, "pitch": 27.48, "roll": 37.99, "det": 0.7091, "sharp": 109.0, "px": 90.0, "kps": _profile_kps},
        ]
        for case in cases:
            bbox = [100.0, 80.0, 260.0, 280.0]
            with self.subTest(yaw=case["yaw"]):
                q = evaluate_face_quality(
                    {
                        "faces_detected": 1,
                        "det_score": case["det"],
                        "pose": {
                            "yaw": case["yaw"],
                            "pitch": case["pitch"],
                            "roll": case["roll"],
                        },
                        "sharpness": case["sharp"],
                        "face_px": case["px"],
                        "bbox": bbox,
                        "kps": case["kps"](bbox),
                    }
                )
                self.assertFalse(q["ok"], q["reasons"])
                joined = ",".join(q["reasons"])
                self.assertTrue(
                    "yaw:" in joined or "eye_dist" in joined or "mouth_dist" in joined,
                    q["reasons"],
                )

    def test_blur_and_tiny_reject(self) -> None:
        bbox = [10.0, 10.0, 50.0, 50.0]
        q = evaluate_face_quality(
            {
                "faces_detected": 1,
                "det_score": 0.4,
                "pose": {"yaw": 5.0, "pitch": 5.0, "roll": 1.0},
                "sharpness": 10.0,
                "face_px": 15.0,
                "bbox": bbox,
                "kps": _frontal_kps(bbox),
            }
        )
        self.assertFalse(q["ok"])
        joined = ",".join(q["reasons"])
        self.assertIn("det_score", joined)
        self.assertIn("sharpness", joined)
        self.assertIn("face_px", joined)

    def test_extreme_profile_landmarks_reject_even_if_pose_underestimates(self) -> None:
        """Pose can lie low on back-of-head; landmark collapse must still reject."""
        bbox = [100.0, 80.0, 260.0, 280.0]
        q = evaluate_face_quality(
            {
                "faces_detected": 1,
                "det_score": 0.88,
                "pose": {"yaw": 12.0, "pitch": -5.0, "roll": 2.0},
                "sharpness": 130.0,
                "face_px": 150.0,
                "bbox": bbox,
                "kps": _profile_kps(bbox),
            }
        )
        self.assertFalse(q["ok"])
        joined = ",".join(q["reasons"])
        self.assertTrue(
            "eye_dist" in joined or "nose_lateral" in joined or "mouth_dist" in joined,
            q["reasons"],
        )

    def test_missing_landmarks_reject(self) -> None:
        q = evaluate_face_quality(
            {
                "faces_detected": 1,
                "det_score": 0.9,
                "pose": {"yaw": 5.0, "pitch": -5.0, "roll": 1.0},
                "sharpness": 120.0,
                "face_px": 140.0,
                "bbox": [100.0, 80.0, 260.0, 280.0],
                "kps": None,
            }
        )
        self.assertFalse(q["ok"])
        self.assertIn("kps_missing", q["reasons"])

    def test_near_frontal_cafe_walkin_accepts(self) -> None:
        bbox = [40.0, 30.0, 220.0, 260.0]
        q = evaluate_face_quality(
            {
                "faces_detected": 1,
                "det_score": 0.72,
                "pose": {"yaw": 18.0, "pitch": -18.0, "roll": 8.0},
                "sharpness": 70.0,
                "face_px": 110.0,
                "bbox": bbox,
                "kps": _frontal_kps(bbox),
            }
        )
        self.assertTrue(q["ok"], q["reasons"])


if __name__ == "__main__":
    unittest.main()
