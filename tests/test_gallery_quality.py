import unittest

from app.face_thumb import (
    conditions_similar,
    face_quality_score,
    gallery_metrics_from_embed,
    gallery_point_quality,
    pick_evict_candidate,
    plan_gallery_evictions,
    sharpness_band,
    sort_gallery_points,
)
from app.main import MAX_ASSOCIATIONS, _should_associate


def _pt(
    pid: str,
    q: float,
    *,
    yaw: float = 0.0,
    at: float = 0.0,
    sharpness: float | None = None,
) -> dict:
    payload: dict = {
        "face_quality": q,
        "associated_at": at,
        "pose": {"yaw": yaw, "pitch": 0.0, "roll": 0.0},
    }
    item: dict = {
        "id": pid,
        "face_quality": q,
        "associated_at": at,
        "pose": {"yaw": yaw, "pitch": 0.0, "roll": 0.0},
        "payload": payload,
    }
    if sharpness is not None:
        band = sharpness_band(sharpness)
        item["sharpness"] = sharpness
        item["sharpness_band"] = band
        payload["sharpness"] = sharpness
        payload["sharpness_band"] = band
    return item


class GalleryQualityPhaseATest(unittest.TestCase):
    def test_metrics_from_embed(self) -> None:
        meta = {"det_score": 0.9, "face_px": 120.0, "sharpness": 80.0}
        out = gallery_metrics_from_embed(meta, now=1_700_000_000.0)
        self.assertEqual(out["associated_at"], 1_700_000_000.0)
        self.assertEqual(out["det_score"], 0.9)
        self.assertEqual(out["face_px"], 120.0)
        self.assertEqual(out["sharpness"], 80.0)
        self.assertEqual(out["sharpness_band"], sharpness_band(80.0))
        self.assertAlmostEqual(
            out["face_quality"],
            face_quality_score(0.9, 120.0, 80.0),
        )

    def test_missing_quality_reads_as_zero(self) -> None:
        self.assertEqual(gallery_point_quality({"payload": {}}), 0.0)
        self.assertEqual(gallery_point_quality({"id": "x"}), 0.0)

    def test_sort_best_quality_first_then_newer(self) -> None:
        points = [
            {"id": "old-high", "payload": {"face_quality": 10.0, "associated_at": 100.0}},
            {"id": "new-low", "payload": {"face_quality": 1.0, "associated_at": 999.0}},
            {"id": "new-high", "face_quality": 10.0, "payload": {"face_quality": 10.0, "associated_at": 200.0}},
            {"id": "legacy", "payload": {}},
        ]
        ranked = sort_gallery_points(points)
        self.assertEqual([p["id"] for p in ranked], ["new-high", "old-high", "new-low", "legacy"])


class GalleryReplaceWeakestPhaseBTest(unittest.TestCase):
    def test_under_cap_no_eviction(self) -> None:
        existing = [_pt("a", 5.0), _pt("b", 1.0)]
        victims, reason = plan_gallery_evictions(
            existing,
            new_quality=3.0,
            new_pose={"yaw": 40.0, "pitch": 0.0, "roll": 0.0},
            max_associations=12,
        )
        self.assertEqual(victims, [])
        self.assertEqual(reason, "")

    def test_at_cap_better_novel_replaces_weakest(self) -> None:
        existing = [_pt(f"p{i}", float(i + 1), yaw=float(i * 30)) for i in range(12)]
        victims, reason = plan_gallery_evictions(
            existing,
            new_quality=2.5,
            new_pose={"yaw": 200.0, "pitch": 0.0, "roll": 0.0},
            max_associations=12,
        )
        self.assertEqual(len(victims), 1)
        self.assertEqual(victims[0]["id"], "p0")  # quality 1.0
        self.assertTrue(reason.startswith("replaced_weakest:"))
        self.assertIn("q_new=2.5000", reason)

    def test_at_cap_worse_skips(self) -> None:
        existing = [_pt(f"p{i}", float(10 + i), yaw=float(i * 30)) for i in range(12)]
        victims, reason = plan_gallery_evictions(
            existing,
            new_quality=1.0,
            new_pose={"yaw": 200.0, "pitch": 0.0, "roll": 0.0},
            max_associations=12,
        )
        self.assertEqual(victims, [])
        self.assertTrue(reason.startswith("weaker_than_gallery:"))

    def test_equal_quality_allowed(self) -> None:
        existing = [_pt(f"p{i}", 5.0 if i else 2.0, yaw=float(i * 30)) for i in range(12)]
        victims, reason = plan_gallery_evictions(
            existing,
            new_quality=2.0,
            new_pose={"yaw": 200.0, "pitch": 0.0, "roll": 0.0},
            max_associations=12,
        )
        self.assertEqual([v["id"] for v in victims], ["p0"])
        self.assertTrue(reason.startswith("replaced_weakest:"))

    def test_overfill_trims_extras(self) -> None:
        existing = [_pt(f"p{i}", float(i + 1), yaw=float(i * 20)) for i in range(15)]
        victims, reason = plan_gallery_evictions(
            existing,
            new_quality=50.0,
            new_pose={"yaw": 350.0, "pitch": 0.0, "roll": 0.0},
            max_associations=12,
        )
        # 15 -> need 11 remaining before insert => delete 4
        self.assertEqual(len(victims), 4)
        self.assertEqual([v["id"] for v in victims], ["p0", "p1", "p2", "p3"])
        self.assertIn("n=4", reason)

    def test_pose_tiebreak_prefers_redundant(self) -> None:
        weak_a = _pt("near", 1.0, yaw=10.0, at=100.0)
        weak_b = _pt("far", 1.0, yaw=90.0, at=50.0)
        strong = _pt("strong", 9.0, yaw=40.0)
        pick = pick_evict_candidate(
            [strong, weak_a, weak_b],
            new_pose={"yaw": 12.0, "pitch": 0.0, "roll": 0.0},
        )
        self.assertEqual(pick["id"], "near")

    def test_should_associate_at_cap_pose_novel(self) -> None:
        existing = [_pt(f"p{i}", 5.0, yaw=float(i * 40)) for i in range(MAX_ASSOCIATIONS)]
        ok, reason = _should_associate(
            existing=existing,
            new_pose={"yaw": 20.0, "pitch": 40.0, "roll": 0.0},
            index_on_match=True,
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "pose_novel_at_cap")

    def test_should_associate_at_cap_pose_similar_still_rejects(self) -> None:
        existing = [_pt("a", 5.0, yaw=0.0)]
        # pad to cap with distant poses
        for i in range(1, MAX_ASSOCIATIONS):
            existing.append(_pt(f"p{i}", 5.0, yaw=float(i * 40)))
        ok, reason = _should_associate(
            existing=existing,
            new_pose={"yaw": 5.0, "pitch": 0.0, "roll": 0.0},
            index_on_match=True,
        )
        self.assertFalse(ok)
        # Legacy points lack sharpness → cannot prove diversity → condition_duplicate
        self.assertTrue(reason.startswith("condition_duplicate:"))


class GalleryConditionDiversityPhaseCTest(unittest.TestCase):
    def test_bands_differ_across_blur_vs_sharp(self) -> None:
        self.assertFalse(
            conditions_similar(sharpness_band(50.0), sharpness_band(1000.0), min_delta=1)
        )
        self.assertTrue(
            conditions_similar(sharpness_band(50.0), sharpness_band(80.0), min_delta=1)
        )

    def test_pose_similar_condition_novel_allows(self) -> None:
        existing = [
            _pt("day", 5.0, yaw=0.0, sharpness=50.0),
            _pt("side", 4.0, yaw=80.0, sharpness=50.0),
        ]
        ok, reason = _should_associate(
            existing=existing,
            new_pose={"yaw": 3.0, "pitch": 0.0, "roll": 0.0},
            index_on_match=True,
            new_sharpness=1000.0,
            new_quality=6.0,
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "condition_novel")

    def test_pose_similar_same_condition_rejects(self) -> None:
        existing = [_pt("day", 5.0, yaw=0.0, sharpness=50.0)]
        ok, reason = _should_associate(
            existing=existing,
            new_pose={"yaw": 3.0, "pitch": 0.0, "roll": 0.0},
            index_on_match=True,
            new_sharpness=80.0,  # same band as 50
            new_quality=9.0,
        )
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("condition_duplicate:"))

    def test_pose_similar_condition_novel_but_weaker_rejects(self) -> None:
        existing = [_pt("day", 8.0, yaw=0.0, sharpness=50.0)]
        ok, reason = _should_associate(
            existing=existing,
            new_pose={"yaw": 2.0, "pitch": 0.0, "roll": 0.0},
            index_on_match=True,
            new_sharpness=1000.0,
            new_quality=3.0,
        )
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("condition_weak:"))

    def test_condition_novel_at_cap(self) -> None:
        existing = [
            _pt(f"p{i}", 5.0, yaw=float(i * 40), sharpness=50.0)
            for i in range(MAX_ASSOCIATIONS)
        ]
        ok, reason = _should_associate(
            existing=existing,
            new_pose={"yaw": 2.0, "pitch": 0.0, "roll": 0.0},
            index_on_match=True,
            new_sharpness=1000.0,
            new_quality=5.0,
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "condition_novel_at_cap")


if __name__ == "__main__":
    unittest.main()
