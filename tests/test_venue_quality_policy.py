"""Tests for per-venue quality_policy merge, persistence, and low-quality alerts."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from app import main as app_main
from app.face_quality import (
    DEFAULT_VENUE_QUALITY_POLICIES,
    MIN_SHARPNESS,
    evaluate_face_quality,
    normalize_quality_policy,
    resolve_quality_policy,
)
from app.store import UserStore
from app.tenants import TenantRegistry
from app.venue_segments import PRODUCT_HORECA, PRODUCT_RETAIL, VISION_SJ_TEST


def _frontal_kps(bbox: list[float]) -> list[list[float]]:
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return [
        [x1 + 0.30 * w, y1 + 0.38 * h],
        [x1 + 0.70 * w, y1 + 0.38 * h],
        [x1 + 0.50 * w, y1 + 0.55 * h],
        [x1 + 0.35 * w, y1 + 0.75 * h],
        [x1 + 0.65 * w, y1 + 0.75 * h],
    ]


class QualityPolicyMergeTests(unittest.TestCase):
    def test_resolve_merges_global_defaults_with_overrides(self) -> None:
        eff = resolve_quality_policy({"sharpness_min": 16.0, "max_pitch_deg": 55.0})
        self.assertEqual(eff["sharpness_min"], 16.0)
        self.assertEqual(eff["max_pitch_deg"], 55.0)
        # Unspecified keys fall back to global defaults.
        self.assertEqual(eff["max_yaw_deg"], 60.0)
        self.assertTrue(eff["gate_create"])

    def test_normalize_aliases_and_safe_clamping(self) -> None:
        norm = normalize_quality_policy(
            {
                "min_sharpness": 18,
                "min_face_px": 4,  # clamped to floor 12.0
                "sharpness_percentile": 150,  # clamped to 100.0
                "unknown_key": "ignored",
            }
        )
        self.assertEqual(norm["sharpness_min"], 18.0)
        self.assertEqual(norm["face_px_min"], 12.0)
        self.assertEqual(norm["sharpness_percentile"], 100.0)
        self.assertNotIn("unknown_key", norm)

    def test_ng7hills_policy_accepts_soft_domophone_and_rejects_smear(self) -> None:
        bbox = [40.0, 40.0, 220.0, 240.0]
        soft_meta = {
            "faces_detected": 1,
            "det_score": 0.76,
            "pose": {"yaw": 12.0, "pitch": 15.0, "roll": 3.0},
            "sharpness": 28.0,
            "face_px": 180.0,
            "bbox": bbox,
            "kps": _frontal_kps(bbox),
        }
        # Global default (45.0) rejects sharpness=28.0.
        self.assertGreater(MIN_SHARPNESS, 28.0)
        self.assertFalse(evaluate_face_quality(soft_meta)["ok"])
        # ng-7hills policy accepts sharpness=28.0.
        pol = DEFAULT_VENUE_QUALITY_POLICIES["ng-7hills"]
        self.assertTrue(evaluate_face_quality(soft_meta, policy=pol)["ok"])
        # Severe smear (<16) still fails.
        smear_meta = {**soft_meta, "sharpness": 11.5}
        self.assertFalse(evaluate_face_quality(smear_meta, policy=pol)["ok"])

    def test_akula_policy_rejects_55deg_hood_and_small_face(self) -> None:
        bbox = [100.0, 80.0, 160.0, 150.0]
        pol = DEFAULT_VENUE_QUALITY_POLICIES["akula-jubanovyh"]
        hood_meta = {
            "faces_detected": 1,
            "det_score": 0.70,
            "pose": {"yaw": 55.2, "pitch": 9.0, "roll": 10.0},
            "sharpness": 300.0,
            "face_px": 50.0,
            "bbox": bbox,
            "kps": _frontal_kps(bbox),
        }
        res = evaluate_face_quality(hood_meta, policy=pol)
        self.assertFalse(res["ok"])
        self.assertTrue(any(r.startswith("yaw:") for r in res["reasons"]))

        tiny_meta = {
            **hood_meta,
            "pose": {"yaw": 10.0, "pitch": 10.0, "roll": 2.0},
            "face_px": 25.0,
        }
        res_tiny = evaluate_face_quality(tiny_meta, policy=pol)
        self.assertFalse(res_tiny["ok"])
        self.assertTrue(any(r.startswith("face_px:") for r in res_tiny["reasons"]))

    def test_shishka_and_estet_policies_allow_overhead_angles(self) -> None:
        bbox = [60.0, 60.0, 140.0, 150.0]
        shishka_meta = {
            "faces_detected": 1,
            "det_score": 0.70,
            "pose": {"yaw": 10.0, "pitch": 52.0, "roll": 4.0},
            "sharpness": 350.0,
            "face_px": 60.0,
            "bbox": bbox,
            "kps": _frontal_kps(bbox),
        }
        self.assertFalse(evaluate_face_quality(shishka_meta)["ok"])
        self.assertTrue(
            evaluate_face_quality(
                shishka_meta, policy=DEFAULT_VENUE_QUALITY_POLICIES["shishka-markova"]
            )["ok"]
        )

        estet_meta = {
            "faces_detected": 1,
            "det_score": 0.72,
            "pose": {"yaw": 28.0, "pitch": 47.0, "roll": 41.0},
            "sharpness": 700.0,
            "face_px": 50.0,
            "bbox": bbox,
            "kps": _frontal_kps(bbox),
        }
        self.assertFalse(evaluate_face_quality(estet_meta)["ok"])
        estet_pol = DEFAULT_VENUE_QUALITY_POLICIES["hookahplace-estet-2"]
        self.assertEqual(estet_pol["max_roll_deg"], 42.0)
        self.assertTrue(evaluate_face_quality(estet_meta, policy=estet_pol)["ok"])
        over = dict(estet_meta)
        over["pose"] = {"yaw": 28.0, "pitch": 47.0, "roll": 43.0}
        self.assertFalse(evaluate_face_quality(over, policy=estet_pol)["ok"])


class TenantPolicyPersistenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=os.path.join(self.tmp.name, "users.db"))
        self.users.ensure_schema()
        self.tenants = TenantRegistry(self.users)
        self.tenants.ensure_schema()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_upsert_seeds_preserves_and_updates_policy(self) -> None:
        row = self.tenants.upsert_venue(
            venue_id="ng-7hills",
            name="NG 7hills",
            product_line=PRODUCT_HORECA,
            vision_backend=VISION_SJ_TEST,
        )
        self.assertEqual(
            row["quality_policy"]["sharpness_min"],
            DEFAULT_VENUE_QUALITY_POLICIES["ng-7hills"]["sharpness_min"],
        )
        # Updating name preserves policy.
        updated = self.tenants.upsert_venue(venue_id="ng-7hills", name="NG 7hills New")
        self.assertEqual(
            updated["quality_policy"]["sharpness_min"],
            DEFAULT_VENUE_QUALITY_POLICIES["ng-7hills"]["sharpness_min"],
        )
        # Explicit set_quality_policy updates and seed(force=False) respects it.
        custom = self.tenants.set_quality_policy("ng-7hills", {"sharpness_min": 21.0})
        assert custom is not None
        self.assertEqual(custom["quality_policy"]["sharpness_min"], 21.0)
        seed_res = self.tenants.seed_default_quality_policies(force=False)
        self.assertIn("ng-7hills", seed_res["skipped"])
        loaded = self.tenants.get_venue("ng-7hills")
        assert loaded is not None
        self.assertEqual(loaded["quality_policy"]["sharpness_min"], 21.0)
        pub = self.tenants._public_venue(loaded)
        self.assertEqual(pub["quality_policy"]["sharpness_min"], 21.0)


class _StubVectors:
    def __init__(self, hits: list[dict] | None = None) -> None:
        self._hits = hits or []
        self.upsert_calls: list[dict] = []

    def collection_exists(self, name: str) -> bool:
        return True

    def ensure_collection(self, name: str, *, dim: int) -> None:
        return None

    def search_across(self, collections: list[str], vector: list[float], limit: int = 5) -> list[dict]:
        return list(self._hits)[:limit]

    def list_user_points(self, collection: str, *, user_id: str, limit: int = 20) -> list[dict]:
        return []

    def upsert(self, collection: str, *, vector: list[float], payload: dict) -> str:
        self.upsert_calls.append({"collection": collection, "payload": payload})
        return "pt-1"


class _StubEmbedders:
    def __init__(self, meta: dict) -> None:
        self._meta = meta

    def dim_for(self, modality: str) -> int:
        return 512

    def embed(self, modality: str, image: bytes) -> tuple[list[float], dict]:
        return [0.1] * 512, dict(self._meta)


class RejectNotifyPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=os.path.join(self.tmp.name, "users.db"))
        self.users.ensure_schema()
        self.tenants = TenantRegistry(self.users)
        self.tenants.ensure_schema()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _low_quality_meta(self) -> dict:
        bbox = [100.0, 80.0, 220.0, 220.0]
        return {
            "faces_detected": 1,
            "det_score": 0.68,
            "pose": {"yaw": 72.0, "pitch": 10.0, "roll": 5.0},
            "sharpness": 120.0,
            "face_px": 50.0,
            "bbox": bbox,
            "kps": _frontal_kps(bbox),
        }

    def test_retail_quality_reject_alerts_on_pose_gates_without_time_mute(self) -> None:
        self.tenants.upsert_venue(
            venue_id="akula-jubanovyh",
            name="Akula",
            telegram_bot_token="bot-tok",
            telegram_chat_id="-100999",
            product_line=PRODUCT_RETAIL,
            vision_backend=VISION_SJ_TEST,
        )
        vecs = _StubVectors()
        emb = _StubEmbedders(self._low_quality_meta())

        with (
            mock.patch.object(app_main, "users", self.users),
            mock.patch.object(app_main, "tenants", self.tenants),
            mock.patch.object(app_main, "vectors", vecs),
            mock.patch.object(app_main, "embedders", emb),
            mock.patch.object(app_main, "_record_pipeline_event"),
            mock.patch.object(app_main, "queue_send_visitor_card") as queue_card,
            mock.patch.object(app_main, "send_text_message") as send_txt,
            mock.patch.object(
                app_main,
                "forward_low_quality_text_to_hostai",
                return_value={
                    "ok": True,
                    "status": 202,
                    "channel": "hostai_photo_alert",
                    "photo_url": "gs://bucket/sjtv-bridge/akula/cam/in/lq.jpg",
                },
            ) as text_bridge,
        ):
            r1 = app_main._ingest(
                venue_id="akula-jubanovyh",
                camera_id="cam-1",
                crop_type=app_main.CropType.face,
                image=b"\xff\xd8\xff\xd9",
                filename="a.jpg",
                external_event_id=None,
                metadata={},
                default_role=app_main.UserRole.visitor,
                index_on_match=True,
                match_threshold=None,
                notify=True,
                require_face=True,
            )
            r2 = app_main._ingest(
                venue_id="akula-jubanovyh",
                camera_id="cam-1",
                crop_type=app_main.CropType.face,
                image=b"\xff\xd8\xff\xd9",
                filename="b.jpg",
                external_event_id=None,
                metadata={},
                default_role=app_main.UserRole.visitor,
                index_on_match=True,
                match_threshold=None,
                notify=True,
                require_face=True,
            )

        self.assertEqual(r1["action"], "reject_quality")
        self.assertTrue(r1["notify"]["ok"])
        # No time-based mute: a second LQ reject on the same camera still alerts.
        self.assertEqual(r2["action"], "reject_quality")
        self.assertTrue(r2["notify"]["ok"])
        self.assertEqual(text_bridge.call_count, 2)
        self.assertEqual(text_bridge.call_args.kwargs["place_id"], "akula-jubanovyh")
        queue_card.assert_not_called()
        send_txt.assert_not_called()
        # Never enrolled or added etalon.
        self.assertEqual(vecs.upsert_calls, [])
        self.assertEqual(self.users.list_active_users("akula-jubanovyh"), [])

    def test_gate_create_false_allows_low_quality_enrollment(self) -> None:
        self.tenants.upsert_venue(
            venue_id="akula-jubanovyh",
            name="Akula",
            product_line=PRODUCT_RETAIL,
            quality_policy={"gate_create": False},
        )
        vecs = _StubVectors()
        emb = _StubEmbedders(self._low_quality_meta())
        with (
            mock.patch.object(app_main, "users", self.users),
            mock.patch.object(app_main, "tenants", self.tenants),
            mock.patch.object(app_main, "vectors", vecs),
            mock.patch.object(app_main, "embedders", emb),
            mock.patch.object(app_main, "_record_pipeline_event"),
        ):
            res = app_main._ingest(
                venue_id="akula-jubanovyh",
                camera_id="cam-1",
                crop_type=app_main.CropType.face,
                image=b"\xff\xd8\xff\xd9",
                filename="low.jpg",
                external_event_id=None,
                metadata={},
                default_role=app_main.UserRole.visitor,
                index_on_match=True,
                match_threshold=None,
                notify=False,
                require_face=True,
            )
        self.assertEqual(res["action"], "create")
        self.assertEqual(len(vecs.upsert_calls), 1)

    def test_horeca_cutover_without_vision_token_uses_hostai_photo_alert(self) -> None:
        self.tenants.upsert_venue(
            venue_id="ng-7hills",
            name="NG 7hills",
            product_line=PRODUCT_HORECA,
            vision_backend=VISION_SJ_TEST,
        )
        vecs = _StubVectors()
        emb = _StubEmbedders(self._low_quality_meta())
        with (
            mock.patch.object(app_main, "users", self.users),
            mock.patch.object(app_main, "tenants", self.tenants),
            mock.patch.object(app_main, "vectors", vecs),
            mock.patch.object(app_main, "embedders", emb),
            mock.patch.object(app_main, "_record_pipeline_event"),
            mock.patch.object(app_main, "send_text_message") as send_txt,
            mock.patch.object(app_main, "queue_forward_arrival_to_hostai") as bridge,
            mock.patch.object(
                app_main,
                "forward_low_quality_text_to_hostai",
                return_value={
                    "ok": True,
                    "status": 202,
                    "channel": "hostai_photo_alert",
                    "photo_url": "gs://bucket/sjtv-bridge/ng-7hills/cam/in/lq.jpg",
                },
            ) as text_bridge,
        ):
            res = app_main._ingest(
                venue_id="ng-7hills",
                camera_id="ng-7hills-domophone",
                crop_type=app_main.CropType.face,
                image=b"\xff\xd8\xff\xd9",
                filename="x.jpg",
                external_event_id=None,
                metadata={},
                default_role=app_main.UserRole.visitor,
                index_on_match=True,
                match_threshold=None,
                notify=True,
                require_face=True,
            )
        self.assertEqual(res["action"], "reject_quality")
        self.assertTrue(res["notify"]["ok"])
        self.assertEqual(res["notify"]["channel"], "hostai_photo_alert")
        send_txt.assert_not_called()
        bridge.assert_not_called()
        text_bridge.assert_called_once()
        self.assertEqual(
            text_bridge.call_args.kwargs["place_id"],
            "ng-7hills",
        )
        self.assertEqual(
            text_bridge.call_args.kwargs["text"],
            "Посетитель [низкое качество]",
        )
        self.assertEqual(
            text_bridge.call_args.kwargs["image"],
            b"\xff\xd8\xff\xd9",
        )
        self.assertEqual(vecs.upsert_calls, [])

    def test_venue_match_threshold_override_applies(self) -> None:
        self.tenants.upsert_venue(
            venue_id="akula-jubanovyh",
            name="Akula",
            product_line=PRODUCT_RETAIL,
            quality_policy={"match_threshold": 0.60, "sharpness_min": 40.0},
        )
        bbox = [100.0, 80.0, 220.0, 220.0]
        good_meta = {
            "faces_detected": 1,
            "det_score": 0.85,
            "pose": {"yaw": 5.0, "pitch": 5.0, "roll": 2.0},
            "sharpness": 120.0,
            "face_px": 90.0,
            "bbox": bbox,
            "kps": _frontal_kps(bbox),
        }
        # Top hit score 0.50 passes global 0.45, but fails venue override 0.60 -> create.
        vecs = _StubVectors(hits=[{"id": "p1", "score": 0.50, "payload": {"user_id": "u-old"}}])
        emb = _StubEmbedders(good_meta)
        with (
            mock.patch.object(app_main, "users", self.users),
            mock.patch.object(app_main, "tenants", self.tenants),
            mock.patch.object(app_main, "vectors", vecs),
            mock.patch.object(app_main, "embedders", emb),
            mock.patch.object(app_main, "_record_pipeline_event"),
            mock.patch.object(app_main, "send_visitor_card", return_value={"ok": True}),
        ):
            res = app_main._ingest(
                venue_id="akula-jubanovyh",
                camera_id="cam-1",
                crop_type=app_main.CropType.face,
                image=b"\xff\xd8\xff\xd9",
                filename="ok.jpg",
                external_event_id=None,
                metadata={},
                default_role=app_main.UserRole.visitor,
                index_on_match=True,
                match_threshold=None,
                notify=False,
                require_face=True,
            )
        self.assertEqual(res["action"], "create")
        self.assertEqual(res["threshold"], 0.6)


if __name__ == "__main__":
    unittest.main()
