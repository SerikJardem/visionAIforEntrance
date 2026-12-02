import os
import tempfile
import threading
import unittest
from datetime import UTC, datetime
from unittest import mock

from app.hostai_arrival_bridge import (
    build_capture_object_name,
    build_guest_arrival_event,
    build_guest_text_alert_event,
    forward_arrival_to_hostai,
    queue_forward_arrival_to_hostai,
    forward_low_quality_text_to_hostai,
)
from app.store import UserStore
from app.tenants import TenantRegistry, normalize_venue_id
from app.venue_segments import (
    PRODUCT_HORECA,
    PRODUCT_RETAIL,
    VISION_SJ_TEST,
    hostai_place_id,
    normalize_vision_backend,
    face_collection_name,
    legacy_face_collections,
    storage_venue_id,
    uses_hostai_telegram_bridge,
    uses_vision_telegram,
    venue_id_lookup_keys,
)


class VenueAliasAndCutoverTest(unittest.TestCase):
    def test_ng7hills_alias(self) -> None:
        self.assertEqual(normalize_venue_id("ng7hills"), "ng-7hills")
        self.assertEqual(normalize_venue_id("NG7Hills"), "ng-7hills")
        self.assertEqual(storage_venue_id("ng-7hills"), "ng7hills")
        self.assertEqual(storage_venue_id("ng7hills"), "ng7hills")
        self.assertIn("ng7hills", venue_id_lookup_keys("ng-7hills"))

    def test_production_face_collection_name(self) -> None:
        self.assertEqual(face_collection_name("ng-7hills"), "hostai_ng-7hills_face")
        self.assertEqual(face_collection_name("ng7hills"), "hostai_ng-7hills_face")
        legacy = legacy_face_collections("ng-7hills")
        self.assertIn("sjtv_ng7hills_face", legacy)
        self.assertNotIn("hostai_ng-7hills_face", legacy)

    def test_cutover_defaults_vision_backend(self) -> None:
        self.assertEqual(
            normalize_vision_backend(None, product_line=PRODUCT_HORECA, venue_id="ng-7hills"),
            VISION_SJ_TEST,
        )
        self.assertEqual(
            normalize_vision_backend(None, product_line=PRODUCT_HORECA, venue_id="hookahplace-estet-2"),
            VISION_SJ_TEST,
        )
        self.assertEqual(
            normalize_vision_backend(None, product_line=PRODUCT_HORECA, venue_id="shishka-markova"),
            VISION_SJ_TEST,
        )
        self.assertEqual(
            normalize_vision_backend(None, product_line=PRODUCT_HORECA, venue_id="ng-markova"),
            VISION_SJ_TEST,
        )
        self.assertEqual(normalize_vision_backend("vision"), VISION_SJ_TEST)
        self.assertEqual(normalize_vision_backend("hostai-vision"), VISION_SJ_TEST)
        self.assertEqual(normalize_vision_backend("sj-test-vision"), VISION_SJ_TEST)

    def test_bridge_flag_for_cutover_horeca(self) -> None:
        row = {
            "venue_id": "ng-7hills",
            "product_line": PRODUCT_HORECA,
            "vision_backend": VISION_SJ_TEST,
        }
        self.assertTrue(uses_hostai_telegram_bridge(row))
        self.assertFalse(uses_vision_telegram(row))
        self.assertEqual(hostai_place_id(row), "ng-7hills")
        # Even without a venue row, alias + cutover map enables the bridge.
        self.assertTrue(uses_hostai_telegram_bridge(None, venue_id="ng7hills"))

    def test_bridge_flag_for_retail_vision(self) -> None:
        row = {
            "venue_id": "akula-jubanovyh",
            "product_line": PRODUCT_RETAIL,
            "vision_backend": VISION_SJ_TEST,
        }
        self.assertTrue(uses_hostai_telegram_bridge(row))
        self.assertFalse(uses_vision_telegram(row))
        self.assertEqual(hostai_place_id(row), "akula-jubanovyh")


class HostaiArrivalBridgeTest(unittest.TestCase):
    def test_event_shape(self) -> None:
        event = build_guest_arrival_event(
            place_id="ng-7hills",
            camera="cam-201",
            track_id="track1",
            guest_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
            photo_url="gs://bucket/sjtv-bridge/ng-7hills/cam-201/in/x.jpg",
            action="match",
            similarity=0.71,
            display_name="Ada",
            comment="vip",
            role="visitor",
            arrived_at=datetime(2026, 11, 17, 12, 0, tzinfo=UTC),
        )
        self.assertEqual(event["kind"], "guest_arrival")
        self.assertEqual(event["version"], 1)
        self.assertEqual(event["place_id"], "ng-7hills")
        self.assertEqual(event["source_kind"], "recognized")
        self.assertEqual(event["name"], "Ada")
        self.assertTrue(event["event_id"].startswith("sjtv:ng-7hills:"))

    def test_object_name(self) -> None:
        name = build_capture_object_name(
            venue_slug="ng-7hills",
            camera_slug="cam-201",
            track_id="abc123",
            captured_at=datetime(2026, 11, 17, 12, 0, tzinfo=UTC),
        )
        self.assertEqual(
            name,
            "sjtv-bridge/ng-7hills/cam-201/in/20261117T120000Z_abc123.jpg",
        )
        # Refuse to land under Eventarc HostAI camera prefix even if asked.
        forced = build_capture_object_name(
            venue_slug="ng-7hills",
            camera_slug="cam-201",
            track_id="abc123",
            captured_at=datetime(2026, 11, 17, 12, 0, tzinfo=UTC),
            prefix="captures",
        )
        self.assertTrue(forced.startswith("sjtv-bridge/"))
        self.assertFalse(forced.startswith("captures/"))

    def test_forward_posts_after_upload(self) -> None:
        with mock.patch(
            "app.hostai_arrival_bridge._upload_gs",
            return_value="gs://bucket/obj.jpg",
        ) as upload:
            with mock.patch(
                "app.hostai_arrival_bridge._post_arrival",
                return_value={"ok": True, "status": 202},
            ) as post:
                result = forward_arrival_to_hostai(
                    place_id="ng-7hills",
                    camera_id="cam_201",
                    image=b"\xff\xd8\xff",
                    user_id="u1",
                    action="create",
                    external_event_id="track-9",
                )
        self.assertTrue(result["ok"])
        upload.assert_called_once()
        post.assert_called_once()
        place, event = post.call_args.args
        self.assertEqual(place, "ng-7hills")
        self.assertEqual(event["photo_url"], "gs://bucket/obj.jpg")
        self.assertEqual(event["guest_id"], "u1")

    def _forward_with_post_results(self, results: list[dict]) -> tuple[dict, mock.Mock]:
        with mock.patch(
            "app.hostai_arrival_bridge._upload_gs", return_value="gs://bucket/obj.jpg"
        ), mock.patch("app.hostai_arrival_bridge.time.sleep") as sleep, mock.patch(
            "app.hostai_arrival_bridge._post_arrival", side_effect=results
        ) as post:
            result = forward_arrival_to_hostai(
                place_id="ng-7hills",
                camera_id="cam_201",
                image=b"\xff\xd8\xff",
                user_id="u1",
                action="match",
                external_event_id="track-9",
            )
        self.sleeps = [call.args[0] for call in sleep.call_args_list]
        return result, post

    def test_arrival_is_reposted_when_hostai_is_briefly_down(self) -> None:
        result, post = self._forward_with_post_results(
            [
                {"ok": False, "error": "timed out"},
                {"ok": False, "status": 502, "error": "bad gateway"},
                {"ok": True, "status": 202},
            ]
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["attempts"], 3)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(self.sleeps, [0.5, 2.0])
        # Every try carries the same event id; HostAI keeps one arrival for it.
        self.assertEqual(
            {call.args[1]["event_id"] for call in post.call_args_list},
            {"sjtv:ng-7hills:track-9"},
        )

    def test_arrival_gives_up_after_three_tries(self) -> None:
        result, post = self._forward_with_post_results([{"ok": False, "status": 503}] * 3)
        self.assertFalse(result["ok"])
        self.assertEqual(post.call_count, 3)

    def test_rejected_arrival_is_not_reposted(self) -> None:
        for status in (401, 404, 422):
            result, post = self._forward_with_post_results([{"ok": False, "status": status}])
            self.assertFalse(result["ok"])
            self.assertEqual(post.call_count, 1)
            self.assertEqual(self.sleeps, [])

    def test_low_quality_text_is_posted_once_even_on_failure(self) -> None:
        with mock.patch(
            "app.hostai_arrival_bridge._post_arrival",
            return_value={"ok": False, "status": 503},
        ) as post:
            result = forward_low_quality_text_to_hostai(
                place_id="ng-7hills", camera_id="cam_201", external_event_id="track-9"
            )
        self.assertFalse(result["ok"])
        post.assert_called_once()

    def test_queue_forward_returns_immediately(self) -> None:
        started = threading.Event()
        released = threading.Event()

        def _blocked(**_kwargs):
            started.set()
            released.wait(timeout=2)
            return {"ok": True}

        with mock.patch(
            "app.hostai_arrival_bridge.forward_arrival_to_hostai",
            side_effect=_blocked,
        ):
            result = queue_forward_arrival_to_hostai(
                place_id="ng-7hills",
                camera_id="cam_201",
                image=b"\xff\xd8\xff",
                user_id="u1",
                action="create",
                external_event_id="track-queue-1",
            )
            self.assertTrue(result["ok"])
            self.assertTrue(result["queued"])
            self.assertEqual(result["via"], "queued")
            self.assertTrue(started.wait(timeout=1))
            released.set()

    def test_low_quality_text_alert_event_and_forward(self) -> None:
        event = build_guest_text_alert_event(
            place_id="ng-7hills",
            camera="cam-201",
            track_id="lq1",
            text="Посетитель [низкое качество]",
            arrived_at=datetime(2026, 11, 17, 12, 0, tzinfo=UTC),
        )
        self.assertEqual(event["kind"], "guest_text_alert")
        self.assertEqual(event["source_kind"], "sjtv_low_quality")
        self.assertNotIn("photo_url", event)
        with mock.patch(
            "app.hostai_arrival_bridge._post_arrival",
            return_value={"ok": True, "status": 202},
        ) as post:
            result = forward_low_quality_text_to_hostai(
                place_id="hookahplace-estet-2",
                camera_id="hookahplace-estet-2-domophone",
                text="Посетитель [низкое качество]",
                external_event_id="edge-track-1",
            )
        self.assertTrue(result["ok"])
        self.assertEqual(result["channel"], "hostai_text_alert")
        place, payload = post.call_args.args
        self.assertEqual(place, "hookahplace-estet-2")
        self.assertEqual(payload["kind"], "guest_text_alert")
        self.assertEqual(payload["text"], "Посетитель [низкое качество]")
        self.assertNotIn("photo_url", payload)

    def test_low_quality_alert_uploads_photo_when_image_present(self) -> None:
        with (
            mock.patch(
                "app.hostai_arrival_bridge._upload_gs",
                return_value="gs://bucket/sjtv-bridge/ng-7hills/cam/in/lq.jpg",
            ) as upload,
            mock.patch(
                "app.hostai_arrival_bridge._post_arrival",
                return_value={"ok": True, "status": 202},
            ) as post,
        ):
            result = forward_low_quality_text_to_hostai(
                place_id="ng-7hills",
                camera_id="cam-201",
                text="Посетитель [низкое качество]",
                image=b"\xff\xd8\xff\xd9",
                external_event_id="edge-lq-1",
            )
        self.assertTrue(result["ok"])
        self.assertEqual(result["channel"], "hostai_photo_alert")
        self.assertEqual(
            result["photo_url"],
            "gs://bucket/sjtv-bridge/ng-7hills/cam/in/lq.jpg",
        )
        upload.assert_called_once()
        _place, payload = post.call_args.args
        self.assertEqual(payload["kind"], "guest_text_alert")
        self.assertEqual(payload["photo_url"], result["photo_url"])
        self.assertEqual(payload["text"], "Посетитель [низкое качество]")

    def test_upsert_persists_vision_backend(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        users = UserStore(sqlite_path=os.path.join(tmp.name, "users.db"))
        users.ensure_schema()
        tenants = TenantRegistry(users)
        tenants.ensure_schema()
        row = tenants.upsert_venue(
            venue_id="ng7hills",
            name="NG 7hills",
            product_line=PRODUCT_HORECA,
            vision_backend=VISION_SJ_TEST,
        )
        self.assertEqual(row["venue_id"], "ng-7hills")
        self.assertEqual(row["vision_backend"], VISION_SJ_TEST)
        loaded = tenants.get_venue("ng7hills")
        assert loaded is not None
        self.assertEqual(loaded["venue_id"], "ng-7hills")
        self.assertTrue(uses_hostai_telegram_bridge(loaded))


if __name__ == "__main__":
    unittest.main()
