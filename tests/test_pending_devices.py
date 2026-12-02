import os
import tempfile
import unittest

from app.store import UserStore
from app.tenants import TenantRegistry


class PendingDevicesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=os.path.join(self.tmp.name, "users.db"))
        self.users.ensure_schema()
        self.tenants = TenantRegistry(self.users)
        self.tenants.ensure_schema()
        self.tenants.upsert_venue(venue_id="cafe-a", name="Cafe A")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_unmapped_then_attach_clears_pending(self) -> None:
        self.assertIsNone(self.tenants.resolve_venue_for_device("cam-1"))
        row = self.tenants.touch_pending_device("cam-1", source="face-ingest-query", path="/api/v1/face-ingest")
        self.assertEqual(row["device_id"], "cam-1")
        self.assertEqual(row["hit_count"], 1)
        again = self.tenants.touch_pending_device("cam-1")
        self.assertEqual(again["hit_count"], 2)
        pending = self.tenants.list_pending_devices()
        self.assertEqual([p["device_id"] for p in pending], ["cam-1"])

        self.tenants.upsert_camera(device_id="cam-1", venue_id="cafe-a", label="Door")
        self.assertEqual(self.tenants.list_pending_devices(), [])
        self.assertEqual(self.tenants.resolve_venue_for_device("cam-1")["venue_id"], "cafe-a")

    def test_mapped_device_not_recorded(self) -> None:
        self.tenants.upsert_camera(device_id="cam-2", venue_id="cafe-a")
        self.assertIsNone(self.tenants.touch_pending_device("cam-2"))
        self.assertEqual(self.tenants.list_pending_devices(), [])

    def test_capture_roundtrip_and_relabel_keeps_it(self) -> None:
        saved = self.tenants.upsert_camera(
            device_id="cam-3",
            venue_id="cafe-a",
            label="Door",
            capture={
                "view": "Angled",
                "resolution": "1920×1080",
                "shutter": "1/100",
                "picture": "face",
                "light": "infrared",
                "note": "night IR",
                "nope": "drop me",
            },
        )
        self.assertEqual(saved["capture"]["view"], "angled")
        self.assertEqual(saved["capture"]["resolution"], "1920×1080")
        self.assertEqual(saved["capture"]["shutter"], "1/100")
        self.assertNotIn("nope", saved["capture"])
        listed = self.tenants.get_camera("cam-3")
        assert listed is not None
        self.assertEqual(listed["capture"]["light"], "infrared")
        self.assertEqual(listed["capture"]["note"], "night IR")
        again = next(c for c in self.tenants.list_cameras("cafe-a") if c["device_id"] == "cam-3")
        self.assertEqual(again["capture"]["picture"], "face")
        relabeled = self.tenants.upsert_camera(device_id="cam-3", venue_id="cafe-a", label="Lobby")
        self.assertEqual(relabeled["label"], "Lobby")
        self.assertEqual(relabeled["capture"]["picture"], "face")
        self.assertEqual(relabeled["capture"]["shutter"], "1/100")
        cleared = self.tenants.upsert_camera(
            device_id="cam-3",
            venue_id="cafe-a",
            label="Lobby",
            capture={"view": "sideways"},
        )
        self.assertEqual(cleared["capture"]["view"], "")
        self.assertEqual(cleared["capture"]["shutter"], "")


if __name__ == "__main__":
    unittest.main()
