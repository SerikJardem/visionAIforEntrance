import tempfile
import unittest
from pathlib import Path

from app.store import UserStore


class SetLastFaceQualityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "users.db")
        self.users = UserStore(backend="sqlite", sqlite_path=self.db)
        self.users.ensure_schema()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_keeps_higher_quality_benchmark(self) -> None:
        u = self.users.upsert("venue", "user-1")
        self.assertTrue(
            self.users.set_last_face(
                "venue",
                u["user_id"],
                b"\xff\xd8\xff\xd9better",
                quality=10.0,
                gender="female",
                age_range="26-35",
            )
        )
        mid = self.users.get("venue", u["user_id"])
        self.assertTrue(mid and mid.get("last_face_b64"))
        self.assertEqual(mid.get("gender"), "female")
        self.assertEqual(mid.get("age_range"), "26-35")

        # Lower quality must not replace the benchmark thumb.
        self.assertFalse(
            self.users.set_last_face(
                "venue",
                u["user_id"],
                b"\xff\xd8\xff\xd9worse!",
                quality=1.0,
                gender="male",
                age_range="46-55",
            )
        )
        after = self.users.get("venue", u["user_id"])
        self.assertEqual(after.get("face_quality"), 10.0)
        self.assertEqual(after.get("gender"), "female")
        self.assertEqual(after.get("age_range"), "26-35")
        import base64

        self.assertEqual(base64.b64decode(after["last_face_b64"]), b"\xff\xd8\xff\xd9better")

        # Higher quality replaces.
        self.assertTrue(
            self.users.set_last_face(
                "venue",
                u["user_id"],
                b"\xff\xd8\xff\xd9best!!",
                quality=20.0,
                gender="female",
                age_range="26-35",
            )
        )
        best = self.users.get("venue", u["user_id"])
        self.assertEqual(best.get("face_quality"), 20.0)
        self.assertEqual(base64.b64decode(best["last_face_b64"]), b"\xff\xd8\xff\xd9best!!")

    def test_analytics_export_includes_demographics(self) -> None:
        u = self.users.upsert("venue", "user-2")
        self.users.set_last_face(
            "venue",
            u["user_id"],
            b"\xff\xd8\xff\xd9x",
            quality=5.0,
            gender="male",
            age_range="36-45",
        )
        self.users.record_visit(
            venue_id="venue",
            user_id=u["user_id"],
            camera_id="cam",
            device_id=None,
            action="create",
            similarity=None,
            external_event_id=None,
        )
        export = self.users.analytics_export("venue")
        guest = export["guests"][0]
        self.assertEqual(guest["gender"], "male")
        self.assertEqual(guest["age_range"], "36-45")
        self.assertTrue(guest["has_face"])


if __name__ == "__main__":
    unittest.main()
