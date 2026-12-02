import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock

from app.identity import merge_users, pick_survivor, resolve_review, split_vector
from app.store import UserStore
from app.tenants import TenantRegistry


class FakeVectors:
    def __init__(self) -> None:
        self.points: dict[str, list[dict]] = {}

    def list_user_points(self, collection, user_id, limit=50, *, with_vectors=False):
        rows = list(self.points.get(user_id, []))[:limit]
        if with_vectors:
            for row in rows:
                row.setdefault("vector", [1.0, 0.0])
        return rows

    def set_point_user_id(self, collection, point_id, user_id):
        moved = None
        for uid, rows in list(self.points.items()):
            keep = []
            for row in list(rows):
                if str(row["id"]) == str(point_id):
                    moved = {**row, "payload": {"user_id": user_id}}
                else:
                    keep.append(row)
            self.points[uid] = keep
        if moved is not None:
            self.points.setdefault(user_id, []).append(moved)
        return True

    def delete_point(self, collection, point_id):
        return True


class IdentityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=os.path.join(self.tmp.name, "users.db"))
        self.users.ensure_schema()
        self.tenants = TenantRegistry(self.users)
        self.tenants.ensure_schema()
        self.vectors = FakeVectors()
        self.venue = "cafe-a"
        self.tenants.upsert_venue(venue_id=self.venue, name="Cafe")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_merge_prefers_named_survivor(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        self.users.set_profile(self.venue, a["user_id"], display_name="Anna")
        self.vectors.points[a["user_id"]] = [{"id": "p1", "payload": {"user_id": a["user_id"]}}]
        self.vectors.points[b["user_id"]] = [{"id": "p2", "payload": {"user_id": b["user_id"]}}]
        self.users.record_visit(
            venue_id=self.venue,
            user_id=b["user_id"],
            camera_id="cam",
            device_id=None,
            action="create",
            similarity=None,
            external_event_id="e1",
        )
        result = merge_users(
            self.users,
            self.vectors,
            venue_id=self.venue,
            collection="sjtv_cafe-a_face",
            user_a=a["user_id"],
            user_b=b["user_id"],
            actor="test",
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["survivor"]["user_id"], a["user_id"])
        loser = self.users.get(self.venue, b["user_id"])
        self.assertEqual(loser.get("merged_into"), a["user_id"])
        report = self.users.visitor_analytics(self.venue)
        # visits reattributed
        self.assertTrue(any(v["user_id"] == a["user_id"] for v in report["visitors"]))

    def test_split_creates_new_short_key(self) -> None:
        user = self.users.upsert(self.venue, "cccccccc-cccc-cccc-cccc-cccccccccccc")
        self.vectors.points[user["user_id"]] = [
            {"id": "p1", "payload": {"user_id": user["user_id"]}, "vector": [1.0, 0.0]},
            {"id": "p2", "payload": {"user_id": user["user_id"]}, "vector": [0.0, 1.0]},
        ]
        result = split_vector(
            self.users,
            self.vectors,
            venue_id=self.venue,
            collection="sjtv_cafe-a_face",
            user_id=user["user_id"],
            point_id="p2",
            actor="test",
        )
        self.assertTrue(result["ok"])
        self.assertNotEqual(result["user"]["user_id"], user["user_id"])
        self.assertEqual(len(result["user"]["short_key"]), 8)

    def test_merge_prefers_real_name_over_placeholder(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaa09")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbb09")
        self.users.set_profile(self.venue, a["user_id"], display_name="Сергей")
        self.users.set_profile(self.venue, b["user_id"], display_name="Сотрудник")
        self.users.set_role(self.venue, a["user_id"], "employee")
        self.users.set_role(self.venue, b["user_id"], "employee")
        self.vectors.points[a["user_id"]] = []
        self.vectors.points[b["user_id"]] = [
            {"id": "p1", "payload": {"user_id": b["user_id"]}},
            {"id": "p2", "payload": {"user_id": b["user_id"]}},
            {"id": "p3", "payload": {"user_id": b["user_id"]}},
            {"id": "p4", "payload": {"user_id": b["user_id"]}},
            {"id": "p5", "payload": {"user_id": b["user_id"]}},
        ]
        result = merge_users(
            self.users,
            self.vectors,
            venue_id=self.venue,
            collection="sjtv_cafe-a_face",
            user_a=a["user_id"],
            user_b=b["user_id"],
            actor="test",
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["survivor"]["user_id"], a["user_id"])
        self.assertEqual(result["survivor"].get("display_name"), "Сергей")
        self.assertEqual(result["loser_id"], b["user_id"])
        loser = self.users.get(self.venue, b["user_id"])
        self.assertEqual(loser.get("merged_into"), a["user_id"])
        staff_ids = {r["user_id"] for r in self.users.list_staff(self.venue)}
        self.assertIn(a["user_id"], staff_ids)
        self.assertNotIn(b["user_id"], staff_ids)

    def test_merge_keeps_richer_comment_and_better_face(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaa01")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbb01")
        self.users.set_profile(self.venue, a["user_id"], display_name="Ann", comment="x")
        self.users.set_profile(
            self.venue, b["user_id"], display_name="Anna Petrovna", comment="VIP regular · table 4"
        )
        # JPEG-ish tiny payload
        weak = b"\xff\xd8\xff\xd9"
        strong = b"\xff\xd8" + (b"\x00" * 40) + b"\xff\xd9"
        self.users.set_last_face(self.venue, a["user_id"], weak, quality=1.0, force=True)
        self.users.set_last_face(self.venue, b["user_id"], strong, quality=9.0, force=True)
        self.vectors.points[a["user_id"]] = [{"id": "p1", "payload": {"user_id": a["user_id"]}}]
        self.vectors.points[b["user_id"]] = [{"id": "p2", "payload": {"user_id": b["user_id"]}}]
        result = merge_users(
            self.users,
            self.vectors,
            venue_id=self.venue,
            collection="sjtv_cafe-a_face",
            user_a=a["user_id"],
            user_b=b["user_id"],
            actor="test",
        )
        self.assertTrue(result["ok"])
        survivor = result["survivor"]
        self.assertEqual(survivor["user_id"], b["user_id"])  # better face_quality
        self.assertEqual(survivor.get("display_name"), "Anna Petrovna")
        self.assertIn("VIP", survivor.get("comment") or "")
        self.assertAlmostEqual(float(survivor.get("face_quality") or 0), 9.0)

    def test_merge_response_omits_face_b64(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaa02")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbb02")
        face = b"\xff\xd8" + (b"\x00" * 40) + b"\xff\xd9"
        self.users.set_last_face(self.venue, a["user_id"], face, quality=5.0, force=True)
        self.vectors.points[a["user_id"]] = [{"id": "p1", "payload": {"user_id": a["user_id"]}}]
        self.vectors.points[b["user_id"]] = [{"id": "p2", "payload": {"user_id": b["user_id"]}}]
        result = merge_users(
            self.users,
            self.vectors,
            venue_id=self.venue,
            collection="sjtv_cafe-a_face",
            user_a=a["user_id"],
            user_b=b["user_id"],
            actor="test",
        )
        self.assertTrue(result["ok"])
        self.assertNotIn("last_face_b64", result["survivor"])

    def test_mark_merged_patches_colon_alias_docs(self) -> None:
        """HostAI import rows may exist only as venue:uid — update() on venue_uid 404'd."""
        loser_id = "ea82bca0-8985-59a9-82f0-53c4818f67bf"
        survivor_id = "5e9d4ad7-a533-4353-9030-4fd357158227"
        colon_ref = MagicMock()
        under_ref = MagicMock()
        colon_snap = MagicMock()
        colon_snap.exists = True
        colon_ref.get.return_value = colon_snap

        def doc_factory(doc_id: str):
            if ":" in doc_id:
                return colon_ref
            return under_ref

        coll = MagicMock()
        coll.document.side_effect = doc_factory
        fs = MagicMock()
        fs.collection.return_value = coll
        store = UserStore.__new__(UserStore)
        store.backend = "firestore"
        store._fs = fs
        store.sqlite_path = os.path.join(self.tmp.name, "unused.db")

        # get() returns a profile so mark_merged proceeds
        store.get = MagicMock(  # type: ignore[method-assign]
            return_value={"user_id": loser_id, "venue_id": self.venue, "merged_into": ""}
        )
        out = store.mark_merged(self.venue, loser_id, survivor_id)
        self.assertIsNotNone(out)
        under_ref.set.assert_called()
        colon_ref.set.assert_called()
        patch = under_ref.set.call_args[0][0]
        self.assertEqual(patch.get("merged_into"), survivor_id)

    def test_review_reject(self) -> None:
        a = self.users.upsert(self.venue, "dddddddd-dddd-dddd-dddd-dddddddddddd")
        b = self.users.upsert(self.venue, "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee")
        pair = self.users.enqueue_review_pair(self.venue, a["user_id"], b["user_id"], 0.65)
        self.assertIsNotNone(pair)
        again = self.users.enqueue_review_pair(self.venue, b["user_id"], a["user_id"], 0.66)
        self.assertEqual(again["pair_id"], pair["pair_id"])
        result = resolve_review(
            self.users,
            self.vectors,
            venue_id=self.venue,
            collection="sjtv_cafe-a_face",
            pair_id=pair["pair_id"],
            same=False,
            actor="test",
        )
        self.assertTrue(result.get("ok"))
        self.assertEqual(self.users.get_review_pair(pair["pair_id"])["status"], "rejected")

    def test_footfall_windows(self) -> None:
        visitor = self.users.upsert(self.venue, "ffffffff-ffff-ffff-ffff-ffffffffffff")
        employee = self.users.upsert(self.venue, "11111111-1111-1111-1111-111111111111", role="employee")
        unnamed = self.users.upsert(self.venue, "22222222-2222-2222-2222-222222222222")
        self.users.set_profile(self.venue, visitor["user_id"], display_name="Aida")
        now = time.time()
        for idx, user in enumerate((visitor, employee, unnamed)):
            self.users.record_visit(
                venue_id=self.venue,
                user_id=user["user_id"],
                camera_id="cam",
                device_id=None,
                action="create",
                similarity=None,
                external_event_id=f"today{idx}",
                seen_at=now,
            )
        report = self.users.footfall_windows(self.venue, now_ts=now, tz_name="Asia/Almaty")
        today = report["today"]
        self.assertEqual(today["unique_total"], 3)
        self.assertEqual(today["visitor_unique"], 2)
        self.assertEqual(today["employee_unique"], 1)
        self.assertEqual(today["unnamed"], 1)
        self.assertEqual(today["unique_total"], today["visitor_unique"] + today["employee_unique"])
        self.assertGreaterEqual(today["detections"], 3)
        self.assertIn("yesterday", report)
        self.assertIn("week", report)

    def test_footfall_today_opens_at_6am(self) -> None:
        from datetime import datetime
        from zoneinfo import ZoneInfo

        zone = ZoneInfo("Asia/Almaty")
        guest = self.users.upsert(self.venue, "33333333-3333-3333-3333-333333333333")
        early = datetime(2026, 11, 27, 5, 30, tzinfo=zone).timestamp()
        late = datetime(2026, 11, 27, 6, 30, tzinfo=zone).timestamp()
        now = datetime(2026, 11, 27, 7, 0, tzinfo=zone).timestamp()
        self.users.record_visit(
            venue_id=self.venue, user_id=guest["user_id"], camera_id="cam", device_id=None,
            action="match", similarity=None, external_event_id="before-6", seen_at=early,
        )
        self.users.record_visit(
            venue_id=self.venue, user_id=guest["user_id"], camera_id="cam", device_id=None,
            action="match", similarity=None, external_event_id="after-6", seen_at=late,
        )
        report = self.users.footfall_windows(self.venue, now_ts=now, tz_name="Asia/Almaty")
        self.assertEqual(report["today"]["detections"], 1)
        self.assertEqual(report["yesterday"]["detections"], 1)


if __name__ == "__main__":
    unittest.main()
