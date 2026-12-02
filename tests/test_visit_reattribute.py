import os
import tempfile
import unittest

from app.store import UserStore


class VisitReattributeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=os.path.join(self.tmp.name, "users.db"))
        self.users.ensure_schema()
        self.venue = "ng-7hills"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_record_visit_remaps_existing_external_event(self) -> None:
        self.users.upsert(self.venue, "loser")
        self.users.upsert(self.venue, "survivor")
        created = self.users.record_visit(
            venue_id=self.venue,
            user_id="loser",
            camera_id=None,
            device_id=None,
            action="match",
            similarity=None,
            external_event_id="vmga:42",
            seen_at=1.0,
        )
        self.assertTrue(created)
        remapped = self.users.record_visit(
            venue_id=self.venue,
            user_id="survivor",
            camera_id=None,
            device_id=None,
            action="match",
            similarity=None,
            external_event_id="vmga:42",
            seen_at=1.0,
        )
        self.assertTrue(remapped)
        moved = self.users.reattribute_visits(self.venue, "loser", "survivor")
        # already remapped by record_visit; nothing left under loser
        self.assertEqual(moved, 0)
        # survivor still owns the visit
        analytics = self.users.visitor_analytics(self.venue)
        guests = {row["user_id"] for row in analytics.get("guests", [])} if isinstance(analytics.get("guests"), list) else set()
        # fallback: query sqlite directly if analytics shape differs
        import sqlite3

        con = sqlite3.connect(self.users.sqlite_path)
        rows = con.execute(
            "SELECT user_id FROM visits WHERE venue_id=? AND external_event_id=?",
            (self.venue, "vmga:42"),
        ).fetchall()
        con.close()
        self.assertEqual(rows, [("survivor",)])


if __name__ == "__main__":
    unittest.main()
