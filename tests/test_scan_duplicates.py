import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch


from fastapi import HTTPException
from starlette.requests import Request

from app.identity import scan_duplicate_pairs
from app.main import require_internal_job
from app.store import UserStore
from app.tenants import TenantRegistry


class FakeVectors:
    def __init__(self, scores: dict[tuple[str, str], float] | None = None) -> None:
        self.scores = scores or {}
        self.points: dict[str, list[dict]] = {}

    def list_user_points(self, collection, user_id, limit=50, *, with_vectors=False):
        rows = list(self.points.get(user_id, []))[:limit]
        if with_vectors:
            for row in rows:
                row.setdefault("vector", [1.0, 0.0])
        return rows

    def set_point_user_id(self, collection, point_id, user_id):
        return True


class ScanDuplicatesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=os.path.join(self.tmp.name, "users.db"))
        self.users.ensure_schema()
        self.tenants = TenantRegistry(self.users)
        self.tenants.ensure_schema()
        self.venue = "cafe-a"
        self.tenants.upsert_venue(venue_id=self.venue, name="Cafe")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _request(self, *, secret: str = "", bearer: str = "") -> Request:
        headers: list[tuple[bytes, bytes]] = []
        if secret:
            headers.append((b"x-internal-job-secret", secret.encode()))
        if bearer:
            headers.append((b"authorization", f"Bearer {bearer}".encode()))
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/internal/scan-duplicates",
            "headers": headers,
        }
        return Request(scope)

    def test_auth_rejects_missing_and_wrong_secret(self) -> None:
        with patch.dict(os.environ, {"INTERNAL_JOB_SECRET": "expected-secret"}, clear=False):
            with self.assertRaises(HTTPException) as missing:
                require_internal_job(self._request())
            self.assertEqual(missing.exception.status_code, 401)

            with self.assertRaises(HTTPException) as wrong:
                require_internal_job(self._request(secret="nope"))
            self.assertEqual(wrong.exception.status_code, 401)

            require_internal_job(self._request(secret="expected-secret"))
            require_internal_job(self._request(bearer="expected-secret"))

    def test_auth_fails_closed_when_secret_unset(self) -> None:
        with patch.dict(os.environ, {"INTERNAL_JOB_SECRET": ""}, clear=False):
            with self.assertRaises(HTTPException) as err:
                require_internal_job(self._request(secret="anything"))
            self.assertEqual(err.exception.status_code, 503)

    def test_list_review_pairs_fifo_by_created_at(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        c = self.users.upsert(self.venue, "cccccccc-cccc-cccc-cccc-cccccccccccc")
        d = self.users.upsert(self.venue, "dddddddd-dddd-dddd-dddd-dddddddddddd")
        first = self.users.enqueue_review_pair(self.venue, a["user_id"], b["user_id"], 0.62)
        second = self.users.enqueue_review_pair(self.venue, c["user_id"], d["user_id"], 0.70)
        assert first and second
        import sqlite3

        con = sqlite3.connect(self.users.sqlite_path)
        con.execute(
            "UPDATE review_pairs SET created_at=? WHERE pair_id=?",
            (time.time() - 50, first["pair_id"]),
        )
        con.execute(
            "UPDATE review_pairs SET created_at=? WHERE pair_id=?",
            (time.time() - 10, second["pair_id"]),
        )
        con.commit()
        con.close()

        pending = self.users.list_review_pairs(self.venue, status="pending", limit=10, order="fifo")
        self.assertEqual([p["pair_id"] for p in pending], [first["pair_id"], second["pair_id"]])
        lifo = self.users.list_review_pairs(self.venue, status="pending", limit=10, order="lifo")
        self.assertEqual([p["pair_id"] for p in lifo], [second["pair_id"], first["pair_id"]])

    def test_enqueue_idempotent_marks_created_false(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        first = self.users.enqueue_review_pair(self.venue, a["user_id"], b["user_id"], 0.65)
        again = self.users.enqueue_review_pair(self.venue, b["user_id"], a["user_id"], 0.66)
        assert first and again
        self.assertTrue(first.get("created"))
        self.assertFalse(again.get("created"))
        self.assertEqual(first["pair_id"], again["pair_id"])
        pending = self.users.list_review_pairs(self.venue, status="pending", limit=10)
        self.assertEqual(len(pending), 1)

    def test_scan_counts_already_pending_separately(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        self.users.set_last_face(self.venue, a["user_id"], b"\xff\xd8\xff\xd9a")
        self.users.set_last_face(self.venue, b["user_id"], b"\xff\xd8\xff\xd9b")
        self.users.record_visit(
            venue_id=self.venue,
            user_id=a["user_id"],
            camera_id="cam",
            device_id=None,
            action="create",
            similarity=None,
            external_event_id="e1",
        )
        self.users.record_visit(
            venue_id=self.venue,
            user_id=b["user_id"],
            camera_id="cam",
            device_id=None,
            action="create",
            similarity=None,
            external_event_id="e2",
        )
        self.users.enqueue_review_pair(self.venue, a["user_id"], b["user_id"], 0.65)

        vectors = MagicMock()
        with patch("app.identity.best_pair_score", return_value=0.65), patch(
            "app.identity._reviewable_face", return_value=True
        ):
            scanned = scan_duplicate_pairs(
                self.users,
                vectors,
                venue_id=self.venue,
                collection="sjtv_cafe-a_face",
                limit_users=10,
            )
        self.assertEqual(scanned["enqueued"], 0)
        self.assertEqual(scanned["already_pending"], 1)
        self.assertGreaterEqual(scanned["pending_count"], 1)

    def test_scan_reopens_skipped_when_faces_usable(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        for u in (a, b):
            self.users.record_visit(
                venue_id=self.venue,
                user_id=u["user_id"],
                camera_id="cam",
                device_id=None,
                action="create",
                similarity=None,
                external_event_id=u["user_id"],
            )
        pair = self.users.enqueue_review_pair(self.venue, a["user_id"], b["user_id"], 0.66)
        assert pair
        self.users.set_review_status(pair["pair_id"], "skipped")
        self.assertEqual(self.users.list_review_pairs(self.venue, status="pending"), [])
        vectors = MagicMock()
        with patch("app.identity.best_pair_score", return_value=0.40), patch(
            "app.identity._reviewable_face", return_value=True
        ):
            scanned = scan_duplicate_pairs(
                self.users,
                vectors,
                venue_id=self.venue,
                collection="sjtv_cafe-a_face",
                limit_users=10,
            )
        self.assertEqual(scanned["reopened"], 1)
        self.assertEqual(scanned["pending_count"], 1)

    def test_scan_does_not_enqueue_pairs_without_faces(self) -> None:
        a = self.users.upsert(self.venue, "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        b = self.users.upsert(self.venue, "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        for u in (a, b):
            self.users.record_visit(
                venue_id=self.venue,
                user_id=u["user_id"],
                camera_id="cam",
                device_id=None,
                action="create",
                similarity=None,
                external_event_id=u["user_id"],
            )
        vectors = MagicMock()
        with patch("app.identity.best_pair_score", return_value=0.65):
            scanned = scan_duplicate_pairs(
                self.users,
                vectors,
                venue_id=self.venue,
                collection="sjtv_cafe-a_face",
                limit_users=10,
            )
        self.assertEqual(scanned["enqueued"], 0)
        self.assertEqual(scanned["already_pending"], 0)
        self.assertEqual(scanned["pending_count"], 0)

    def test_last_duplicate_scan_at_persists(self) -> None:
        ts = 1_700_000_123.0
        updated = self.tenants.set_last_duplicate_scan_at(self.venue, ts)
        assert updated is not None
        self.assertEqual(updated.get("last_duplicate_scan_at"), ts)
        again = self.tenants.upsert_venue(venue_id=self.venue, name="Cafe Renamed")
        self.assertEqual(again.get("last_duplicate_scan_at"), ts)


if __name__ == "__main__":
    unittest.main()
