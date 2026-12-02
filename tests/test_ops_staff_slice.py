""" /ops staff: one face id, role=employee only. """

from __future__ import annotations

import tempfile
from pathlib import Path

from app.store import UserStore


def test_list_staff_role_employees_only() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "users.db")
        store = UserStore(backend="sqlite", sqlite_path=path)
        store.ensure_schema()
        store.upsert("v1", "face-a", role="employee")
        store.set_profile("v1", "face-a", display_name="Ada")
        store.upsert("v1", "face-b", role="visitor")
        store.set_profile("v1", "face-b", display_name="Bea")
        # HostAI face link still counts as staff even if Vision role lagged.
        store.upsert_face_employee_link(
            "v1", "face-b", "emp-99", display_name="Bea", is_active=True
        )
        rows = store.list_staff("v1")
        by_id = {r["user_id"]: r for r in rows}
        assert "face-a" in by_id
        assert by_id["face-a"]["display_name"] == "Ada"
        assert by_id["face-a"]["role"] == "employee"
        assert by_id["face-a"]["short_key"]
        assert "face-b" in by_id
        assert by_id["face-b"]["display_name"] == "Bea"
        assert by_id["face-b"]["role"] == "employee"
        # employee_id is not a second identity axis.
        assert "emp-99" not in by_id


def test_find_by_user_id_prefix_when_short_key_differs() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "users.db")
        store = UserStore(backend="sqlite", sqlite_path=path)
        store.ensure_schema()
        uid = "e900d3a5-25ff-5090-b66a-358edba8d204"
        store.upsert("hookahplace-estet-2", uid, role="visitor")
        # Legacy import stored a short key that is not the id prefix.
        con_path = path
        import sqlite3

        con = sqlite3.connect(con_path)
        con.execute(
            "UPDATE users SET short_key=? WHERE user_id=?",
            ("381c6958", uid),
        )
        con.commit()
        con.close()
        row = store.find_by_user_id_prefix("hookahplace-estet-2", "e900d3a5")
        assert row is not None
        assert row["user_id"] == uid
        assert store.find_by_short_key("hookahplace-estet-2", "e900d3a5") is None
        assert store.find_by_short_key("hookahplace-estet-2", "381c6958") is not None


def test_list_staff_hides_merged_loser_even_with_face_link() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "users.db")
        store = UserStore(backend="sqlite", sqlite_path=path)
        store.ensure_schema()
        store.upsert("v1", "survivor", role="employee")
        store.set_profile("v1", "survivor", display_name="Сергей")
        store.upsert("v1", "loser", role="employee")
        store.set_profile("v1", "loser", display_name="Сотрудник")
        store.upsert_face_employee_link(
            "v1", "loser", "emp-1", display_name="Сергей", is_active=True
        )
        store.mark_merged("v1", "loser", "survivor")
        rows = store.list_staff("v1")
        by_id = {r["user_id"]: r for r in rows}
        assert "survivor" in by_id
        assert "loser" not in by_id


def test_list_staff_finds_employee_buried_by_recent_visitors() -> None:
    """Busy venues must not hide employees behind the newest-N visitor window."""
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "users.db")
        store = UserStore(backend="sqlite", sqlite_path=path)
        store.ensure_schema()
        store.upsert("v1", "old-emp", role="employee")
        store.set_profile("v1", "old-emp", display_name="Old Emp")
        for i in range(80):
            store.upsert("v1", f"visitor-{i:03d}", role="visitor")
        rows = store.list_staff("v1", limit=20)
        by_id = {r["user_id"]: r for r in rows}
        assert "old-emp" in by_id
        assert by_id["old-emp"]["display_name"] == "Old Emp"
