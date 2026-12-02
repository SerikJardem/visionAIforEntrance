"""Staff display_name merge across underscore/colon user doc aliases."""

from __future__ import annotations

import unittest

from app.staff_names import _name_from_profile, apply_hostai_face_links
from app.store import UserStore


class StaffNamesTests(unittest.TestCase):
    def test_name_from_profile_fallbacks(self) -> None:
        self.assertEqual(_name_from_profile({"display_name": "Ada"}), "Ada")
        self.assertEqual(_name_from_profile({"name": "Bob"}), "Bob")
        self.assertEqual(
            _name_from_profile({"first_name": "Ann", "last_name": "Lee"}),
            "Ann Lee",
        )

    def test_merge_user_docs_prefers_nonempty_name_and_employee(self) -> None:
        merged = UserStore._merge_user_docs(
            {
                "user_id": "u1",
                "role": "visitor",
                "display_name": "",
                "last_face_b64": "aaa",
                "face_quality": 1.0,
            },
            {
                "user_id": "u1",
                "role": "employee",
                "display_name": "Касиет",
                "last_face_b64": "",
                "face_quality": 0.0,
            },
        )
        assert merged is not None
        self.assertEqual(merged["display_name"], "Касиет")
        self.assertEqual(merged["role"], "employee")
        self.assertEqual(merged["last_face_b64"], "aaa")

    def test_apply_hostai_face_links_promotes_visitor(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "users.db")
            store = UserStore(backend="sqlite", sqlite_path=path)
            store.ensure_schema()
            store.upsert("hookahplace-estet-2", "face-darya", role="visitor")
            store.set_profile(
                "hookahplace-estet-2", "face-darya", display_name="Дарья"
            )
            stats = apply_hostai_face_links(
                store,
                venue_id="hookahplace-estet-2",
                links=[
                    {
                        "face_id": "face-darya",
                        "employee_id": "73",
                        "display_name": "Дарья",
                    }
                ],
            )
            self.assertEqual(stats["promoted"], 1)
            self.assertEqual(stats["linked"], 1)
            row = store.get("hookahplace-estet-2", "face-darya")
            assert row is not None
            self.assertEqual(row["role"], "employee")
            staff = {r["user_id"] for r in store.list_staff("hookahplace-estet-2")}
            self.assertIn("face-darya", staff)

    def test_complete_roster_retires_people_missing_from_the_directory(self) -> None:
        import tempfile
        from pathlib import Path

        venue = "hookahplace-estet-2"
        with tempfile.TemporaryDirectory() as tmp:
            store = UserStore(backend="sqlite", sqlite_path=str(Path(tmp) / "users.db"))
            store.ensure_schema()
            store.upsert(venue, "face-keep", role="visitor")
            store.upsert(venue, "face-fired", role="employee")
            store.set_profile(venue, "face-fired", display_name="Бывший")
            store.upsert_face_employee_link(
                venue, "face-fired", "41", display_name="Бывший", is_active=True
            )
            stats = apply_hostai_face_links(
                store,
                venue_id=venue,
                links=[{"face_id": "face-keep", "employee_id": "7", "display_name": "На смене"}],
                roster_complete=True,
            )
            self.assertEqual(stats["retired"], 1)
            self.assertIsNone(stats.get("refused"))
            kept = store.get(venue, "face-keep")
            fired = store.get(venue, "face-fired")
            assert kept is not None and fired is not None
            self.assertEqual(kept["role"], "employee")
            self.assertEqual(fired["role"], "visitor")
            link = store.get_face_employee_link(venue, "face-fired")
            assert link is not None
            self.assertFalse(link["is_active"])
            staff = {r["user_id"] for r in store.list_staff(venue)}
            self.assertEqual(staff, {"face-keep"})

    def test_empty_roster_does_not_wipe_staff_unless_allowed(self) -> None:
        import tempfile
        from pathlib import Path

        venue = "shishka-markova"
        with tempfile.TemporaryDirectory() as tmp:
            store = UserStore(backend="sqlite", sqlite_path=str(Path(tmp) / "users.db"))
            store.ensure_schema()
            store.upsert(venue, "face-ada", role="employee")
            store.upsert_face_employee_link(
                venue, "face-ada", "3", display_name="Ада", is_active=True
            )
            refused = apply_hostai_face_links(
                store,
                venue_id=venue,
                links=[],
                roster_complete=True,
            )
            self.assertEqual(refused["refused"], "empty_roster")
            self.assertEqual(refused["retired"], 0)
            still = store.get(venue, "face-ada")
            assert still is not None
            self.assertEqual(still["role"], "employee")
            cleared = apply_hostai_face_links(
                store,
                venue_id=venue,
                links=[],
                roster_complete=True,
                allow_empty=True,
            )
            self.assertEqual(cleared["retired"], 1)
            visitor = store.get(venue, "face-ada")
            assert visitor is not None
            self.assertEqual(visitor["role"], "visitor")
            self.assertEqual(store.list_staff(venue), [])

    def test_partial_promote_does_not_retire(self) -> None:
        import tempfile
        from pathlib import Path

        venue = "ng-7hills"
        with tempfile.TemporaryDirectory() as tmp:
            store = UserStore(backend="sqlite", sqlite_path=str(Path(tmp) / "users.db"))
            store.ensure_schema()
            store.upsert(venue, "face-keep", role="employee")
            store.upsert(venue, "face-other", role="employee")
            stats = apply_hostai_face_links(
                store,
                venue_id=venue,
                links=[{"face_id": "face-keep", "employee_id": "1"}],
            )
            self.assertEqual(stats["retired"], 0)
            other = store.get(venue, "face-other")
            assert other is not None
            self.assertEqual(other["role"], "employee")


if __name__ == "__main__":
    unittest.main()
