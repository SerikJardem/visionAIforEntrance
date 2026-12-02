import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.store import UserStore
from app.tenants import TenantRegistry
from app import visitors


class EmployeeFirstCheckinTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=str(Path(self.tmp.name) / "users.db"))
        self.users.ensure_schema()
        self.tenants = TenantRegistry(self.users)
        self.tenants.ensure_schema()
        self.tenants.upsert_venue(
            venue_id="cafe",
            name="Cafe",
            telegram_bot_token="tok",
            telegram_chat_id="-1",
            employee_alert_mode="all",
            employee_first_checkin=True,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_claim_window_only_once(self) -> None:
        user = self.users.upsert("cafe", "emp-1", "employee")
        window = visitors.employee_workday_window_start()
        self.assertTrue(self.users.claim_employee_alert_window("cafe", user["user_id"], window))
        self.assertFalse(self.users.claim_employee_alert_window("cafe", user["user_id"], window))
        stored = self.users.get("cafe", user["user_id"]) or {}
        self.assertEqual(float(stored.get("employee_alert_window_start") or 0), window)

    def test_flag_preserved_when_mode_changes(self) -> None:
        self.tenants.upsert_venue(venue_id="cafe", employee_alert_mode="guests")
        venue = self.tenants.get_venue("cafe") or {}
        self.assertEqual(venue.get("employee_alert_mode"), "guests")
        self.assertTrue(venue.get("employee_first_checkin"))
        self.tenants.upsert_venue(venue_id="cafe", employee_alert_mode="all")
        venue = self.tenants.get_venue("cafe") or {}
        self.assertTrue(venue.get("employee_first_checkin"))

    def test_first_checkin_text_aliases(self) -> None:
        self.assertTrue(visitors._first_checkin_from_text("первый приход вкл"))
        self.assertFalse(visitors._first_checkin_from_text("первый приход выкл"))
        self.assertIsNone(visitors._first_checkin_from_text("сотрудники off"))


if __name__ == "__main__":
    unittest.main()
