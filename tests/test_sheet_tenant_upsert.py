import unittest

from app.sheet_tenants import SHEET_HEADERS, _dict_to_sheet_row


class SheetTenantUpsertUnit(unittest.TestCase):
    def test_dict_to_row_keeps_password_when_blank(self) -> None:
        row = _dict_to_sheet_row(
            {
                "venue_id": "ng-7hills",
                "venue_name": "NG 7hills",
                "email": "ng7hills@hostai.kz",
                "password": "",
                "city": "Almaty",
            },
            existing={"password": "keep-me", "owner_name": "Old"},
        )
        self.assertEqual(row[SHEET_HEADERS.index("password")], "keep-me")
        self.assertEqual(row[SHEET_HEADERS.index("city")], "Almaty")
        self.assertEqual(row[SHEET_HEADERS.index("email")], "ng7hills@hostai.kz")

    def test_requires_email(self) -> None:
        with self.assertRaises(ValueError):
            _dict_to_sheet_row({"venue_id": "x"}, existing={})


if __name__ == "__main__":
    unittest.main()
