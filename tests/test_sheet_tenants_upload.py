import unittest

from app.sheet_tenants import SHEET_HEADERS, _normalize_upload_matrix, _preserve_passwords


class SheetUploadTest(unittest.TestCase):
    def test_normalize_requires_venue_and_email(self) -> None:
        with self.assertRaises(ValueError):
            _normalize_upload_matrix([["venue_name"], ["Akula"]])

    def test_preserve_blank_password(self) -> None:
        existing = [
            list(SHEET_HEADERS),
            [
                "Akula",
                "akula-jubanovyh",
                "",
                "",
                "",
                "",
                "",
                "",
                "Owner",
                "",
                "owner@hostai.kz",
                "secret123",
                "",
                "true",
                "",
                "",
            ],
        ]
        new = [
            list(SHEET_HEADERS),
            [
                "Akula",
                "akula-jubanovyh",
                "Aktobe",
                "",
                "",
                "",
                "",
                "",
                "Owner",
                "",
                "owner@hostai.kz",
                "",
                "",
                "true",
                "",
                "",
            ],
        ]
        fixed = _preserve_passwords(new, existing)
        self.assertEqual(fixed[1][SHEET_HEADERS.index("password")], "secret123")
        self.assertEqual(fixed[1][SHEET_HEADERS.index("city")], "Aktobe")


if __name__ == "__main__":
    unittest.main()
