import os
import tempfile
import unittest

from app.tenants import TenantRegistry
from app.store import UserStore
from app.venue_segments import (
    PRODUCT_HORECA,
    PRODUCT_RETAIL,
    VISION_SJ_TEST,
    horeca_sync_targets,
    hostai_place_id,
    is_horeca,
    normalize_product_line,
    uses_hostai_telegram_bridge,
    uses_vision_telegram,
)


class VenueSegmentsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=os.path.join(self.tmp.name, "users.db"))
        self.users.ensure_schema()
        self.tenants = TenantRegistry(self.users)
        self.tenants.ensure_schema()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_canonical_horeca_map(self) -> None:
        ids = {t["venue_id"] for t in horeca_sync_targets()}
        self.assertEqual(
            ids,
            {
                "hookahplace-estet-2",
                "ng-7hills",
                "ng-markova",
                "shishka-markova",
                "hookahplace-metropole",
                "negorchit-jeltoqsan",
            },
        )
        self.assertEqual(normalize_product_line(None, venue_id="akula-jubanovyh"), PRODUCT_RETAIL)
        self.assertEqual(normalize_product_line(None, venue_id="ng-7hills"), PRODUCT_HORECA)

    def test_horeca_upsert_clears_telegram(self) -> None:
        row = self.tenants.upsert_venue(
            venue_id="ng-7hills",
            name="NG 7hills",
            product_line=PRODUCT_HORECA,
        )
        self.assertEqual(row["product_line"], PRODUCT_HORECA)
        self.assertEqual(row["telegram_bot_token"], "")
        self.assertEqual(row["telegram_chat_id"], "")
        self.assertEqual(row["telegram_webhook_secret"], "")
        public = self.tenants._public_venue(row)
        self.assertEqual(public["product_line"], PRODUCT_HORECA)
        self.assertFalse(public["telegram_bot_token_set"])
        self.assertFalse(uses_vision_telegram(row))
        self.assertTrue(is_horeca(row))

    def test_retail_vision_uses_hostai_bridge(self) -> None:
        row = self.tenants.upsert_venue(
            venue_id="akula-jubanovyh",
            name="Akula",
            telegram_bot_token="tok",
            telegram_chat_id="-1",
            product_line=PRODUCT_RETAIL,
            vision_backend=VISION_SJ_TEST,
        )
        self.assertEqual(row["product_line"], PRODUCT_RETAIL)
        self.assertEqual(row["telegram_bot_token"], "tok")
        self.assertTrue(str(row["telegram_webhook_secret"]).strip())
        self.assertTrue(uses_hostai_telegram_bridge(row))
        self.assertFalse(uses_vision_telegram(row))
        self.assertEqual(hostai_place_id(row), "akula-jubanovyh")


if __name__ == "__main__":
    unittest.main()
