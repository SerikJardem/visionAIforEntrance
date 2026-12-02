import os
import tempfile
import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from app.store import UserStore
from app import visitors
from app.tenants import TenantRegistry, short_key


class VisitorFlowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.users = UserStore(sqlite_path=os.path.join(self.tmp.name, "users.db"))
        self.users.ensure_schema()
        self.tenants = TenantRegistry(self.users)
        self.tenants.ensure_schema()
        self.venue = self.tenants.upsert_venue(
            venue_id="ng7hills",
            name="7 Hills",
            telegram_bot_token="tok",
            telegram_chat_id="-5444550733",
        )
        self.calls: list[tuple[str, dict]] = []

        def fake_api(method, fields=None, files=None, bot_token=None):
            self.calls.append((method, fields or {}))
            if method == "sendMessage" and "Ответьте" in str((fields or {}).get("text")):
                return {"ok": True, "result": {"message_id": 77}}
            return {"ok": True, "result": {"message_id": 1}}

        self._orig = visitors.telegram_api
        visitors.telegram_api = fake_api

    def tearDown(self) -> None:
        visitors.telegram_api = self._orig
        self.tmp.cleanup()

    def _with_face(self, user: dict) -> dict:
        """Review cards require last_face thumbs; give tests a tiny JPEG-ish blob."""
        self.users.set_last_face("ng7hills", user["user_id"], b"\xff\xd8\xff\xd9fakejpeg")
        return self.users.get("ng7hills", user["user_id"]) or user

    def test_name_and_comment_are_stored_and_counted_once(self) -> None:
        user = self.users.upsert("ng7hills", "c03c124e-cc5e-4bdf-a909-60658430a006", "visitor")
        key = short_key(user["user_id"])
        self.assertEqual(user["short_key"], key)
        self.assertEqual(user["display_name"], "")
        first = self.users.record_visit(
            venue_id="ng7hills",
            user_id=user["user_id"],
            camera_id="cam_201",
            device_id="ng-7hills-domophone",
            action="create",
            similarity=None,
            external_event_id="track-1",
            seen_at=1_700_000_000,
        )
        second = self.users.record_visit(
            venue_id="ng7hills",
            user_id=user["user_id"],
            camera_id="cam_201",
            device_id="ng-7hills-domophone",
            action="match",
            similarity=0.9,
            external_event_id="track-1",
            seen_at=1_700_000_010,
        )
        self.assertTrue(first)
        self.assertFalse(second)

        unnamed = visitors.visitor_caption(
            user,
            when=datetime(2026, 9, 5, 12, 12, tzinfo=ZoneInfo("Asia/Almaty")),
        )
        self.assertIn(f"🔑 {key} / 05.09", unnamed)
        self.assertNotIn(user["user_id"], unnamed)
        self.assertNotIn("👤", unnamed)
        self.assertEqual(len(visitors.visitor_keyboard(user)["inline_keyboard"][0]), 3)

        visitors.handle_telegram_update(
            self.users,
            {
                "callback_query": {
                    "id": "cb1",
                    "data": f"n:{key}",
                    "message": {"message_id": 10, "chat": {"id": -5444550733}},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        saved = visitors.handle_telegram_update(
            self.users,
            {
                "message": {
                    "message_id": 88,
                    "text": "Serik Jardem",
                    "chat": {"id": -5444550733},
                    "reply_to_message": {"message_id": 77},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        self.assertEqual(saved["display_name"], "Serik Jardem")
        self.users.save_prompt(
            chat_id="-5444550733",
            prompt_message_id=90,
            venue_id="ng7hills",
            user_id=user["user_id"],
            field="comment",
            card_message_id=10,
        )
        replied_to_card = visitors.handle_telegram_update(
            self.users,
            {
                "message": {
                    "message_id": 91,
                    "text": "у входа",
                    "chat": {"id": -5444550733},
                    "reply_to_message": {"message_id": 10},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        self.assertEqual(replied_to_card["comment"], "у входа")
        visitors.handle_telegram_update(
            self.users,
            {
                "callback_query": {
                    "id": "cb2",
                    "data": f"c:{key}",
                    "message": {"message_id": 10, "chat": {"id": -5444550733}},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        visitors.handle_telegram_update(
            self.users,
            {
                "message": {
                    "message_id": 89,
                    "text": "Предложить молочный улун",
                    "chat": {"id": -5444550733},
                    "reply_to_message": {"message_id": 77},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        profile = self.users.get("ng7hills", user["user_id"])
        assert profile is not None
        self.assertEqual(profile["display_name"], "Serik Jardem")
        self.assertEqual(profile["comment"], "Предложить молочный улун")
        self.assertEqual(profile["role"], "visitor")
        named = visitors.visitor_caption(
            profile,
            when=datetime(2026, 8, 23, 13, 45, tzinfo=ZoneInfo("Asia/Almaty")),
        )
        self.assertIn("👤 Serik Jardem", named)
        self.assertIn("💬 Предложить молочный улун", named)
        self.assertIn(f"🔑 {key} / 23.08", named)
        # Name/comment set → Изменить + Сотрудник (no add-only Имя/Коммент)
        named_kb = visitors.visitor_keyboard(profile)["inline_keyboard"][0]
        self.assertEqual(len(named_kb), 2)
        self.assertEqual(named_kb[0]["text"], "✏️ Изменить")
        self.assertTrue(named_kb[0]["callback_data"].startswith("x:"))
        self.assertEqual(named_kb[1]["text"], "Сотрудник")

        report = self.users.visitor_analytics("ng7hills", device_id="ng-7hills-domophone")
        self.assertEqual(report["unique_visitors"], 1)
        self.assertEqual(report["visits"], 1)
        self.assertEqual(report["visitors"][0]["display_name"], "Serik Jardem")

    def test_edit_button_rewrites_name_and_comment(self) -> None:
        user = self.users.upsert("ng7hills", "edit-user-0001-aaaa-bbbb-cccccccccccc", "visitor")
        self.users.set_profile("ng7hills", user["user_id"], display_name="Old Name", comment="old note")
        profile = self.users.get("ng7hills", user["user_id"])
        assert profile is not None
        key = profile["short_key"]

        kb = visitors.visitor_keyboard(profile)
        self.assertEqual(kb["inline_keyboard"][0][0]["callback_data"], f"x:{key}")
        edit_kb = visitors.visitor_edit_keyboard(profile)
        self.assertEqual(edit_kb["inline_keyboard"][0][0]["callback_data"], f"xn:{key}")
        self.assertEqual(edit_kb["inline_keyboard"][0][1]["callback_data"], f"xc:{key}")

        # Open edit menu on the card
        visitors.handle_telegram_update(
            self.users,
            {
                "callback_query": {
                    "id": "edit-open",
                    "data": f"x:{key}",
                    "message": {"message_id": 42, "chat": {"id": -5444550733}},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        self.assertTrue(any(m == "editMessageReplyMarkup" for m, _ in self.calls))

        # Rewrite name
        visitors.handle_telegram_update(
            self.users,
            {
                "callback_query": {
                    "id": "edit-name",
                    "data": f"xn:{key}",
                    "message": {"message_id": 42, "chat": {"id": -5444550733}},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        renamed = visitors.handle_telegram_update(
            self.users,
            {
                "message": {
                    "message_id": 100,
                    "text": "New Name",
                    "chat": {"id": -5444550733},
                    "reply_to_message": {"message_id": 77},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        self.assertEqual(renamed["display_name"], "Old Name New Name")
        self.assertEqual(renamed["comment"], "old note")
        name_prompt = [
            fields
            for method, fields in self.calls
            if method == "sendMessage" and "добавится к этому имени" in str(fields.get("text", ""))
        ]
        self.assertEqual(name_prompt[-1].get("reply_to_message_id"), 42)
        ack = [f for m, f in self.calls if m == "sendMessage" and "обновлено" in str(f.get("text", ""))]
        self.assertTrue(ack)

        # Rewrite comment
        visitors.handle_telegram_update(
            self.users,
            {
                "callback_query": {
                    "id": "edit-comment",
                    "data": f"xc:{key}",
                    "message": {"message_id": 42, "chat": {"id": -5444550733}},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        noted = visitors.handle_telegram_update(
            self.users,
            {
                "message": {
                    "message_id": 101,
                    "text": "new note",
                    "chat": {"id": -5444550733},
                    "reply_to_message": {"message_id": 77},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
        )
        self.assertEqual(noted["display_name"], "Old Name New Name")
        self.assertEqual(noted["comment"], "old note\nnew note")

    def test_review_keyboard_same_different_and_next(self) -> None:
        kb = visitors._review_keyboard("pair-1", has_next=False)
        row = kb["inline_keyboard"][0]
        self.assertEqual(row[0]["callback_data"], "r:yes:pair-1")
        self.assertEqual(row[1]["callback_data"], "r:no:pair-1")
        self.assertEqual(len(kb["inline_keyboard"]), 1)
        kb2 = visitors._review_keyboard("pair-1", has_next=True)
        self.assertEqual(kb2["inline_keyboard"][1][0]["callback_data"], "r:next:pair-1")

    def test_review_keyboard_long_pair_id_fits_telegram_limit(self) -> None:
        pair_id = (
            "akula-jubanovyh_aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa_bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        )
        kb = visitors._review_keyboard(pair_id, has_next=True)
        for row in kb["inline_keyboard"]:
            for btn in row:
                self.assertLessEqual(len(btn["callback_data"].encode()), 64)

    def test_review_callback_with_long_pair_id_token_resolves(self) -> None:
        a = self._with_face(self.users.upsert("ng7hills", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"))
        b = self._with_face(self.users.upsert("ng7hills", "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"))
        c = self._with_face(self.users.upsert("ng7hills", "cccccccc-cccc-cccc-cccc-cccccccccccc"))
        d = self._with_face(self.users.upsert("ng7hills", "dddddddd-dddd-dddd-dddd-dddddddddddd"))
        p1 = self.users.enqueue_review_pair("ng7hills", a["user_id"], b["user_id"], 0.70)
        p2 = self.users.enqueue_review_pair("ng7hills", c["user_id"], d["user_id"], 0.65)
        assert p1 and p2
        token = visitors._pair_ref(p1["pair_id"])
        self.assertNotEqual(token, p1["pair_id"])
        self.assertEqual(visitors._resolve_pair_ref(self.users, "ng7hills", token), p1["pair_id"])
        self.calls.clear()
        orig_collage = visitors._pair_collage
        visitors._pair_collage = lambda *_a, **_k: None  # type: ignore[assignment]
        try:
            result = visitors.handle_telegram_update(
                self.users,
                {
                    "callback_query": {
                        "id": "cb-tok",
                        "data": f"r:no:{token}",
                        "message": {"message_id": 30, "chat": {"id": -5444550733}},
                    }
                },
                venue_id="ng7hills",
                bot_token="tok",
                vectors=object(),
                tenants=self.tenants,
                collection_name="sjtv_ng7hills_face",
            )
        finally:
            visitors._pair_collage = orig_collage
        self.assertTrue(result.get("ok"))
        self.assertEqual(self.users.get_review_pair(p1["pair_id"])["status"], "rejected")

    def test_dubli_shows_one_comparison_not_visitor_cards(self) -> None:
        a = self._with_face(self.users.upsert("ng7hills", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"))
        b = self._with_face(self.users.upsert("ng7hills", "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"))
        c = self._with_face(self.users.upsert("ng7hills", "cccccccc-cccc-cccc-cccc-cccccccccccc"))
        d = self._with_face(self.users.upsert("ng7hills", "dddddddd-dddd-dddd-dddd-dddddddddddd"))
        self.users.enqueue_review_pair("ng7hills", a["user_id"], b["user_id"], 0.68)
        self.users.enqueue_review_pair("ng7hills", c["user_id"], d["user_id"], 0.66)
        self.calls.clear()

        orig_collage = visitors._pair_collage
        visitors._pair_collage = lambda *_a, **_k: None  # type: ignore[assignment]
        try:
            result = visitors.handle_telegram_update(
                self.users,
                {"message": {"text": "🔎 Дубли", "chat": {"id": -5444550733}}},
                venue_id="ng7hills",
                bot_token="tok",
                vectors=object(),
                tenants=self.tenants,
                collection_name="sjtv_ng7hills_face",
            )
        finally:
            visitors._pair_collage = orig_collage

        self.assertEqual(result.get("pending_count"), 2)
        texts = [str((f or {}).get("text") or (f or {}).get("caption") or "") for _, f in self.calls]
        # Instant pop of prepared pair — no live scan ack.
        self.assertFalse(any("Ищу" in t or "Перескан" in t for t in texts))
        self.assertTrue(any("Дубль?" in t for t in texts))
        self.assertEqual(sum(1 for t in texts if "Дубль?" in t), 1)
        for _, fields in self.calls:
            markup = fields.get("reply_markup") or {}
            for row in markup.get("inline_keyboard") or []:
                for btn in row:
                    self.assertNotIn("Имя", btn.get("text", ""))
                    self.assertNotIn("Коммент", btn.get("text", ""))
                    self.assertNotEqual(btn.get("text"), "Сотрудник")

    def test_dubli_empty_queue_mentions_night_scan(self) -> None:
        self.tenants.set_last_duplicate_scan_at("ng7hills", 1_700_000_000)
        self.calls.clear()
        result = visitors.handle_telegram_update(
            self.users,
            {"message": {"text": "🔎 Дубли", "chat": {"id": -5444550733}}},
            venue_id="ng7hills",
            bot_token="tok",
            vectors=object(),
            tenants=self.tenants,
            collection_name="sjtv_ng7hills_face",
        )
        self.assertEqual(result.get("pending_count"), 0)
        texts = [str((f or {}).get("text") or "") for _, f in self.calls]
        self.assertTrue(any("Очередь пуста" in t and "06:00" in t for t in texts))
        self.assertTrue(any("Последний скан" in t for t in texts))

    def test_dubli_fifo_oldest_pending_first(self) -> None:
        a = self._with_face(self.users.upsert("ng7hills", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"))
        b = self._with_face(self.users.upsert("ng7hills", "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"))
        c = self._with_face(self.users.upsert("ng7hills", "cccccccc-cccc-cccc-cccc-cccccccccccc"))
        d = self._with_face(self.users.upsert("ng7hills", "dddddddd-dddd-dddd-dddd-dddddddddddd"))
        # Lower score enqueued first → FIFO should still show it first (not score order).
        older = self.users.enqueue_review_pair("ng7hills", a["user_id"], b["user_id"], 0.61)
        import sqlite3
        import time as _time

        con = sqlite3.connect(self.users.sqlite_path)
        con.execute(
            "UPDATE review_pairs SET created_at=? WHERE pair_id=?",
            (_time.time() - 100, older["pair_id"]),
        )
        con.commit()
        con.close()
        newer = self.users.enqueue_review_pair("ng7hills", c["user_id"], d["user_id"], 0.71)
        assert older and newer
        self.calls.clear()
        orig_collage = visitors._pair_collage
        visitors._pair_collage = lambda *_a, **_k: None  # type: ignore[assignment]
        try:
            result = visitors.handle_telegram_update(
                self.users,
                {"message": {"text": "🔎 Дубли", "chat": {"id": -5444550733}}},
                venue_id="ng7hills",
                bot_token="tok",
                vectors=object(),
                tenants=self.tenants,
                collection_name="sjtv_ng7hills_face",
            )
        finally:
            visitors._pair_collage = orig_collage
        self.assertEqual((result.get("shown") or {}).get("pair_id"), older["pair_id"])

    def test_review_reject_then_auto_shows_next(self) -> None:
        a = self._with_face(self.users.upsert("ng7hills", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"))
        b = self._with_face(self.users.upsert("ng7hills", "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"))
        c = self._with_face(self.users.upsert("ng7hills", "cccccccc-cccc-cccc-cccc-cccccccccccc"))
        d = self._with_face(self.users.upsert("ng7hills", "dddddddd-dddd-dddd-dddd-dddddddddddd"))
        p1 = self.users.enqueue_review_pair("ng7hills", a["user_id"], b["user_id"], 0.70)
        p2 = self.users.enqueue_review_pair("ng7hills", c["user_id"], d["user_id"], 0.65)
        assert p1 and p2
        self.calls.clear()
        orig_collage = visitors._pair_collage
        visitors._pair_collage = lambda *_a, **_k: None  # type: ignore[assignment]
        try:
            result = visitors.handle_telegram_update(
                self.users,
                {
                    "callback_query": {
                        "id": "cb-r1",
                        "data": f"r:no:{p1['pair_id']}",
                        "message": {"message_id": 20, "chat": {"id": -5444550733}},
                    }
                },
                venue_id="ng7hills",
                bot_token="tok",
                vectors=object(),
                tenants=self.tenants,
                collection_name="sjtv_ng7hills_face",
            )
        finally:
            visitors._pair_collage = orig_collage

        self.assertTrue(result.get("ok"))
        self.assertEqual(self.users.get_review_pair(p1["pair_id"])["status"], "rejected")
        texts = [str((f or {}).get("text") or (f or {}).get("caption") or "") for _, f in self.calls]
        self.assertTrue(any("Отмечено как разные" in t for t in texts))
        self.assertTrue(any("Дубль?" in t for t in texts))
        self.assertEqual(result.get("next", {}).get("pending_count"), 1)
        self.assertEqual((result.get("next") or {}).get("shown", {}).get("pair_id"), p2["pair_id"])

    def test_review_next_and_empty_queue(self) -> None:
        a = self._with_face(self.users.upsert("ng7hills", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"))
        b = self._with_face(self.users.upsert("ng7hills", "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"))
        c = self._with_face(self.users.upsert("ng7hills", "cccccccc-cccc-cccc-cccc-cccccccccccc"))
        d = self._with_face(self.users.upsert("ng7hills", "dddddddd-dddd-dddd-dddd-dddddddddddd"))
        p1 = self.users.enqueue_review_pair("ng7hills", a["user_id"], b["user_id"], 0.70)
        p2 = self.users.enqueue_review_pair("ng7hills", c["user_id"], d["user_id"], 0.65)
        assert p1 and p2
        self.calls.clear()
        orig_collage = visitors._pair_collage
        visitors._pair_collage = lambda *_a, **_k: None  # type: ignore[assignment]
        try:
            nxt = visitors.handle_telegram_update(
                self.users,
                {
                    "callback_query": {
                        "id": "cb-next",
                        "data": f"r:next:{p1['pair_id']}",
                        "message": {"message_id": 21, "chat": {"id": -5444550733}},
                    }
                },
                venue_id="ng7hills",
                bot_token="tok",
                vectors=object(),
                tenants=self.tenants,
                collection_name="sjtv_ng7hills_face",
            )
            self.assertEqual(nxt.get("pending_count"), 2)
            self.assertEqual((nxt.get("shown") or {}).get("pair_id"), p2["pair_id"])

            # Reject last remaining via resolve + empty
            self.users.set_review_status(p1["pair_id"], "rejected")
            self.calls.clear()
            done = visitors.handle_telegram_update(
                self.users,
                {
                    "callback_query": {
                        "id": "cb-r2",
                        "data": f"r:no:{p2['pair_id']}",
                        "message": {"message_id": 22, "chat": {"id": -5444550733}},
                    }
                },
                venue_id="ng7hills",
                bot_token="tok",
                vectors=object(),
                tenants=self.tenants,
                collection_name="sjtv_ng7hills_face",
            )
        finally:
            visitors._pair_collage = orig_collage

        self.assertTrue(done.get("ok"))
        texts = [str((f or {}).get("text") or "") for _, f in self.calls]
        self.assertTrue(any("Очередь пуста" in t for t in texts))
        self.assertEqual(done.get("next", {}).get("pending_count"), 0)

    def test_dubli_skips_pairs_without_last_face(self) -> None:
        a = self.users.upsert("ng7hills", "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
        b = self.users.upsert("ng7hills", "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
        c = self._with_face(self.users.upsert("ng7hills", "cccccccc-cccc-cccc-cccc-cccccccccccc"))
        d = self._with_face(self.users.upsert("ng7hills", "dddddddd-dddd-dddd-dddd-dddddddddddd"))
        faceless = self.users.enqueue_review_pair("ng7hills", a["user_id"], b["user_id"], 0.69)
        good = self.users.enqueue_review_pair("ng7hills", c["user_id"], d["user_id"], 0.66)
        assert faceless and good
        self.calls.clear()
        orig_collage = visitors._pair_collage
        visitors._pair_collage = lambda *_a, **_k: None  # type: ignore[assignment]
        try:
            result = visitors.handle_telegram_update(
                self.users,
                {"message": {"text": "🔎 Дубли", "chat": {"id": -5444550733}}},
                venue_id="ng7hills",
                bot_token="tok",
                vectors=object(),
                tenants=self.tenants,
                collection_name="sjtv_ng7hills_face",
            )
        finally:
            visitors._pair_collage = orig_collage
        self.assertEqual(self.users.get_review_pair(faceless["pair_id"])["status"], "skipped")
        self.assertEqual((result.get("shown") or {}).get("pair_id"), good["pair_id"])
        self.assertEqual(result.get("skipped_no_face"), 1)

    def test_alert_text_aliases_set_employee_alert_mode(self) -> None:
        self.assertIsNone(visitors._alert_mode_from_text("random"))
        self.assertEqual(visitors._alert_mode_from_text("сотрудники off"), "guests")
        self.assertEqual(visitors._alert_mode_from_text("Только посетители"), "guests")
        self.assertEqual(visitors._alert_mode_from_text("выкл"), "off")
        self.assertEqual(visitors._alert_mode_from_text("сотрудники on"), "all")

        self.calls.clear()
        result = visitors.handle_telegram_update(
            self.users,
            {"message": {"text": "сотрудники off", "chat": {"id": -5444550733}}},
            venue_id="ng7hills",
            bot_token="tok",
            tenants=self.tenants,
        )
        self.assertEqual(result.get("employee_alert_mode"), "guests")
        venue = self.tenants.get_venue("ng7hills") or {}
        self.assertEqual(venue.get("employee_alert_mode"), "guests")
        texts = [str((f or {}).get("text") or "") for _, f in self.calls]
        self.assertTrue(any("Только посетители" in t for t in texts))

        # Reply prompts must not be stolen by short aliases like «выкл».
        self.calls.clear()
        ignored = visitors.handle_telegram_update(
            self.users,
            {
                "message": {
                    "text": "выкл",
                    "chat": {"id": -5444550733},
                    "reply_to_message": {"message_id": 77},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
            tenants=self.tenants,
        )
        self.assertTrue(ignored.get("ignored"))
        self.assertEqual((self.tenants.get_venue("ng7hills") or {}).get("employee_alert_mode"), "guests")

    def test_alerts_menu_mentions_buttons_and_text(self) -> None:
        self.calls.clear()
        result = visitors.handle_telegram_update(
            self.users,
            {"message": {"text": "👤 Алерты", "chat": {"id": -5444550733}}},
            venue_id="ng7hills",
            bot_token="tok",
            tenants=self.tenants,
        )
        self.assertTrue(result.get("ok"))
        texts = [str((f or {}).get("text") or "") for _, f in self.calls]
        self.assertTrue(any("Первый приход" in t and "06:00" in t for t in texts))
        markups = [(f or {}).get("reply_markup") for _, f in self.calls]
        inline = next((m for m in markups if isinstance(m, dict) and m.get("inline_keyboard")), None)
        assert inline is not None
        rows = inline["inline_keyboard"]
        self.assertEqual(len(rows), 2)
        callbacks = [btn["callback_data"] for row in rows for btn in row]
        self.assertEqual(callbacks, ["a:all", "a:guests", "a:off", "af:1"])
        # Default mode «Все» shows a checkmark on that button.
        self.assertTrue(rows[0][0]["text"].startswith("✅"))
        self.assertFalse(rows[1][0]["text"].startswith("✅"))

    def test_first_checkin_toggle_callback(self) -> None:
        self.calls.clear()
        result = visitors.handle_telegram_update(
            self.users,
            {
                "callback_query": {
                    "id": "q1",
                    "data": "af:1",
                    "message": {"message_id": 99, "chat": {"id": -5444550733}},
                }
            },
            venue_id="ng7hills",
            bot_token="tok",
            tenants=self.tenants,
        )
        self.assertTrue(result.get("employee_first_checkin"))
        venue = self.tenants.get_venue("ng7hills") or {}
        self.assertTrue(venue.get("employee_first_checkin"))
        methods = [m for m, _ in self.calls]
        self.assertIn("editMessageText", methods)
        # Toggled on → button now shows check and af:0 to turn off.
        markups = [(f or {}).get("reply_markup") for _, f in self.calls]
        inline = next((m for m in markups if isinstance(m, dict) and m.get("inline_keyboard")), None)
        assert inline is not None
        first_btn = inline["inline_keyboard"][1][0]
        self.assertTrue(first_btn["text"].startswith("✅"))
        self.assertEqual(first_btn["callback_data"], "af:0")

    def test_workday_window_starts_at_6am(self) -> None:
        zone = visitors.visitor_zone()
        before = datetime(2026, 11, 5, 5, 59, tzinfo=zone)
        after = datetime(2026, 11, 5, 6, 0, tzinfo=zone)
        win_before = visitors.employee_workday_window_start(before)
        win_after = visitors.employee_workday_window_start(after)
        self.assertEqual(
            datetime.fromtimestamp(win_before, tz=zone).strftime("%Y-%m-%d %H:%M"),
            "2026-11-04 06:00",
        )
        self.assertEqual(
            datetime.fromtimestamp(win_after, tz=zone).strftime("%Y-%m-%d %H:%M"),
            "2026-11-05 06:00",
        )


if __name__ == "__main__":
    unittest.main()
