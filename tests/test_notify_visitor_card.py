"""Retail visitor-card Telegram fan-out: URL primary; no text dupe after timeout."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from app.notify import send_visitor_card


class NotifyVisitorCardTests(unittest.TestCase):
    def test_prefers_photo_url_over_multipart(self) -> None:
        with (
            patch("app.notify._send_photo_via_url") as via_url,
            patch("app.notify._send_photo_multipart") as multipart,
            patch("app.notify.telegram_api") as api,
            patch("app.notify.compress_telegram_jpeg", side_effect=lambda b: b),
        ):
            via_url.return_value = {"ok": True, "result": {"message_id": 1}}
            out = send_visitor_card(
                image_bytes=b"jpeg-bytes",
                caption="hello",
                reply_markup={"inline_keyboard": []},
                chat_id="-1001",
                bot_token="123:abc",
                photo_url="https://example.test/v1/telegram/media/tok.jpg",
            )
        self.assertTrue(out.get("ok"))
        self.assertEqual(out.get("via"), "url")
        via_url.assert_called_once()
        multipart.assert_not_called()
        api.assert_not_called()

    def test_skips_text_when_photo_hard_fails_but_frame_exists(self) -> None:
        with (
            patch(
                "app.notify._send_photo_via_url",
                return_value={
                    "ok": False,
                    "error": '{"ok":false,"error_code":400,"description":"Bad Request: failed to get HTTP URL content"}',
                },
            ),
            patch(
                "app.notify._send_photo_multipart",
                side_effect=RuntimeError("telegram HTTP 500"),
            ),
            patch("app.notify.telegram_api") as api,
            patch("app.notify.compress_telegram_jpeg", side_effect=lambda b: b),
        ):
            out = send_visitor_card(
                image_bytes=b"jpeg-bytes",
                caption="hello",
                reply_markup={"inline_keyboard": [[{"text": "➕ Имя", "callback_data": "n:abc"}]]},
                chat_id="-1001",
                bot_token="123:abc",
                photo_url="https://example.test/x.jpg",
            )
        self.assertFalse(out.get("ok"))
        self.assertEqual(out.get("via"), "photo_failed_no_text")
        self.assertTrue(out.get("photo_failed"))
        api.assert_not_called()

    def test_text_fallback_only_when_no_frame(self) -> None:
        with patch("app.notify.telegram_api") as api:
            api.return_value = {"ok": True, "result": {"message_id": 2}}
            out = send_visitor_card(
                image_bytes=b"",
                caption="hello",
                reply_markup={"inline_keyboard": []},
                chat_id="-1001",
                bot_token="123:abc",
            )
        self.assertTrue(out.get("ok"))
        self.assertEqual(out.get("via"), "text_fallback")
        api.assert_called_once()

    def test_url_timeout_skips_text_to_avoid_duplicate(self) -> None:
        with (
            patch(
                "app.notify._send_photo_via_url",
                return_value={"ok": False, "error": "The read operation timed out"},
            ),
            patch("app.notify._send_photo_multipart") as multipart,
            patch("app.notify.telegram_api") as api,
            patch("app.notify.compress_telegram_jpeg", side_effect=lambda b: b),
        ):
            out = send_visitor_card(
                image_bytes=b"jpeg-bytes",
                caption="🔑 ab12cd34 / 18.11",
                reply_markup={"inline_keyboard": []},
                chat_id="-1001",
                bot_token="123:abc",
                photo_url="https://example.test/x.jpg",
            )
        self.assertTrue(out.get("ok"))
        self.assertEqual(out.get("via"), "url_timeout_assumed_delivered")
        self.assertTrue(out.get("uncertain"))
        self.assertFalse(out.get("photo_failed"))
        multipart.assert_not_called()
        api.assert_not_called()

    def test_tries_backup_photo_url_before_multipart(self) -> None:
        with (
            patch("app.notify._send_photo_via_url") as via_url,
            patch("app.notify._send_photo_multipart") as multipart,
            patch("app.notify.telegram_api") as api,
            patch("app.notify.compress_telegram_jpeg", side_effect=lambda b: b),
        ):
            via_url.side_effect = [
                {
                    "ok": False,
                    "error": '{"ok":false,"description":"Bad Request: failed to get HTTP URL content"}',
                },
                {"ok": True, "result": {"message_id": 3}},
            ]
            out = send_visitor_card(
                image_bytes=b"jpeg-bytes",
                caption="hello",
                reply_markup={"inline_keyboard": []},
                chat_id="-1001",
                bot_token="123:abc",
                photo_urls=[
                    "https://hostai.kz/v1/telegram/media/tok.jpg",
                    "https://run.example/v1/telegram/media/tok.jpg",
                ],
            )
        self.assertTrue(out.get("ok"))
        self.assertEqual(out.get("via"), "url")
        self.assertEqual(via_url.call_count, 2)
        multipart.assert_not_called()
        api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
