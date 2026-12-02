"""Patch Admin guest_arrival_runtime for Vision low-quality alerts (text + photo).

Apply on fast-api-backend (host + docker api/worker):
  sudo python3 /tmp/admin_guest_text_alert.py /opt/hostai/backend/src/services/guest_arrival_runtime.py
  sudo python3 /tmp/admin_guest_text_alert.py /opt/hostai/backend/src/services/tasks.py --tasks
"""

from __future__ import annotations

import argparse
import pathlib

RUNTIME_MARKER = "sjtv_low_quality text alert support"
PHOTO_MARKER = "sjtv_low_quality photo alert support"
TASKS_MARKER = "sjtv_low_quality text alert support"

_DELIVER_TEXT_ONLY = '''    def _deliver_text_alert(self, event: dict[str, object]) -> int:
        """Send plain text to open-shift staff via the venue Telegram bot.

        Used by sj-test-vision quality rejects (`Посетитель [низкое качество]`).
        sjtv_low_quality text alert support
        """
        if int(event.get("version") or 0) != 1:
            raise ValueError("unsupported guest text alert event")
        body = str(event.get("text") or "").strip()
        if not body:
            raise ValueError("guest text alert is missing text")
        arrived_raw = str(event.get("arrived_at") or "").strip()
        if not arrived_raw:
            raise ValueError("guest text alert is missing arrived_at")
        arrived_at = datetime.fromisoformat(arrived_raw.replace("Z", "+00:00"))
        if arrived_at.tzinfo is None:
            arrived_at = arrived_at.replace(tzinfo=UTC)
        send_message = getattr(self._telegram, "send_message", None)
        if send_message is None:
            raise RuntimeError("telegram text alerts require send_message")
        sent = 0
        with self._session_factory() as session:
            venue = session.scalar(select(Venue).where(Venue.slug == self._venue_slug))
            if venue is None:
                return 0
            recipients = _checked_in_recipients(
                session,
                venue,
                arrived_at,
                test_source=bool(event.get("is_test_source")),
            )
            empty_markup: dict[str, object] = {"inline_keyboard": []}
            for _employee, identity in recipients:
                send_message(
                    chat_id=int(identity.chat_id),
                    text=body[:4096],
                    reply_markup=empty_markup,
                )
                sent += 1
        return sent
'''

_DELIVER_WITH_PHOTO = '''    def _deliver_text_alert(self, event: dict[str, object]) -> int:
        """Send low-quality alert to open-shift staff (photo when photo_url set).

        Used by sj-test-vision quality rejects (`Посетитель [низкое качество]`).
        sjtv_low_quality text alert support
        sjtv_low_quality photo alert support
        """
        if int(event.get("version") or 0) != 1:
            raise ValueError("unsupported guest text alert event")
        body = str(event.get("text") or "").strip()
        if not body:
            raise ValueError("guest text alert is missing text")
        arrived_raw = str(event.get("arrived_at") or "").strip()
        if not arrived_raw:
            raise ValueError("guest text alert is missing arrived_at")
        arrived_at = datetime.fromisoformat(arrived_raw.replace("Z", "+00:00"))
        if arrived_at.tzinfo is None:
            arrived_at = arrived_at.replace(tzinfo=UTC)
        photo_url = str(event.get("photo_url") or "").strip()
        photo: bytes | None = None
        if photo_url:
            try:
                photo = self._photos.read(photo_url)
            except Exception as error:  # noqa: BLE001 - fall back to text
                photo = None
                from services.errors import record_telegram_failure

                with self._session_factory() as session:
                    venue = session.scalar(
                        select(Venue).where(Venue.slug == self._venue_slug)
                    )
                    if venue is not None:
                        record_telegram_failure(
                            session, venue_id=venue.id, error=error
                        )
                        session.commit()
        send_message = getattr(self._telegram, "send_message", None)
        if photo is None and send_message is None:
            raise RuntimeError("telegram text alerts require send_message")
        sent = 0
        with self._session_factory() as session:
            venue = session.scalar(select(Venue).where(Venue.slug == self._venue_slug))
            if venue is None:
                return 0
            recipients = _checked_in_recipients(
                session,
                venue,
                arrived_at,
                test_source=bool(event.get("is_test_source")),
            )
            empty_markup: dict[str, object] = {"inline_keyboard": []}
            for _employee, identity in recipients:
                chat_id = int(identity.chat_id)
                if photo is not None:
                    self._telegram.send_photo(
                        chat_id=chat_id,
                        photo=photo,
                        caption=body[:1024],
                        reply_markup=empty_markup,
                    )
                else:
                    assert send_message is not None
                    send_message(
                        chat_id=chat_id,
                        text=body[:4096],
                        reply_markup=empty_markup,
                    )
                sent += 1
        return sent
'''


def patch_runtime(path: pathlib.Path) -> None:
    text = path.read_text(encoding="utf-8")
    if PHOTO_MARKER in text:
        print(f"already patched (photo): {path}")
        return

    old_proto = (
        "class PhotoTelegram(Protocol):\n"
        "    def send_photo(\n"
        "        self,\n"
        "        *,\n"
        "        chat_id: int,\n"
        "        photo: bytes,\n"
        "        caption: str,\n"
        "        reply_markup: dict[str, object] | None = None,\n"
        "    ) -> object: ...\n"
    )
    new_proto = (
        "class PhotoTelegram(Protocol):\n"
        "    def send_photo(\n"
        "        self,\n"
        "        *,\n"
        "        chat_id: int,\n"
        "        photo: bytes,\n"
        "        caption: str,\n"
        "        reply_markup: dict[str, object] | None = None,\n"
        "    ) -> object: ...\n"
        "\n"
        "    def send_message(\n"
        "        self,\n"
        "        *,\n"
        "        chat_id: int,\n"
        "        text: str,\n"
        "        reply_markup: dict[str, object],\n"
        "        parse_mode: str = \"\",\n"
        "    ) -> object: ...\n"
    )
    if "def send_message(" not in text.split("class PhotoTelegram", 1)[-1].split(
        "class GuestArrivalRuntime", 1
    )[0]:
        if old_proto not in text:
            raise SystemExit("PhotoTelegram protocol block not found")
        text = text.replace(old_proto, new_proto, 1)

    old_accept = (
        "    def accept_event(self, event: dict[str, object]) -> int:\n"
        "        if str(event.get(\"place_id\") or \"\") != self._venue_slug:\n"
        "            raise ValueError(\"guest arrival place_id does not match venue\")\n"
        "        arrival_id = self._persist(event)\n"
        "        if arrival_id > 0:\n"
        "            self.flush_pending(arrival_id=arrival_id)\n"
        "        return arrival_id\n"
    )
    new_accept_prefix = (
        "    def accept_event(self, event: dict[str, object]) -> int:\n"
        "        if str(event.get(\"place_id\") or \"\") != self._venue_slug:\n"
        "            raise ValueError(\"guest arrival place_id does not match venue\")\n"
        "        # Vision cutover low-quality text (no photo / no GuestArrival row).\n"
        "        if str(event.get(\"kind\") or \"\") == \"guest_text_alert\":\n"
        "            return self._deliver_text_alert(event)\n"
        "        arrival_id = self._persist(event)\n"
        "        if arrival_id > 0:\n"
        "            self.flush_pending(arrival_id=arrival_id)\n"
        "        return arrival_id\n"
    )

    if RUNTIME_MARKER in text and _DELIVER_TEXT_ONLY in text:
        text = text.replace(_DELIVER_TEXT_ONLY, _DELIVER_WITH_PHOTO, 1)
        path.write_text(text, encoding="utf-8")
        print(f"upgraded runtime to photo alerts: {path}")
        return

    if RUNTIME_MARKER in text and PHOTO_MARKER not in text:
        # Already has custom _deliver_text_alert; replace method body marker-to-next-def.
        start = text.find("    def _deliver_text_alert(")
        if start < 0:
            raise SystemExit("_deliver_text_alert not found for upgrade")
        rest = text[start + 1 :]
        next_def = rest.find("\n    def ")
        if next_def < 0:
            raise SystemExit("could not find end of _deliver_text_alert")
        end = start + 1 + next_def
        text = text[:start] + _DELIVER_WITH_PHOTO + text[end:]
        path.write_text(text, encoding="utf-8")
        print(f"upgraded runtime to photo alerts: {path}")
        return

    if old_accept not in text:
        raise SystemExit("accept_event block not found")
    text = text.replace(old_accept, new_accept_prefix + "\n" + _DELIVER_WITH_PHOTO, 1)
    path.write_text(text, encoding="utf-8")
    print(f"patched runtime: {path}")


def patch_tasks(path: pathlib.Path) -> None:
    text = path.read_text(encoding="utf-8")
    if TASKS_MARKER in text:
        print(f"already patched: {path}")
        return
    old = (
        "class _NoTelegram:\n"
        "    \"\"\"Arrival is stored, but there is no bot to notify.\"\"\"\n"
        "\n"
        "    def send_photo(self, **_kwargs: object) -> None:\n"
        "        raise RuntimeError(\"telegram bot token is not set\")\n"
    )
    new = (
        "class _NoTelegram:\n"
        "    \"\"\"Arrival is stored, but there is no bot to notify.\"\"\"\n"
        "\n"
        "    def send_photo(self, **_kwargs: object) -> None:\n"
        "        raise RuntimeError(\"telegram bot token is not set\")\n"
        "\n"
        "    def send_message(self, **_kwargs: object) -> None:\n"
        f"        # {TASKS_MARKER}\n"
        "        raise RuntimeError(\"telegram bot token is not set\")\n"
    )
    if old not in text:
        raise SystemExit("_NoTelegram block not found")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"patched tasks: {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--tasks", action="store_true")
    args = parser.parse_args()
    path = pathlib.Path(args.path)
    if args.tasks:
        patch_tasks(path)
    else:
        patch_runtime(path)


if __name__ == "__main__":
    main()
