"""Entrance visitor cards + venue manager Telegram menu."""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from . import identity
from .notify import telegram_api
from .tenants import short_key as make_short_key

LOG = logging.getLogger("sj-test-vision.visitors")


def visitor_zone() -> ZoneInfo:
    return ZoneInfo(os.getenv("VISITOR_TZ", "Asia/Almaty"))


def visitor_caption(user: dict[str, Any], when: datetime | None = None) -> str:
    moment = when or datetime.now(visitor_zone())
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=visitor_zone())
    else:
        moment = moment.astimezone(visitor_zone())
    lines: list[str] = []
    name = str(user.get("display_name") or "").strip()
    note = str(user.get("comment") or "").strip()
    role = str(user.get("role") or "visitor")
    if name:
        prefix = "👷" if role == "employee" else "👤"
        lines.append(f"{prefix} {name}")
    key = str(user.get("short_key") or make_short_key(str(user.get("user_id") or "")))
    lines.append(f"🔑 {key} / {moment.strftime('%d.%m')}")
    if note:
        lines.append(f"💬 {note}")
    return "\n".join(lines)[:1024]


def visitor_keyboard(user: dict[str, Any]) -> dict[str, Any]:
    """Inline actions on a visitor card.

    First sighting (no name/comment yet): add Имя / Коммент / Сотрудник.
    After any profile text exists: Изменить adds to that text instead of add-only.
    """
    key = str(user.get("short_key") or make_short_key(str(user.get("user_id") or "")))
    name = str(user.get("display_name") or "").strip()
    note = str(user.get("comment") or "").strip()
    role = str(user.get("role") or "visitor")
    has_info = bool(name or note)
    row: list[dict[str, str]] = []
    if has_info:
        row.append({"text": "✏️ Изменить", "callback_data": f"x:{key}"})
    else:
        row.append({"text": "➕ Имя", "callback_data": f"n:{key}"})
        row.append({"text": "💬 Коммент", "callback_data": f"c:{key}"})
    if role != "employee":
        row.append({"text": "Сотрудник", "callback_data": f"e:{key}"})
    return {"inline_keyboard": [row]}


def visitor_edit_keyboard(user: dict[str, Any]) -> dict[str, Any]:
    """One-tap field picker after «Изменить» — stays on the same card."""
    key = str(user.get("short_key") or make_short_key(str(user.get("user_id") or "")))
    return {
        "inline_keyboard": [
            [
                {"text": "👤 Имя", "callback_data": f"xn:{key}"},
                {"text": "💬 Коммент", "callback_data": f"xc:{key}"},
            ],
            [{"text": "← Назад", "callback_data": f"xb:{key}"}],
        ]
    }


def empty_review_queue_text(tenants: Any | None, venue_id: str) -> str:
    """Ack when no prepared pairs — nightly job fills the queue at 06:00 Asia/Almaty."""
    base = "Очередь пуста — ночной скан в 06:00"
    if tenants is None:
        return base
    try:
        venue = tenants.get_venue(venue_id) or {}
    except Exception:
        venue = {}
    raw = venue.get("last_duplicate_scan_at")
    if raw is None:
        return base
    try:
        when = datetime.fromtimestamp(float(raw), tz=visitor_zone())
    except (TypeError, ValueError, OSError):
        return base
    return f"{base}\nПоследний скан: {when.strftime('%d.%m %H:%M')}"


def manager_keyboard() -> dict[str, Any]:
    return {
        "keyboard": [
            [{"text": "📊 Сводка"}, {"text": "🔎 Дубли"}],
            [{"text": "🔗 Объединить"}, {"text": "✂️ Разделить"}],
            [{"text": "👤 Алерты"}, {"text": "📋 Меню"}],
        ],
        "resize_keyboard": True,
    }


def handle_telegram_update(
    users: Any,
    update: dict[str, Any],
    *,
    venue_id: str,
    bot_token: str,
    vectors: Any | None = None,
    tenants: Any | None = None,
    collection_name: str | None = None,
) -> dict[str, Any]:
    venue = tenants.get_venue(venue_id) if tenants is not None else None
    expected_chat = str((venue or {}).get("telegram_chat_id") or "").strip()
    if isinstance(update.get("callback_query"), dict):
        return _on_callback(
            users,
            update["callback_query"],
            venue_id=venue_id,
            bot_token=bot_token,
            vectors=vectors,
            tenants=tenants,
            collection_name=collection_name,
            expected_chat=expected_chat,
        )
    message = update.get("message")
    if isinstance(message, dict) and str(message.get("text") or "").strip():
        return _on_text(
            users,
            message,
            venue_id=venue_id,
            bot_token=bot_token,
            vectors=vectors,
            tenants=tenants,
            collection_name=collection_name,
            expected_chat=expected_chat,
        )
    return {"ok": True, "ignored": True}


def _chat_allowed(chat_id: str, expected_chat: str) -> bool:
    if not expected_chat:
        return True
    return str(chat_id) == str(expected_chat)


def _on_callback(
    users: Any,
    query: dict[str, Any],
    *,
    venue_id: str,
    bot_token: str,
    vectors: Any | None,
    tenants: Any | None,
    collection_name: str | None,
    expected_chat: str,
) -> dict[str, Any]:
    data = str(query.get("data") or "")
    query_id = str(query.get("id") or "")
    message = query.get("message") if isinstance(query.get("message"), dict) else {}
    chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
    chat_id = str(chat.get("id") or "")
    card_message_id = message.get("message_id")
    if not _chat_allowed(chat_id, expected_chat):
        telegram_api(
            "answerCallbackQuery",
            {"callback_query_id": query_id, "text": "Нет доступа"},
            bot_token=bot_token,
        )
        return {"ok": False, "error": "chat_forbidden"}

    # Manager review / split / alerts
    if data.startswith("r:") and vectors is not None and collection_name:
        telegram_api("answerCallbackQuery", {"callback_query_id": query_id}, bot_token=bot_token)
        parts = data.split(":")
        action = parts[1] if len(parts) >= 2 else ""
        # r:next or r:next:current_pair_id — show next pending comparison (no resolve)
        if action == "next":
            after = ":".join(parts[2:]) if len(parts) >= 3 else None
            if after:
                after = _resolve_pair_ref(users, venue_id, after)
            return _show_next_review_pair(
                users,
                venue_id=venue_id,
                chat_id=chat_id,
                bot_token=bot_token,
                after_pair_id=after or None,
                empty_text=empty_review_queue_text(tenants, venue_id),
            )
        # r:yes:pair_id or r:no:pair_id — resolve, confirm, auto-advance
        if action in {"yes", "no"} and len(parts) >= 3:
            same = action == "yes"
            pair_id = _resolve_pair_ref(users, venue_id, ":".join(parts[2:]))
            result = identity.resolve_review(
                users,
                vectors,
                venue_id=venue_id,
                collection=collection_name,
                pair_id=pair_id,
                same=same,
                actor=chat_id,
            )
            if result.get("ok") and same:
                text = f"Объединено → 🔑 {(result.get('survivor') or {}).get('short_key')}"
            elif result.get("ok"):
                text = "Отмечено как разные"
            else:
                text = f"Ошибка: {result.get('error')}"
            telegram_api("sendMessage", {"chat_id": chat_id, "text": text}, bot_token=bot_token)
            if result.get("ok"):
                nxt = _show_next_review_pair(
                    users,
                    venue_id=venue_id,
                    chat_id=chat_id,
                    bot_token=bot_token,
                    after_pair_id=None,
                    empty_text=empty_review_queue_text(tenants, venue_id),
                )
                return {**result, "next": nxt}
            return result
    if data.startswith("s:") and vectors is not None and collection_name:
        telegram_api("answerCallbackQuery", {"callback_query_id": query_id}, bot_token=bot_token)
        # s:user_id:point_id
        parts = data.split(":", 2)
        if len(parts) == 3:
            result = identity.split_vector(
                users,
                vectors,
                venue_id=venue_id,
                collection=collection_name,
                user_id=parts[1],
                point_id=parts[2],
                actor=chat_id,
            )
            if result.get("ok"):
                user = result["user"]
                telegram_api(
                    "sendMessage",
                    {
                        "chat_id": chat_id,
                        "text": f"Новый профиль 🔑 {user.get('short_key')}",
                    },
                    bot_token=bot_token,
                )
            else:
                telegram_api(
                    "sendMessage",
                    {"chat_id": chat_id, "text": f"Разделить не удалось: {result.get('error')}"},
                    bot_token=bot_token,
                )
            return result
    if data.startswith("a:") and tenants is not None:
        mode = data[2:]
        if mode in _ALERT_MODE_LABELS:
            result = _set_employee_alert_mode(
                tenants,
                venue_id=venue_id,
                chat_id=chat_id,
                bot_token=bot_token,
                mode=mode,
                message_id=card_message_id,
            )
            telegram_api(
                "answerCallbackQuery",
                {
                    "callback_query_id": query_id,
                    "text": f"Алерты: {_ALERT_MODE_LABELS[mode]}",
                },
                bot_token=bot_token,
            )
            return result
        telegram_api("answerCallbackQuery", {"callback_query_id": query_id}, bot_token=bot_token)
    if data.startswith("af:") and tenants is not None:
        enabled = data[3:] in {"1", "true", "on"}
        result = _set_employee_first_checkin(
            tenants,
            venue_id=venue_id,
            chat_id=chat_id,
            bot_token=bot_token,
            enabled=enabled,
            message_id=card_message_id,
        )
        telegram_api(
            "answerCallbackQuery",
            {
                "callback_query_id": query_id,
                "text": "Первый приход с 06:00: вкл" if enabled else "Первый приход с 06:00: выкл",
            },
            bot_token=bot_token,
        )
        return result

    # ✏️ Изменить → swap card buttons to field picker (no extra chat noise).
    if data.startswith("x:") and len(data) > 2 and not data.startswith("xn:") and not data.startswith("xc:") and not data.startswith("xb:"):
        key = data[2:]
        user = users.find_by_short_key(venue_id, key) or users.find_user(key)
        if not user or str(user.get("venue_id")) != venue_id:
            telegram_api(
                "answerCallbackQuery",
                {"callback_query_id": query_id, "text": "Пользователь не найден"},
                bot_token=bot_token,
            )
            return {"ok": False, "error": "user_not_found"}
        telegram_api("answerCallbackQuery", {"callback_query_id": query_id}, bot_token=bot_token)
        if card_message_id is not None:
            telegram_api(
                "editMessageReplyMarkup",
                {
                    "chat_id": chat_id,
                    "message_id": int(card_message_id),
                    "reply_markup": visitor_edit_keyboard(user),
                },
                bot_token=bot_token,
            )
        return {"ok": True, "edit_menu": True, "user_id": user["user_id"]}

    if data.startswith("xb:") and len(data) > 3:
        key = data[3:]
        user = users.find_by_short_key(venue_id, key) or users.find_user(key)
        if not user or str(user.get("venue_id")) != venue_id:
            telegram_api(
                "answerCallbackQuery",
                {"callback_query_id": query_id, "text": "Пользователь не найден"},
                bot_token=bot_token,
            )
            return {"ok": False, "error": "user_not_found"}
        telegram_api("answerCallbackQuery", {"callback_query_id": query_id}, bot_token=bot_token)
        if card_message_id is not None:
            telegram_api(
                "editMessageReplyMarkup",
                {
                    "chat_id": chat_id,
                    "message_id": int(card_message_id),
                    "reply_markup": visitor_keyboard(user),
                },
                bot_token=bot_token,
            )
        return {"ok": True, "edit_back": True, "user_id": user["user_id"]}

    field = ""
    key = ""
    editing = False
    if data.startswith("xn:") and len(data) > 3:
        field, key, editing = "name", data[3:], True
    elif data.startswith("xc:") and len(data) > 3:
        field, key, editing = "comment", data[3:], True
    elif data.startswith("n:") and len(data) > 2:
        field, key = "name", data[2:]
    elif data.startswith("c:") and len(data) > 2:
        field, key = "comment", data[2:]
    elif data.startswith("e:") and len(data) > 2:
        field, key = "employee", data[2:]
    if not field or not chat_id:
        telegram_api("answerCallbackQuery", {"callback_query_id": query_id}, bot_token=bot_token)
        return {"ok": True, "ignored": True}

    user = users.find_by_short_key(venue_id, key) or users.find_user(key)
    if not user or str(user.get("venue_id")) != venue_id:
        telegram_api(
            "answerCallbackQuery",
            {"callback_query_id": query_id, "text": "Пользователь не найден"},
            bot_token=bot_token,
        )
        return {"ok": False, "error": "user_not_found"}

    telegram_api("answerCallbackQuery", {"callback_query_id": query_id}, bot_token=bot_token)
    cur_name = str(user.get("display_name") or "").strip()
    cur_note = str(user.get("comment") or "").strip()
    if field == "name":
        if editing and cur_name:
            prompt = (
                f"Сейчас:\n{cur_name}\n\n"
                "Ответьте дополнением — оно добавится к этому имени"
            )
            placeholder = "Дополнение к имени"
        else:
            prompt = "Ответьте на это сообщение именем посетителя"
            placeholder = "Имя"
    elif field == "employee":
        prompt = "Ответьте на это сообщение именем сотрудника"
        placeholder = "Имя сотрудника"
    else:
        if editing and cur_note:
            prompt = (
                f"Сейчас:\n{cur_note}\n\n"
                "Ответьте дополнением — оно добавится к этому комментарию"
            )
            placeholder = "Дополнение"
        else:
            prompt = "Ответьте на это сообщение комментарием"
            placeholder = "Комментарий"
    prompt_payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": prompt,
        "reply_markup": {
            "force_reply": True,
            "input_field_placeholder": placeholder,
            "selective": True,
        },
    }
    if card_message_id is not None:
        prompt_payload["reply_to_message_id"] = int(card_message_id)
    sent = telegram_api(
        "sendMessage",
        prompt_payload,
        bot_token=bot_token,
    )
    prompt_id = (sent.get("result") or {}).get("message_id")
    if prompt_id is not None:
        users.save_prompt(
            chat_id=chat_id,
            prompt_message_id=int(prompt_id),
            venue_id=venue_id,
            user_id=str(user["user_id"]),
            field=f"{field}-edit" if editing else field,
            card_message_id=int(card_message_id) if card_message_id is not None else None,
        )
    return {"ok": bool(sent.get("ok")), "field": field, "user_id": user["user_id"], "editing": editing}

def _append_profile_text(existing: str, addition: str, *, limit: int, separator: str) -> str:
    """A change keeps the text already on the card and adds the new part."""

    current = (existing or "").strip()
    extra = addition.strip()
    if not extra:
        return current[:limit]
    if not current:
        return extra[:limit]
    if extra == current or extra.startswith(current + separator) or extra.startswith(current + "\n"):
        return extra[:limit]
    return f"{current}{separator}{extra}"[:limit]


def _command_field(text: str) -> str | None:
    token = text.strip().split(None, 1)[0].lower()
    token = token.split("@", 1)[0]
    if token in {"/name", "/имя"}:
        return "name"
    if token in {"/comment", "/коммент"}:
        return "comment"
    if token in {"/employee", "/сотрудник"}:
        return "employee"
    return None


_ALERT_MODE_LABELS = {
    "all": "Все (посетители+сотрудники)",
    "guests": "Только посетители",
    "off": "Выкл",
}

_ALERT_MODE_BUTTONS = {
    "all": "Все",
    "guests": "Только посетители",
    "off": "Выкл",
}

_FIRST_CHECKIN_BUTTON = "Первый приход с 06:00"


def employee_workday_window_start(when: datetime | None = None) -> float:
    """Unix start of the current count day (06:00 local → next 06:00).

    Same cutoff as Admin Event flow and the Telegram сводка. See
    ``flow_stats.COUNT_DAY_START_HOUR``.
    """
    from .flow_stats import count_day_start

    zone = visitor_zone()
    ts = None
    if when is not None:
        moment = when if when.tzinfo is not None else when.replace(tzinfo=zone)
        ts = moment.astimezone(zone).timestamp()
    return count_day_start(ts, zone).timestamp()


def _normalize_alert_phrase(text: str) -> str:
    raw = text.strip().lower().replace("ё", "е")
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in raw)
    return " ".join(cleaned.split())


def _alert_mode_from_text(text: str) -> str | None:
    """Map free-text phrases to employee_alert_mode (a:all / a:guests / a:off)."""
    phrase = _normalize_alert_phrase(text)
    if not phrase:
        return None
    guests = {
        "сотрудники off",
        "сотрудники выкл",
        "только посетители",
        "алерты гости",
        "алерты посетители",
        "alerts guests",
        "employees off",
    }
    off = {
        "выкл",
        "алерты выкл",
        "алерты off",
        "alerts off",
        "off",
    }
    all_modes = {
        "сотрудники on",
        "сотрудники вкл",
        "все",
        "алерты все",
        "alerts all",
        "employees on",
    }
    if phrase in guests:
        return "guests"
    if phrase in off:
        return "off"
    if phrase in all_modes:
        return "all"
    return None


def _first_checkin_from_text(text: str) -> bool | None:
    """Optional free-text toggle for employee_first_checkin (independent of mode)."""
    phrase = _normalize_alert_phrase(text)
    if not phrase:
        return None
    on = {
        "первый приход",
        "первый приход on",
        "первый приход вкл",
        "первый приход с 06 00",
        "первый приход с 6",
        "first checkin on",
        "first check-in on",
    }
    off = {
        "первый приход off",
        "первый приход выкл",
        "first checkin off",
        "first check-in off",
    }
    if phrase in on:
        return True
    if phrase in off:
        return False
    return None


def _alerts_panel_content(venue: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    mode = str(venue.get("employee_alert_mode") or "all").lower()
    if mode not in _ALERT_MODE_LABELS:
        mode = "all"
    first = bool(venue.get("employee_first_checkin"))
    lines = [
        f"Алерты сейчас: {_ALERT_MODE_LABELS[mode]}",
        (
            f"Первый приход сотрудника с 06:00: {'вкл' if first else 'выкл'}"
            + ("" if (not first or mode == "all") else " (действует при «Все»)")
        ),
        "",
        "✅ — включено. Режим (верхний ряд) — один вариант.",
        "«Первый приход с 06:00» — отдельно: только первая фото сотрудника "
        "после 06:00, дальше тишина до следующего рабочего дня.",
    ]
    mode_row = [
        {
            "text": f"✅ {_ALERT_MODE_BUTTONS[key]}" if key == mode else _ALERT_MODE_BUTTONS[key],
            "callback_data": f"a:{key}",
        }
        for key in ("all", "guests", "off")
    ]
    first_label = f"✅ {_FIRST_CHECKIN_BUTTON}" if first else _FIRST_CHECKIN_BUTTON
    keyboard = {
        "inline_keyboard": [
            mode_row,
            [{"text": first_label, "callback_data": "af:0" if first else "af:1"}],
        ]
    }
    return "\n".join(lines), keyboard


def _publish_alerts_panel(
    *,
    chat_id: str,
    bot_token: str,
    venue: dict[str, Any],
    message_id: Any | None = None,
) -> dict[str, Any]:
    text, markup = _alerts_panel_content(venue)
    if message_id is not None:
        edited = telegram_api(
            "editMessageText",
            {
                "chat_id": chat_id,
                "message_id": int(message_id),
                "text": text,
                "reply_markup": markup,
            },
            bot_token=bot_token,
        )
        if edited.get("ok"):
            return edited
    return telegram_api(
        "sendMessage",
        {"chat_id": chat_id, "text": text, "reply_markup": markup},
        bot_token=bot_token,
    )


def _set_employee_alert_mode(
    tenants: Any,
    *,
    venue_id: str,
    chat_id: str,
    bot_token: str,
    mode: str,
    message_id: Any | None = None,
) -> dict[str, Any]:
    if mode not in _ALERT_MODE_LABELS:
        return {"ok": False, "error": "bad_mode"}
    tenants.upsert_venue(venue_id=venue_id, employee_alert_mode=mode)
    venue = tenants.get_venue(venue_id) or {"employee_alert_mode": mode}
    _publish_alerts_panel(
        chat_id=chat_id,
        bot_token=bot_token,
        venue=venue,
        message_id=message_id,
    )
    return {"ok": True, "employee_alert_mode": mode}


def _set_employee_first_checkin(
    tenants: Any,
    *,
    venue_id: str,
    chat_id: str,
    bot_token: str,
    enabled: bool,
    message_id: Any | None = None,
) -> dict[str, Any]:
    tenants.upsert_venue(venue_id=venue_id, employee_first_checkin=bool(enabled))
    venue = tenants.get_venue(venue_id) or {"employee_first_checkin": bool(enabled)}
    _publish_alerts_panel(
        chat_id=chat_id,
        bot_token=bot_token,
        venue=venue,
        message_id=message_id,
    )
    return {"ok": True, "employee_first_checkin": bool(enabled)}


def _manager_command(text: str) -> str | None:
    token = text.strip().split(None, 1)[0].lower().split("@", 1)[0]
    mapping = {
        "/menu": "menu",
        "/start": "menu",
        "📋 меню": "menu",
        "меню": "menu",
        "📊 сводка": "stats",
        "сводка": "stats",
        "🔎 дубли": "review",
        "дубли": "review",
        "/rescan": "review_scan",
        "/перескан": "review_scan",
        "пересканировать": "review_scan",
        "🔗 объединить": "merge_help",
        "объединить": "merge_help",
        "✂️ разделить": "split_help",
        "разделить": "split_help",
        "👤 алерты": "alerts",
        "алерты": "alerts",
        "/merge": "merge",
        "/объединить": "merge",
        "/split": "split",
        "/разделить": "split",
        "/stats": "stats",
    }
    return mapping.get(token) or mapping.get(text.strip().lower())


def _format_footfall_window(label: str, window: dict[str, Any]) -> str:
    unnamed = int(window.get("unnamed") or 0)
    unnamed_bit = f" (без имени {unnamed})" if unnamed else ""
    return (
        f"{label}: всего {window['unique_total']} уник. / {window['detections']} детект.\n"
        f"  посетители {window['visitor_unique']}{unnamed_bit}\n"
        f"  сотрудники {window['employee_unique']}"
    )


def _send_stats(users: Any, *, venue_id: str, chat_id: str, bot_token: str) -> dict[str, Any]:
    report = users.footfall_windows(venue_id, tz_name=os.getenv("VISITOR_TZ", "Asia/Almaty"))
    pending = len(
        identity.pairs_above_review_min(
            users.list_review_pairs(venue_id, status="pending", limit=200)
        )
    )
    today = report["today"]
    yesterday = report["yesterday"]
    week = report["week"]
    text = (
        f"📊 Сводка · {venue_id}\n"
        f"Сутки {report.get('tz') or 'Asia/Almaty'} 06:00–06:00\n"
        f"{_format_footfall_window('Сегодня', today)}\n"
        f"{_format_footfall_window('Вчера', yesterday)}\n"
        f"{_format_footfall_window('7 дней', week)}\n"
        f"Очередь дублей: {pending}"
    )
    telegram_api(
        "sendMessage",
        {"chat_id": chat_id, "text": text, "reply_markup": manager_keyboard()},
        bot_token=bot_token,
    )
    return {"ok": True, "stats": report, "pending_reviews": pending}


def _pair_collage(face_a: bytes | None, face_b: bytes | None) -> bytes | None:
    """One JPEG: left = A, right = B, for a single Telegram comparison card."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None

    def decode(raw: bytes | None) -> Any:
        if not raw:
            return None
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img

    def stub(label: str) -> Any:
        canvas = np.full((320, 240, 3), 40, dtype=np.uint8)
        cv2.putText(canvas, label, (70, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)
        return canvas

    # Must use `is None` — numpy arrays are truth-ambiguous and crash `or`.
    left = decode(face_a)
    if left is None:
        left = stub("A")
    right = decode(face_b)
    if right is None:
        right = stub("B")
    height = 320

    def fit(img: Any) -> Any:
        h, w = img.shape[:2]
        scale = height / max(h, 1)
        resized = cv2.resize(img, (max(1, int(w * scale)), height), interpolation=cv2.INTER_AREA)
        return resized

    left = fit(left)
    right = fit(right)
    # labels
    cv2.rectangle(left, (0, 0), (36, 36), (0, 140, 255), -1)
    cv2.putText(left, "A", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.rectangle(right, (0, 0), (36, 36), (0, 140, 255), -1)
    cv2.putText(right, "B", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    gap = np.full((height, 8, 3), 255, dtype=np.uint8)
    collage = np.hstack([left, gap, right])
    ok, buf = cv2.imencode(".jpg", collage, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    return bytes(buf)


_CALLBACK_DATA_MAX_BYTES = 64  # Telegram limit; longer → BUTTON_DATA_INVALID, message not sent.


def _pair_ref(pair_id: str) -> str:
    """Callback-safe reference for a review pair.

    Real pair ids are `{venue}_{uuid}_{uuid}` (~90 bytes) which exceeds Telegram's 64-byte
    callback_data limit. Use the raw id when it fits, otherwise a stable sha1 token.
    """
    if len(f"r:next:{pair_id}".encode()) <= _CALLBACK_DATA_MAX_BYTES:
        return pair_id
    return hashlib.sha1(pair_id.encode()).hexdigest()[:20]


def _resolve_pair_ref(users: Any, venue_id: str, ref: str) -> str:
    """Map a callback ref (raw id or sha1 token) back to the stored pair_id."""
    if not ref:
        return ref
    try:
        pairs = users.list_review_pairs(venue_id, status="pending", limit=1000)
    except Exception:
        return ref
    for pair in pairs:
        pid = str(pair.get("pair_id") or "")
        if pid == ref or _pair_ref(pid) == ref:
            return pid
    return ref


def _review_keyboard(pair_id: str, *, has_next: bool = False) -> dict[str, Any]:
    ref = _pair_ref(pair_id)
    rows = [
        [
            {"text": "✅ Один человек", "callback_data": f"r:yes:{ref}"},
            {"text": "❌ Разные", "callback_data": f"r:no:{ref}"},
        ]
    ]
    if has_next:
        rows.append([{"text": "⏭ Следующая пара", "callback_data": f"r:next:{ref}"}])
    return {"inline_keyboard": rows}


def _pair_face_bytes(users: Any, venue_id: str, pair: dict[str, Any]) -> tuple[bytes | None, bytes | None]:
    user_a = users.get(venue_id, str(pair["user_a"])) or {}
    user_b = users.get(venue_id, str(pair["user_b"])) or {}
    return users.face_bytes(user_a), users.face_bytes(user_b)


def _send_review_pair(
    users: Any,
    *,
    venue_id: str,
    chat_id: str,
    bot_token: str,
    pair: dict[str, Any],
    queue_index: int = 1,
    queue_total: int = 1,
) -> dict[str, Any]:
    """One comparison card: collage of A|B + Same/Different only."""
    user_a = users.get(venue_id, str(pair["user_a"])) or {}
    user_b = users.get(venue_id, str(pair["user_b"])) or {}
    key_a = user_a.get("short_key") or make_short_key(str(pair["user_a"]))
    key_b = user_b.get("short_key") or make_short_key(str(pair["user_b"]))
    name_a = str(user_a.get("display_name") or "—").strip() or "—"
    name_b = str(user_b.get("display_name") or "—").strip() or "—"
    score = float(pair.get("score") or 0)
    caption = (
        f"🔎 Дубль? ({queue_index}/{queue_total}) · сходство {score:.2f}\n"
        f"A 🔑 {key_a} · {name_a}\n"
        f"B 🔑 {key_b} · {name_b}\n"
        f"Это один человек или разные?"
    )
    keyboard = _review_keyboard(str(pair["pair_id"]), has_next=queue_total > queue_index)
    face_a, face_b = users.face_bytes(user_a), users.face_bytes(user_b)
    if not face_a or not face_b:
        # Never ship gray A|B stubs — caller should skip these pairs.
        LOG.warning(
            "review pair missing last_face pair_id=%s a=%s b=%s",
            pair.get("pair_id"),
            bool(face_a),
            bool(face_b),
        )
        return {"ok": False, "pair_id": pair.get("pair_id"), "error": "missing_face"}
    try:
        collage = _pair_collage(face_a, face_b)
    except Exception:
        LOG.exception("review pair collage failed pair_id=%s", pair.get("pair_id"))
        collage = None
    result: dict[str, Any] = {"ok": False}
    if collage:
        result = telegram_api(
            "sendPhoto",
            {"chat_id": chat_id, "caption": caption[:1024], "reply_markup": keyboard},
            files={"photo": ("pair.jpg", collage)},
            bot_token=bot_token,
        )
    if not result.get("ok"):
        if collage:
            LOG.warning("review pair sendPhoto failed, falling back to text: %s", result)
        result = telegram_api(
            "sendMessage",
            {"chat_id": chat_id, "text": caption, "reply_markup": keyboard},
            bot_token=bot_token,
        )
    if not result.get("ok"):
        LOG.error("review pair send failed pair_id=%s: %s", pair.get("pair_id"), result)
        telegram_api(
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": "Не удалось показать пару дублей (ошибка Telegram). Попробуйте ещё раз или /rescan.",
                "reply_markup": manager_keyboard(),
            },
            bot_token=bot_token,
        )
    return {"ok": bool(result.get("ok")), "pair_id": pair.get("pair_id"), "telegram": result}


def _show_next_review_pair(
    users: Any,
    *,
    venue_id: str,
    chat_id: str,
    bot_token: str,
    after_pair_id: str | None = None,
    empty_text: str = "Очередь пуста — сомнительных пар больше нет.",
) -> dict[str, Any]:
    """Send the next pending comparison card (skipping after_pair_id when set)."""
    pending = identity.pairs_above_review_min(
        users.list_review_pairs(venue_id, status="pending", limit=100)
    )
    if after_pair_id:
        idx = next(
            (i for i, p in enumerate(pending) if str(p.get("pair_id")) == str(after_pair_id)),
            -1,
        )
        if idx >= 0:
            pending = pending[idx + 1 :]
    skipped = 0
    shown = None
    for pair in pending:
        face_a, face_b = _pair_face_bytes(users, venue_id, pair)
        if not face_a or not face_b:
            # Profiles enrolled before last_face thumbs — unreviewable without photos.
            try:
                users.set_review_status(str(pair["pair_id"]), "skipped")
                skipped += 1
            except Exception:
                LOG.exception("failed to skip faceless pair %s", pair.get("pair_id"))
            continue
        full = identity.pairs_above_review_min(
            users.list_review_pairs(venue_id, status="pending", limit=100)
        )
        queue_index = next(
            (i + 1 for i, p in enumerate(full) if str(p.get("pair_id")) == str(pair.get("pair_id"))),
            1,
        )
        shown = _send_review_pair(
            users,
            venue_id=venue_id,
            chat_id=chat_id,
            bot_token=bot_token,
            pair=pair,
            queue_index=queue_index,
            queue_total=len(full),
        )
        return {"ok": True, "pending_count": len(full), "shown": shown, "skipped_no_face": skipped}
    telegram_api(
        "sendMessage",
        {
            "chat_id": chat_id,
            "text": empty_text,
            "reply_markup": manager_keyboard(),
        },
        bot_token=bot_token,
    )
    return {"ok": True, "pending_count": 0, "shown": None, "skipped_no_face": skipped}


def _run_review_scan(
    users: Any,
    vectors: Any,
    *,
    venue_id: str,
    collection_name: str,
    chat_id: str,
    bot_token: str,
    tenants: Any | None = None,
) -> dict[str, Any]:
    """Manual /rescan — heavy path; night job should populate the queue instead."""
    telegram_api(
        "sendMessage",
        {
            "chat_id": chat_id,
            "text": "🔎 Перескан… Это может занять время. Живые алерты гостей продолжают приходить отдельно.",
        },
        bot_token=bot_token,
    )
    scanned = identity.scan_duplicate_pairs(
        users, vectors, venue_id=venue_id, collection=collection_name, limit_users=40
    )
    if tenants is not None:
        try:
            tenants.set_last_duplicate_scan_at(venue_id)
        except Exception:
            pass
    shown = _show_next_review_pair(
        users,
        venue_id=venue_id,
        chat_id=chat_id,
        bot_token=bot_token,
        empty_text=(
            f"Дублей нет. Авто-merge: {scanned.get('auto_merged', 0)}, "
            f"новых в очередь: {scanned.get('enqueued', 0)}."
        ),
    )
    return {**scanned, **shown}


def _on_text(
    users: Any,
    message: dict[str, Any],
    *,
    venue_id: str,
    bot_token: str,
    vectors: Any | None,
    tenants: Any | None,
    collection_name: str | None,
    expected_chat: str,
) -> dict[str, Any]:
    chat = message.get("chat") if isinstance(message.get("chat"), dict) else {}
    chat_id = str(chat.get("id") or "")
    text = str(message.get("text") or "").strip()
    if not chat_id or not text:
        return {"ok": True, "ignored": True}
    if not _chat_allowed(chat_id, expected_chat):
        return {"ok": False, "error": "chat_forbidden"}

    mgr = _manager_command(text)
    if mgr == "menu":
        telegram_api(
            "sendMessage",
            {
                "chat_id": chat_id,
                "text": (
                    "Меню площадки\n"
                    "📊 Сводка — гости сегодня/вчера/неделя\n"
                    "🔎 Дубли — следующая подготовленная пара (ночной скан 06:00)\n"
                    "🔗 Объединить — /merge key1 key2\n"
                    "✂️ Разделить — /split key\n"
                    "👤 Алерты — ✅ режимы + «Первый приход с 06:00»\n"
                    "/rescan — принудительный перескан дублей"
                ),
                "reply_markup": manager_keyboard(),
            },
            bot_token=bot_token,
        )
        return {"ok": True, "menu": True}
    if mgr == "stats":
        return _send_stats(users, venue_id=venue_id, chat_id=chat_id, bot_token=bot_token)
    if mgr == "review":
        # Instant: pop next prepared pair (FIFO). Nightly job fills the queue.
        return _show_next_review_pair(
            users,
            venue_id=venue_id,
            chat_id=chat_id,
            bot_token=bot_token,
            after_pair_id=None,
            empty_text=empty_review_queue_text(tenants, venue_id),
        )
    if mgr == "review_scan":
        if vectors is None or not collection_name:
            telegram_api(
                "sendMessage",
                {"chat_id": chat_id, "text": "Скан недоступен"},
                bot_token=bot_token,
            )
            return {"ok": False, "error": "no_vectors"}
        return _run_review_scan(
            users,
            vectors,
            venue_id=venue_id,
            collection_name=collection_name,
            chat_id=chat_id,
            bot_token=bot_token,
            tenants=tenants,
        )
    if mgr == "merge_help":
        telegram_api(
            "sendMessage",
            {"chat_id": chat_id, "text": "Формат: /merge short1 short2"},
            bot_token=bot_token,
        )
        return {"ok": True}
    if mgr == "split_help":
        telegram_api(
            "sendMessage",
            {"chat_id": chat_id, "text": "Формат: /split short_key"},
            bot_token=bot_token,
        )
        return {"ok": True}
    if mgr == "alerts" and tenants is not None:
        venue = tenants.get_venue(venue_id) or {}
        mode = str(venue.get("employee_alert_mode") or "all")
        _publish_alerts_panel(chat_id=chat_id, bot_token=bot_token, venue=venue)
        return {"ok": True, "alerts": mode, "employee_first_checkin": bool(venue.get("employee_first_checkin"))}
    # Free-text aliases for inline a:* / af:* buttons (ignore when replying to a prompt).
    reply_to = message.get("reply_to_message") if isinstance(message.get("reply_to_message"), dict) else None
    if reply_to is None and tenants is not None:
        first_toggle = _first_checkin_from_text(text)
        if first_toggle is not None:
            return _set_employee_first_checkin(
                tenants,
                venue_id=venue_id,
                chat_id=chat_id,
                bot_token=bot_token,
                enabled=first_toggle,
            )
        alert_mode = _alert_mode_from_text(text)
        if alert_mode:
            return _set_employee_alert_mode(
                tenants,
                venue_id=venue_id,
                chat_id=chat_id,
                bot_token=bot_token,
                mode=alert_mode,
            )
    if mgr == "merge" and vectors is not None and collection_name:
        parts = text.split()
        if len(parts) < 3:
            telegram_api(
                "sendMessage",
                {"chat_id": chat_id, "text": "Нужно: /merge short1 short2"},
                bot_token=bot_token,
            )
            return {"ok": False, "error": "usage"}
        left = users.find_by_short_key(venue_id, parts[1])
        right = users.find_by_short_key(venue_id, parts[2])
        if not left or not right:
            telegram_api(
                "sendMessage",
                {"chat_id": chat_id, "text": "Ключ не найден"},
                bot_token=bot_token,
            )
            return {"ok": False, "error": "user_not_found"}
        result = identity.merge_users(
            users,
            vectors,
            venue_id=venue_id,
            collection=collection_name,
            user_a=str(left["user_id"]),
            user_b=str(right["user_id"]),
            actor=chat_id,
        )
        if result.get("ok"):
            surv = result["survivor"]
            telegram_api(
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": f"Объединено → 🔑 {surv.get('short_key')} {surv.get('display_name') or ''}".strip(),
                },
                bot_token=bot_token,
            )
        else:
            telegram_api(
                "sendMessage",
                {"chat_id": chat_id, "text": f"Ошибка: {result.get('error')}"},
                bot_token=bot_token,
            )
        return result
    if mgr == "split" and vectors is not None and collection_name:
        parts = text.split()
        if len(parts) < 2:
            telegram_api(
                "sendMessage",
                {"chat_id": chat_id, "text": "Нужно: /split short_key"},
                bot_token=bot_token,
            )
            return {"ok": False, "error": "usage"}
        user = users.find_by_short_key(venue_id, parts[1])
        if not user:
            telegram_api(
                "sendMessage",
                {"chat_id": chat_id, "text": "Ключ не найден"},
                bot_token=bot_token,
            )
            return {"ok": False, "error": "user_not_found"}
        points = vectors.list_user_points(collection_name, str(user["user_id"]), limit=12)
        if len(points) <= 1:
            telegram_api(
                "sendMessage",
                {"chat_id": chat_id, "text": "Недостаточно лиц для разделения"},
                bot_token=bot_token,
            )
            return {"ok": False, "error": "only_one_face"}
        face = users.face_bytes(user)
        rows = []
        for idx, point in enumerate(points, start=1):
            rows.append(
                [
                    {
                        "text": f"Лицо {idx} → новый",
                        "callback_data": f"s:{user['user_id']}:{point['id']}",
                    }
                ]
            )
        label = f"Разделить 🔑 {user.get('short_key')} — выберите лицо"
        markup = {"inline_keyboard": rows}
        if face:
            telegram_api(
                "sendPhoto",
                {"chat_id": chat_id, "caption": label, "reply_markup": markup},
                files={"photo": ("face.jpg", face)},
                bot_token=bot_token,
            )
        else:
            telegram_api(
                "sendMessage",
                {"chat_id": chat_id, "text": label, "reply_markup": markup},
                bot_token=bot_token,
            )
        return {"ok": True, "split_choices": len(points)}

    # Existing name/comment reply flow
    field = _command_field(text)
    if field:
        parts = text.split(None, 1)
        text = parts[1].strip() if len(parts) > 1 else ""
    reply = message.get("reply_to_message") if isinstance(message.get("reply_to_message"), dict) else {}
    reply_id = reply.get("message_id")
    if reply_id is None and field is None:
        return {"ok": True, "ignored": True}
    if not text:
        return {"ok": True, "ignored": True}

    prompt = users.take_reply_prompt(
        chat_id,
        int(reply_id) if reply_id is not None else None,
        field,
    )
    if not prompt or str(prompt.get("venue_id")) != venue_id:
        return {"ok": True, "ignored": True}

    prompt_field = str(prompt.get("field") or "")
    editing = prompt_field.endswith("-edit")
    prompt_field = prompt_field.removesuffix("-edit")
    prior = users.get(prompt["venue_id"], prompt["user_id"]) or {}
    prior_name = str(prior.get("display_name") or "").strip()
    prior_note = str(prior.get("comment") or "").strip()
    if prompt_field in {"name", "employee"}:
        if editing and prompt_field == "name" and prior_name:
            text = _append_profile_text(prior_name, text, limit=80, separator=" ")
        saved = users.set_profile(prompt["venue_id"], prompt["user_id"], display_name=text[:80])
        if saved and prompt_field == "employee":
            saved = users.set_role(prompt["venue_id"], prompt["user_id"], "employee") or saved
        elif saved and prompt_field == "name":
            if str(saved.get("role") or "") != "employee":
                saved = users.set_role(prompt["venue_id"], prompt["user_id"], "visitor") or saved
        if prompt_field == "employee":
            label = "Сотрудник сохранён"
        elif prior_name:
            label = "Имя обновлено"
        else:
            label = "Имя сохранено"
    else:
        if editing and prior_note:
            text = _append_profile_text(prior_note, text, limit=500, separator="\n")
        saved = users.set_profile(prompt["venue_id"], prompt["user_id"], comment=text[:500])
        label = "Комментарий обновлён" if prior_note else "Комментарий сохранён"
    if not saved:
        telegram_api(
            "sendMessage",
            {"chat_id": chat_id, "text": "Пользователь не найден"},
            bot_token=bot_token,
        )
        return {"ok": False, "error": "user_not_found"}

    card_id = prompt.get("card_message_id")
    if card_id is not None:
        telegram_api(
            "editMessageCaption",
            {
                "chat_id": chat_id,
                "message_id": int(card_id),
                "caption": visitor_caption(saved),
                "reply_markup": visitor_keyboard(saved),
            },
            bot_token=bot_token,
        )
    reply_to = message.get("message_id")
    telegram_api(
        "sendMessage",
        {
            "chat_id": chat_id,
            "text": f"✅ {label}",
            "reply_to_message_id": reply_to,
        },
        bot_token=bot_token,
    )
    return {
        "ok": True,
        "user_id": saved["user_id"],
        "display_name": saved.get("display_name") or "",
        "comment": saved.get("comment") or "",
        "role": saved.get("role") or "",
    }
