"""Daily Admin Sankey counters: venue → endpoint hits → ready/rejected → cards.

An endpoint hit is every image that enters recognition, including repeats of
the same person. It is not a unique visitor. Pipeline events only keep the
last few frames per venue, so this is a separate cheap counter.

The count day is 06:00–06:00 Asia/Almaty, not midnight. The stored date is the
calendar date of the 06:00 that opened the window. Firestore uses Increment so
every Cloud Run instance shares one document; local/sqlite keeps an in-process map.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

LOG = logging.getLogger("sj-test-vision.flow_stats")

COL = "sj_test_vision_flow_stats"
TZ = ZoneInfo("Asia/Almaty")
# The 24-hour count point. A count day runs from this hour until the same hour
# the next calendar day. 05:59 still belongs to the day that opened yesterday.
COUNT_DAY_START_HOUR = 6

# In-process fallback (tests / sqlite). Keyed by day → field → count.
_MEMORY: dict[str, dict[str, int]] = {}
_LOCK = threading.Lock()

# First day the counter existed. Images earlier that day were not stored.
_PARTIAL_DAYS = {"2026-11-27": "11:24 Asia/Almaty"}

# Canonical endpoint labels shown on Admin.
_ENDPOINT_ALIASES = {
    "/api/v1/face-ingest": "face-ingest",
    "/api/v1/camera-ingest": "camera-ingest",
    "/v1/camera/alarm": "camera-alarm",
    "/v1/ingest": "ingest",
    "/v1/ingest/multipart": "ingest",
}


def count_day_start(ts: float | None = None, zone: ZoneInfo | None = None) -> datetime:
    """06:00 Asia/Almaty that opened the count day containing ``ts``."""
    tz = zone or TZ
    when = datetime.fromtimestamp(ts if ts is not None else time.time(), tz)
    start = when.replace(hour=COUNT_DAY_START_HOUR, minute=0, second=0, microsecond=0)
    if when < start:
        start -= timedelta(days=1)
    return start


def almaty_day(ts: float | None = None) -> str:
    """Date label of the count day: the calendar date of its 06:00 open."""
    return count_day_start(ts).strftime("%Y-%m-%d")


def normalize_endpoint(path: str | None) -> str:
    raw = (path or "").strip() or "unknown"
    if raw in _ENDPOINT_ALIASES:
        return _ENDPOINT_ALIASES[raw]
    for prefix, label in _ENDPOINT_ALIASES.items():
        if raw.startswith(prefix):
            return label
    return raw.lstrip("/")[:40] or "unknown"


def _bump_memory(day: str, fields: dict[str, int]) -> None:
    with _LOCK:
        bucket = _MEMORY.setdefault(day, {})
        for key, n in fields.items():
            bucket[key] = int(bucket.get(key) or 0) + int(n)


def _bump_firestore(fs: Any, day: str, fields: dict[str, int]) -> None:
    from google.cloud import firestore as gcf

    ref = fs.collection(COL).document(day)
    payload: dict[str, Any] = {
        "day": day,
        "tz": "Asia/Almaty",
        "updated_at": time.time(),
    }
    for key, n in fields.items():
        payload[key] = gcf.Increment(int(n))
    ref.set(payload, merge=True)


def record_flow(
    *,
    venue_id: str,
    endpoint: str,
    gate: str | None = None,
    final: str | None = None,
    count_hit: bool = True,
    ts: float | None = None,
    fs: Any | None = None,
) -> None:
    """One endpoint image, and optionally how that image was classified.

    ``count_hit`` adds one venue → endpoint hit. Every image counts, including
    a second image of a person already seen. ``gate`` is ``telegram_ready`` or
    ``rejected`` and is stored separately so a hit recorded at arrival is not
    counted again when the outcome is known. ``final`` is ``visitor``,
    ``employee``, ``cooldown``, or None when no card was sent.
    """
    day = almaty_day(ts)
    venue = (venue_id or "").strip() or "unknown"
    ep = normalize_endpoint(endpoint)
    fields: dict[str, int] = {}
    if count_hit:
        fields[f"ve|{venue}|{ep}"] = 1
    if gate in {"rejected", "telegram_ready"}:
        fields[f"eg|{ep}|{gate}"] = 1
        fields[f"vg|{venue}|{gate}"] = 1
        if final in {"visitor", "employee", "cooldown"} and gate == "telegram_ready":
            fields[f"gf|{gate}|{final}"] = 1
            fields[f"vf|{venue}|{final}"] = 1
    if not fields:
        return
    try:
        if fs is not None:
            _bump_firestore(fs, day, fields)
        else:
            _bump_memory(day, fields)
    except Exception:
        LOG.warning("flow_stats record failed day=%s venue=%s", day, venue, exc_info=True)
        # Never lose the count for Admin if Firestore hiccups: keep a local copy.
        try:
            _bump_memory(day, fields)
        except Exception:
            pass


def _read_memory(day: str) -> dict[str, int]:
    with _LOCK:
        return dict(_MEMORY.get(day) or {})


def _read_firestore(fs: Any, day: str) -> dict[str, int]:
    doc = fs.collection(COL).document(day).get()
    if not doc.exists:
        return {}
    data = doc.to_dict() or {}
    out: dict[str, int] = {}
    for key, value in data.items():
        if "|" not in str(key):
            continue
        try:
            out[str(key)] = int(value or 0)
        except (TypeError, ValueError):
            continue
    return out


def _parse_bucket(raw: dict[str, int]) -> dict[str, Any]:
    venues: dict[str, int] = {}
    endpoints: dict[str, int] = {}
    gates: dict[str, int] = {}
    finals: dict[str, int] = {}
    links: list[dict[str, Any]] = []

    for key, n in raw.items():
        if n <= 0:
            continue
        kind, left, right = (key.split("|", 2) + ["", ""])[:3]
        if kind == "ve":
            venues[left] = venues.get(left, 0) + n
            endpoints[right] = endpoints.get(right, 0) + n
            links.append({"from": f"venue:{left}", "to": f"endpoint:{right}", "n": n})
        elif kind == "eg":
            gates[right] = gates.get(right, 0) + n
            links.append({"from": f"endpoint:{left}", "to": f"gate:{right}", "n": n})
        elif kind == "gf":
            finals[right] = finals.get(right, 0) + n
            links.append({"from": f"gate:{left}", "to": f"final:{right}", "n": n})
        elif kind == "vg":
            # Per-venue ready/rejected — useful for labels; links already via eg.
            continue
        elif kind == "vf":
            continue

    return {
        "venues": venues,
        "endpoints": endpoints,
        "gates": gates,
        "finals": finals,
        "links": links,
    }


def snapshot(
    *,
    day: str | None = None,
    fs: Any | None = None,
    venue_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Numbers for the Admin Sankey. ``day`` defaults to today Asia/Almaty."""
    day_key = day or almaty_day()
    raw = _read_firestore(fs, day_key) if fs is not None else _read_memory(day_key)
    if fs is not None:
        # Merge any local bumps that have not reached Firestore yet.
        for key, n in _read_memory(day_key).items():
            raw[key] = int(raw.get(key) or 0) + int(n)
    parsed = _parse_bucket(raw)
    names = venue_names or {}
    venue_nodes = [
        {
            "id": vid,
            "label": names.get(vid) or vid,
            "n": n,
        }
        for vid, n in sorted(parsed["venues"].items(), key=lambda item: (-item[1], item[0]))
    ]
    return {
        "day": day_key,
        "tz": "Asia/Almaty",
        "day_open": f"{COUNT_DAY_START_HOUR:02d}:00",
        "counts_from": _PARTIAL_DAYS.get(day_key, ""),
        "total": int(sum(parsed["venues"].values())),
        "venues": venue_nodes,
        "endpoints": parsed["endpoints"],
        "gates": parsed["gates"],
        "finals": parsed["finals"],
        "links": parsed["links"],
    }


def clear_memory() -> None:
    with _LOCK:
        _MEMORY.clear()
