"""Venue + camera registry for multi-tenant face-ingest."""

from __future__ import annotations

import json
import re
import secrets
import time
import uuid
from collections.abc import Iterable
from typing import Any  # noqa: F401 — used by save_last_reject signatures

from .face_quality import DEFAULT_VENUE_QUALITY_POLICIES, normalize_quality_policy
from .venue_segments import (
    PRODUCT_RETAIL,
    canonicalize_venue_id,
    normalize_product_line,
    normalize_vision_backend,
)

_SLUG = re.compile(r"[^a-z0-9_-]+")
# What an installer records about a camera. Recognition does not read these.
_CAPTURE_VIEWS = frozenset({"", "frontal", "angled", "overhead", "hall"})
_CAPTURE_PICTURES = frozenset({"", "face", "face_and_scene", "scene"})
_CAPTURE_LIGHTS = frozenset({"", "day", "infrared", "mixed"})


def normalize_capture(raw: Any) -> dict[str, str]:
    """Camera facts for later Vision work. Unknown values are dropped, not guessed."""
    data = raw if isinstance(raw, dict) else {}
    view = str(data.get("view") or "").strip().lower()
    picture = str(data.get("picture") or "").strip().lower()
    light = str(data.get("light") or "").strip().lower()
    return {
        "view": view if view in _CAPTURE_VIEWS else "",
        "resolution": str(data.get("resolution") or "").strip()[:40],
        "shutter": str(data.get("shutter") or "").strip()[:40],
        "picture": picture if picture in _CAPTURE_PICTURES else "",
        "light": light if light in _CAPTURE_LIGHTS else "",
        "note": str(data.get("note") or "").strip()[:160],
    }


def short_key(user_id: str) -> str:
    """Stable 8-char key from a UUID (or any id)."""
    raw = (user_id or "").replace("-", "").strip().lower()
    if not raw:
        return ""
    return raw[:8]


def new_user_id() -> str:
    return str(uuid.uuid4())


def normalize_venue_id(value: str) -> str:
    slug = _SLUG.sub("-", (value or "").strip().lower()).strip("-")
    return canonicalize_venue_id(slug[:80])


def normalize_device_id(value: str) -> str:
    return (value or "").strip()[:128]


def looks_like_capture_event_id(value: str) -> bool:
    """True for per-hit capture/alarm ids like 20261102142726689000cINZiQGUdZHg."""
    text = normalize_device_id(value)
    if len(text) < 24:
        return False
    # YYYYMMDDHHmmss… + random alnum (Hikvision uid / image filename stem)
    if text.startswith("20") and any(c.isalpha() for c in text) and text[:14].isdigit():
        return True
    return False


class TenantRegistry:
    """Firestore/sqlite tables for venues and device→venue cameras."""

    COL_VENUES = "sj_test_vision_venues"
    COL_CAMERAS = "sj_test_vision_cameras"
    COL_PENDING = "sj_test_vision_pending_devices"
    COL_DEBUG = "sj_test_vision_debug"
    COL_PIPELINE_EVENTS = "sj_test_vision_pipeline_events"
    COL_TG_MEDIA = "sj_test_vision_tg_media"
    LAST_REJECT_DOC = "last_reject"
    PIPELINE_FEED_LIMIT = 10
    TG_MEDIA_TTL_SEC = 900
    TG_MEDIA_MAX_BYTES = 700_000

    def _last_event_doc_id(self, venue_id: str) -> str:
        safe = normalize_venue_id(venue_id) or "unknown"
        return f"last_event__{safe}"

    def __init__(self, users: Any) -> None:
        self.users = users

    @property
    def backend(self) -> str:
        return self.users.backend

    @property
    def _fs(self) -> Any:
        return self.users.firestore_client

    def ensure_schema(self) -> None:
        if self.backend != "sqlite":
            return
        con = self.users._sqlite()
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS tg_media (
              token TEXT PRIMARY KEY,
              image_b64 TEXT NOT NULL,
              expires_at REAL NOT NULL,
              created_at REAL NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS venues (
              venue_id TEXT PRIMARY KEY,
              name TEXT NOT NULL DEFAULT '',
              telegram_bot_token TEXT NOT NULL DEFAULT '',
              telegram_chat_id TEXT NOT NULL DEFAULT '',
              telegram_webhook_secret TEXT NOT NULL DEFAULT '',
              active INTEGER NOT NULL DEFAULT 1,
              employee_alert_mode TEXT NOT NULL DEFAULT 'all',
              created_at REAL NOT NULL,
              updated_at REAL NOT NULL
            )
            """
        )
        venue_cols = {row[1] for row in con.execute("PRAGMA table_info(venues)").fetchall()}
        if "employee_alert_mode" not in venue_cols:
            con.execute(
                "ALTER TABLE venues ADD COLUMN employee_alert_mode TEXT NOT NULL DEFAULT 'all'"
            )
        if "last_duplicate_scan_at" not in venue_cols:
            con.execute("ALTER TABLE venues ADD COLUMN last_duplicate_scan_at REAL")
        if "employee_first_checkin" not in venue_cols:
            con.execute(
                "ALTER TABLE venues ADD COLUMN employee_first_checkin INTEGER NOT NULL DEFAULT 0"
            )
        if "product_line" not in venue_cols:
            con.execute(
                "ALTER TABLE venues ADD COLUMN product_line TEXT NOT NULL DEFAULT 'retail'"
            )
        if "vision_backend" not in venue_cols:
            con.execute(
                "ALTER TABLE venues ADD COLUMN vision_backend TEXT NOT NULL DEFAULT 'hostai'"
            )
        if "hostai_slug" not in venue_cols:
            con.execute(
                "ALTER TABLE venues ADD COLUMN hostai_slug TEXT NOT NULL DEFAULT ''"
            )
        if "quality_policy_json" not in venue_cols:
            con.execute(
                "ALTER TABLE venues ADD COLUMN quality_policy_json TEXT NOT NULL DEFAULT '{}'"
            )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS cameras (
              device_id TEXT PRIMARY KEY,
              venue_id TEXT NOT NULL,
              label TEXT NOT NULL DEFAULT '',
              active INTEGER NOT NULL DEFAULT 1,
              created_at REAL NOT NULL,
              updated_at REAL NOT NULL
            )
            """
        )
        camera_cols = {row[1] for row in con.execute("PRAGMA table_info(cameras)").fetchall()}
        if "capture_json" not in camera_cols:
            con.execute(
                "ALTER TABLE cameras ADD COLUMN capture_json TEXT NOT NULL DEFAULT '{}'"
            )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_devices (
              device_id TEXT PRIMARY KEY,
              first_seen_at REAL NOT NULL,
              last_seen_at REAL NOT NULL,
              hit_count INTEGER NOT NULL DEFAULT 1,
              last_source TEXT NOT NULL DEFAULT '',
              last_path TEXT NOT NULL DEFAULT ''
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS last_reject (
              id TEXT PRIMARY KEY,
              ts REAL NOT NULL,
              venue_id TEXT NOT NULL DEFAULT '',
              camera_id TEXT NOT NULL DEFAULT '',
              reason TEXT NOT NULL DEFAULT '',
              reasons_json TEXT NOT NULL DEFAULT '[]',
              metrics_json TEXT NOT NULL DEFAULT '{}',
              filename TEXT NOT NULL DEFAULT '',
              image_bytes INTEGER NOT NULL DEFAULT 0,
              image_b64 TEXT NOT NULL DEFAULT ''
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS pipeline_events (
              event_id TEXT PRIMARY KEY,
              ts REAL NOT NULL,
              venue_id TEXT NOT NULL,
              payload_json TEXT NOT NULL DEFAULT '{}',
              image_b64 TEXT NOT NULL DEFAULT ''
            )
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_pipeline_venue_ts ON pipeline_events(venue_id, ts DESC)"
        )
        con.commit()
        con.close()

    def list_venues(self) -> list[dict[str, Any]]:
        if self.backend == "firestore" and self._fs is not None:
            rows = []
            for doc in self._fs.collection(self.COL_VENUES).stream():
                data = doc.to_dict() or {}
                data["venue_id"] = data.get("venue_id") or doc.id
                rows.append(self._public_venue(data))
            rows.sort(key=lambda item: str(item.get("name") or item.get("venue_id")))
            return rows
        con = self.users._sqlite()
        fetched = con.execute(
            """
            SELECT venue_id, name, telegram_bot_token, telegram_chat_id,
                   telegram_webhook_secret, active, created_at, updated_at,
                   IFNULL(employee_alert_mode,'all'), last_duplicate_scan_at,
                   IFNULL(employee_first_checkin,0),
                   IFNULL(product_line,'retail'),
                   IFNULL(vision_backend,''),
                   IFNULL(hostai_slug,''),
                   IFNULL(quality_policy_json,'{}')
            FROM venues ORDER BY name, venue_id
            """
        ).fetchall()
        con.close()
        return [
            self._public_venue(
                {
                    "venue_id": row[0],
                    "name": row[1],
                    "telegram_bot_token": row[2],
                    "telegram_chat_id": row[3],
                    "telegram_webhook_secret": row[4],
                    "active": bool(row[5]),
                    "created_at": row[6],
                    "updated_at": row[7],
                    "employee_alert_mode": row[8] if len(row) > 8 else "all",
                    "last_duplicate_scan_at": row[9] if len(row) > 9 else None,
                    "employee_first_checkin": bool(row[10]) if len(row) > 10 else False,
                    "product_line": row[11] if len(row) > 11 else PRODUCT_RETAIL,
                    "vision_backend": row[12] if len(row) > 12 else "",
                    "hostai_slug": row[13] if len(row) > 13 else "",
                    "quality_policy": self._parse_quality_policy(
                        row[14] if len(row) > 14 else "{}"
                    ),
                }
            )
            for row in fetched
        ]

    @staticmethod
    def _parse_quality_policy(raw: Any) -> dict[str, Any]:
        import json

        if isinstance(raw, dict):
            return normalize_quality_policy(raw)
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return normalize_quality_policy(parsed)
            except Exception:
                return {}
        return {}

    def get_venue(self, venue_id: str) -> dict[str, Any] | None:
        venue_id = normalize_venue_id(venue_id)
        if not venue_id:
            return None
        if self.backend == "firestore" and self._fs is not None:
            doc = self._fs.collection(self.COL_VENUES).document(venue_id).get()
            if not doc.exists:
                return None
            data = doc.to_dict() or {}
            data["venue_id"] = venue_id
            data["product_line"] = normalize_product_line(
                data.get("product_line"), venue_id=venue_id
            )
            data["vision_backend"] = normalize_vision_backend(
                data.get("vision_backend"),
                product_line=data.get("product_line"),
                venue_id=venue_id,
            )
            data["hostai_slug"] = str(data.get("hostai_slug") or "").strip().lower()
            data["quality_policy"] = self._parse_quality_policy(data.get("quality_policy"))
            return data
        con = self.users._sqlite()
        row = con.execute(
            """
            SELECT venue_id, name, telegram_bot_token, telegram_chat_id,
                   telegram_webhook_secret, active, created_at, updated_at,
                   IFNULL(employee_alert_mode,'all'), last_duplicate_scan_at,
                   IFNULL(employee_first_checkin,0),
                   IFNULL(product_line,'retail'),
                   IFNULL(vision_backend,''),
                   IFNULL(hostai_slug,''),
                   IFNULL(quality_policy_json,'{}')
            FROM venues WHERE venue_id=?
            """,
            (venue_id,),
        ).fetchone()
        con.close()
        if not row:
            return None
        product_line = normalize_product_line(
            row[11] if len(row) > 11 else None, venue_id=row[0]
        )
        return {
            "venue_id": row[0],
            "name": row[1],
            "telegram_bot_token": row[2],
            "telegram_chat_id": row[3],
            "telegram_webhook_secret": row[4],
            "active": bool(row[5]),
            "created_at": row[6],
            "updated_at": row[7],
            "employee_alert_mode": row[8] if len(row) > 8 else "all",
            "last_duplicate_scan_at": row[9] if len(row) > 9 else None,
            "employee_first_checkin": bool(row[10]) if len(row) > 10 else False,
            "product_line": product_line,
            "vision_backend": normalize_vision_backend(
                row[12] if len(row) > 12 else None,
                product_line=product_line,
                venue_id=row[0],
            ),
            "hostai_slug": str((row[13] if len(row) > 13 else "") or "").strip().lower(),
            "quality_policy": self._parse_quality_policy(
                row[14] if len(row) > 14 else "{}"
            ),
        }

    def upsert_venue(
        self,
        *,
        venue_id: str,
        name: str = "",
        telegram_bot_token: str | None = None,
        telegram_chat_id: str | None = None,
        active: bool | None = None,
        employee_alert_mode: str | None = None,
        employee_first_checkin: bool | None = None,
        product_line: str | None = None,
        vision_backend: str | None = None,
        hostai_slug: str | None = None,
        quality_policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        import json

        venue_id = normalize_venue_id(venue_id)
        if not venue_id:
            raise ValueError("venue_id required")
        now = time.time()
        existing = self.get_venue(venue_id)
        line = normalize_product_line(
            product_line
            if product_line is not None
            else (existing or {}).get("product_line"),
            venue_id=venue_id,
        )
        backend = normalize_vision_backend(
            vision_backend
            if vision_backend is not None
            else (existing or {}).get("vision_backend"),
            product_line=line,
            venue_id=venue_id,
        )
        # HoReCa Telegram/Sheet stay on fast-api-backend. Analytics venue rows must
        # not hold bot tokens unless an operator explicitly passes one (escape hatch).
        if line == "horeca" and telegram_bot_token is None:
            token = ""
        else:
            token = (
                (existing or {}).get("telegram_bot_token") or ""
                if telegram_bot_token is None
                else telegram_bot_token.strip()
            )
        if line == "horeca" and telegram_chat_id is None:
            chat = ""
        else:
            chat = (
                (existing or {}).get("telegram_chat_id") or ""
                if telegram_chat_id is None
                else telegram_chat_id.strip()
            )
        secret = (existing or {}).get("telegram_webhook_secret") or ""
        # Retail needs a webhook secret for Launch; HoReCa must not launch vision webhooks.
        if line == "horeca":
            secret = ""
        elif not secret:
            secret = secrets.token_hex(16)
        is_active = True if active is None else bool(active)
        if existing and active is None:
            is_active = bool(existing.get("active", True))
        mode = (
            str((existing or {}).get("employee_alert_mode") or "all")
            if employee_alert_mode is None
            else str(employee_alert_mode).strip().lower()
        )
        if mode not in {"all", "guests", "off"}:
            mode = "all"
        first_checkin = (
            bool((existing or {}).get("employee_first_checkin"))
            if employee_first_checkin is None
            else bool(employee_first_checkin)
        )
        place = (
            str((existing or {}).get("hostai_slug") or "")
            if hostai_slug is None
            else str(hostai_slug).strip().lower()
        )
        if place:
            place = normalize_venue_id(place) or place
        if quality_policy is not None:
            policy_obj = normalize_quality_policy(quality_policy)
        elif existing and isinstance(existing.get("quality_policy"), dict):
            policy_obj = normalize_quality_policy(existing.get("quality_policy"))
        else:
            policy_obj = normalize_quality_policy(DEFAULT_VENUE_QUALITY_POLICIES.get(venue_id))
        last_scan = (existing or {}).get("last_duplicate_scan_at")
        row = {
            "venue_id": venue_id,
            "name": (name or (existing or {}).get("name") or venue_id).strip()[:120],
            "telegram_bot_token": token,
            "telegram_chat_id": chat,
            "telegram_webhook_secret": secret,
            "active": is_active,
            "employee_alert_mode": mode,
            "employee_first_checkin": first_checkin,
            "product_line": line,
            "vision_backend": backend,
            "hostai_slug": place,
            "quality_policy": policy_obj,
            "last_duplicate_scan_at": float(last_scan) if last_scan is not None else None,
            "created_at": float((existing or {}).get("created_at") or now),
            "updated_at": now,
        }
        if self.backend == "firestore" and self._fs is not None:
            payload = {k: v for k, v in row.items() if k != "last_duplicate_scan_at"}
            if row.get("last_duplicate_scan_at") is not None:
                payload["last_duplicate_scan_at"] = row["last_duplicate_scan_at"]
            self._fs.collection(self.COL_VENUES).document(venue_id).set(payload)
            return row
        con = self.users._sqlite()
        con.execute(
            """
            INSERT INTO venues (
              venue_id, name, telegram_bot_token, telegram_chat_id,
              telegram_webhook_secret, active, employee_alert_mode,
              employee_first_checkin, product_line, vision_backend, hostai_slug,
              quality_policy_json, last_duplicate_scan_at, created_at, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(venue_id) DO UPDATE SET
              name=excluded.name,
              telegram_bot_token=excluded.telegram_bot_token,
              telegram_chat_id=excluded.telegram_chat_id,
              telegram_webhook_secret=excluded.telegram_webhook_secret,
              active=excluded.active,
              employee_alert_mode=excluded.employee_alert_mode,
              employee_first_checkin=excluded.employee_first_checkin,
              product_line=excluded.product_line,
              vision_backend=excluded.vision_backend,
              hostai_slug=excluded.hostai_slug,
              quality_policy_json=excluded.quality_policy_json,
              last_duplicate_scan_at=COALESCE(
                excluded.last_duplicate_scan_at, venues.last_duplicate_scan_at
              ),
              updated_at=excluded.updated_at
            """,
            (
                row["venue_id"],
                row["name"],
                row["telegram_bot_token"],
                row["telegram_chat_id"],
                row["telegram_webhook_secret"],
                1 if row["active"] else 0,
                row["employee_alert_mode"],
                1 if row["employee_first_checkin"] else 0,
                row["product_line"],
                row["vision_backend"],
                row["hostai_slug"],
                json.dumps(policy_obj, ensure_ascii=False),
                row["last_duplicate_scan_at"],
                row["created_at"],
                row["updated_at"],
            ),
        )
        con.commit()
        con.close()
        return row

    def set_quality_policy(
        self, venue_id: str, quality_policy: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        import json

        venue_id = normalize_venue_id(venue_id)
        if not venue_id:
            return None
        now = time.time()
        # Sparse PATCH merges onto the current stored policy (and venue defaults).
        existing = self.get_venue(venue_id) or {}
        base = dict(DEFAULT_VENUE_QUALITY_POLICIES.get(venue_id) or {})
        base.update(normalize_quality_policy(existing.get("quality_policy")))
        base.update(normalize_quality_policy(quality_policy))
        policy_obj = normalize_quality_policy(base)
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection(self.COL_VENUES).document(venue_id)
            if not ref.get().exists:
                return None
            ref.update({"quality_policy": policy_obj, "updated_at": now})
            return self.get_venue(venue_id)
        con = self.users._sqlite()
        cur = con.execute(
            "UPDATE venues SET quality_policy_json=?, updated_at=? WHERE venue_id=?",
            (json.dumps(policy_obj, ensure_ascii=False), now, venue_id),
        )
        con.commit()
        ok = cur.rowcount > 0
        con.close()
        return self.get_venue(venue_id) if ok else None

    def seed_default_quality_policies(self, *, force: bool = False) -> dict[str, Any]:
        """Seed initial CV-audited quality_policy for target venues when absent."""
        seeded: list[str] = []
        skipped: list[str] = []
        missing: list[str] = []
        for vid, policy in DEFAULT_VENUE_QUALITY_POLICIES.items():
            existing = self.get_venue(vid)
            if not existing:
                missing.append(vid)
                continue
            current = existing.get("quality_policy") or {}
            if current and not force:
                skipped.append(vid)
                continue
            self.set_quality_policy(vid, policy)
            seeded.append(vid)
        return {"seeded": seeded, "skipped": skipped, "missing": missing}

    def set_last_duplicate_scan_at(
        self, venue_id: str, scanned_at: float | None = None
    ) -> dict[str, Any] | None:
        venue_id = normalize_venue_id(venue_id)
        if not venue_id:
            return None
        now = time.time()
        ts = float(scanned_at if scanned_at is not None else now)
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection(self.COL_VENUES).document(venue_id)
            if not ref.get().exists:
                return None
            ref.update({"last_duplicate_scan_at": ts, "updated_at": now})
            return self.get_venue(venue_id)
        con = self.users._sqlite()
        cur = con.execute(
            """
            UPDATE venues SET last_duplicate_scan_at=?, updated_at=? WHERE venue_id=?
            """,
            (ts, now, venue_id),
        )
        con.commit()
        ok = cur.rowcount > 0
        con.close()
        return self.get_venue(venue_id) if ok else None

    def _camera_from_doc(self, data: dict[str, Any], device_id: str = "") -> dict[str, Any]:
        out = dict(data)
        if device_id:
            out["device_id"] = data.get("device_id") or device_id
        out["capture"] = normalize_capture(data.get("capture"))
        return out

    def _camera_from_row(self, row: tuple[Any, ...]) -> dict[str, Any]:
        raw = row[6] if len(row) > 6 else "{}"
        try:
            parsed = json.loads(raw or "{}")
        except (TypeError, ValueError):
            parsed = {}
        return {
            "device_id": row[0],
            "venue_id": row[1],
            "label": row[2],
            "active": bool(row[3]),
            "created_at": row[4],
            "updated_at": row[5],
            "capture": normalize_capture(parsed),
        }

    def list_cameras(self, venue_id: str | None = None) -> list[dict[str, Any]]:
        if self.backend == "firestore" and self._fs is not None:
            query = self._fs.collection(self.COL_CAMERAS)
            if venue_id:
                query = query.where("venue_id", "==", normalize_venue_id(venue_id))
            rows = []
            for doc in query.stream():
                data = doc.to_dict() or {}
                rows.append(self._camera_from_doc(data, doc.id))
            rows.sort(key=lambda item: str(item.get("device_id")))
            return rows
        con = self.users._sqlite()
        cols = "device_id, venue_id, label, active, created_at, updated_at, capture_json"
        if venue_id:
            fetched = con.execute(
                f"SELECT {cols} FROM cameras WHERE venue_id=? ORDER BY device_id",
                (normalize_venue_id(venue_id),),
            ).fetchall()
        else:
            fetched = con.execute(
                f"SELECT {cols} FROM cameras ORDER BY venue_id, device_id"
            ).fetchall()
        con.close()
        return [self._camera_from_row(row) for row in fetched]

    def upsert_camera(
        self,
        *,
        device_id: str,
        venue_id: str,
        label: str = "",
        active: bool = True,
        capture: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        device_id = normalize_device_id(device_id)
        venue_id = normalize_venue_id(venue_id)
        if not device_id or not venue_id:
            raise ValueError("device_id and venue_id required")
        if device_id.startswith("(") and device_id.endswith(")"):
            raise ValueError("placeholder device id cannot be attached — use the real camera did")
        if self.get_venue(venue_id) is None:
            raise ValueError(f"venue not found: {venue_id}")
        now = time.time()
        row = {
            "device_id": device_id,
            "venue_id": venue_id,
            "label": (label or "").strip()[:120],
            "active": bool(active),
            "created_at": now,
            "updated_at": now,
        }
        existing = self.get_camera(device_id)
        if existing:
            row["created_at"] = float(existing.get("created_at") or now)
            for key, value in existing.items():
                if key not in row:
                    row[key] = value
        # A relabel that omits capture must keep the facts already stored.
        # Firestore set() replaces the document, so the field has to be copied here.
        row["capture"] = normalize_capture(
            capture if capture is not None else (existing or {}).get("capture")
        )
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection(self.COL_CAMERAS).document(device_id).set(row)
            self.clear_pending_device(device_id)
            return row
        con = self.users._sqlite()
        con.execute(
            """
            INSERT INTO cameras (
              device_id, venue_id, label, active, created_at, updated_at, capture_json
            )
            VALUES (?,?,?,?,?,?,?)
            ON CONFLICT(device_id) DO UPDATE SET
              venue_id=excluded.venue_id,
              label=excluded.label,
              active=excluded.active,
              updated_at=excluded.updated_at,
              capture_json=excluded.capture_json
            """,
            (
                row["device_id"],
                row["venue_id"],
                row["label"],
                1 if row["active"] else 0,
                row["created_at"],
                row["updated_at"],
                json.dumps(row["capture"], ensure_ascii=False),
            ),
        )
        con.commit()
        con.close()
        self.clear_pending_device(device_id)
        return row

    def get_camera(self, device_id: str) -> dict[str, Any] | None:
        device_id = normalize_device_id(device_id)
        if not device_id:
            return None
        if self.backend == "firestore" and self._fs is not None:
            doc = self._fs.collection(self.COL_CAMERAS).document(device_id).get()
            if not doc.exists:
                return None
            data = doc.to_dict() or {}
            return self._camera_from_doc(data, device_id)
        con = self.users._sqlite()
        row = con.execute(
            """
            SELECT device_id, venue_id, label, active, created_at, updated_at, capture_json
            FROM cameras WHERE device_id=?
            """,
            (device_id,),
        ).fetchone()
        con.close()
        if not row:
            return None
        return self._camera_from_row(row)

    def delete_camera(self, device_id: str) -> bool:
        device_id = normalize_device_id(device_id)
        if not device_id:
            return False
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection(self.COL_CAMERAS).document(device_id)
            if not ref.get().exists:
                return False
            ref.delete()
            return True
        con = self.users._sqlite()
        cur = con.execute("DELETE FROM cameras WHERE device_id=?", (device_id,))
        con.commit()
        con.close()
        return cur.rowcount > 0

    def resolve_venue_for_device(self, device_id: str) -> dict[str, Any] | None:
        camera = self.get_camera(device_id)
        if not camera or not camera.get("active", True):
            return None
        venue = self.get_venue(str(camera.get("venue_id") or ""))
        if not venue or not venue.get("active", True):
            return None
        return venue

    def touch_pending_device(
        self,
        device_id: str,
        *,
        source: str = "face-ingest",
        path: str = "",
    ) -> dict[str, Any] | None:
        """Record a device_id that hit the endpoint but is not mapped to a venue."""
        device_id = normalize_device_id(device_id)
        if not device_id:
            return None
        if self.get_camera(device_id) is not None:
            self.clear_pending_device(device_id)
            return None
        now = time.time()
        source = (source or "face-ingest").strip()[:80]
        path = (path or "").strip()[:200]
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection(self.COL_PENDING).document(device_id)
            doc = ref.get()
            if doc.exists:
                data = doc.to_dict() or {}
                row = {
                    "device_id": device_id,
                    "first_seen_at": float(data.get("first_seen_at") or now),
                    "last_seen_at": now,
                    "hit_count": int(data.get("hit_count") or 0) + 1,
                    "last_source": source,
                    "last_path": path or str(data.get("last_path") or ""),
                }
            else:
                row = {
                    "device_id": device_id,
                    "first_seen_at": now,
                    "last_seen_at": now,
                    "hit_count": 1,
                    "last_source": source,
                    "last_path": path,
                }
            ref.set(row)
            return row
        con = self.users._sqlite()
        existing = con.execute(
            "SELECT first_seen_at, hit_count, last_path FROM pending_devices WHERE device_id=?",
            (device_id,),
        ).fetchone()
        if existing:
            row = {
                "device_id": device_id,
                "first_seen_at": float(existing[0]),
                "last_seen_at": now,
                "hit_count": int(existing[1] or 0) + 1,
                "last_source": source,
                "last_path": path or str(existing[2] or ""),
            }
            con.execute(
                """
                UPDATE pending_devices
                SET last_seen_at=?, hit_count=?, last_source=?, last_path=?
                WHERE device_id=?
                """,
                (
                    row["last_seen_at"],
                    row["hit_count"],
                    row["last_source"],
                    row["last_path"],
                    device_id,
                ),
            )
        else:
            row = {
                "device_id": device_id,
                "first_seen_at": now,
                "last_seen_at": now,
                "hit_count": 1,
                "last_source": source,
                "last_path": path,
            }
            con.execute(
                """
                INSERT INTO pending_devices (
                  device_id, first_seen_at, last_seen_at, hit_count, last_source, last_path
                ) VALUES (?,?,?,?,?,?)
                """,
                (
                    device_id,
                    row["first_seen_at"],
                    row["last_seen_at"],
                    row["hit_count"],
                    row["last_source"],
                    row["last_path"],
                ),
            )
        con.commit()
        con.close()
        return row

    def list_pending_devices(
        self, mapped_device_ids: Iterable[str] | None = None
    ) -> list[dict[str, Any]]:
        """Devices that sent frames but belong to no venue yet.

        A caller that already holds the camera list passes its device ids, which
        saves one database read per pending device.
        """
        mapped = (
            None
            if mapped_device_ids is None
            else {normalize_device_id(str(item)) for item in mapped_device_ids}
        )

        def is_mapped(device_id: str) -> bool:
            if mapped is not None:
                return device_id in mapped
            return self.get_camera(device_id) is not None

        if self.backend == "firestore" and self._fs is not None:
            rows = []
            for doc in self._fs.collection(self.COL_PENDING).stream():
                data = doc.to_dict() or {}
                device_id = normalize_device_id(str(data.get("device_id") or doc.id))
                if not device_id:
                    continue
                if is_mapped(device_id):
                    self.clear_pending_device(device_id)
                    continue
                data["device_id"] = device_id
                rows.append(data)
            rows.sort(key=lambda item: float(item.get("last_seen_at") or 0), reverse=True)
            return rows
        con = self.users._sqlite()
        fetched = con.execute(
            """
            SELECT device_id, first_seen_at, last_seen_at, hit_count, last_source, last_path
            FROM pending_devices
            ORDER BY last_seen_at DESC
            """
        ).fetchall()
        con.close()
        rows = []
        for row in fetched:
            device_id = row[0]
            if is_mapped(device_id):
                self.clear_pending_device(device_id)
                continue
            rows.append(
                {
                    "device_id": device_id,
                    "first_seen_at": row[1],
                    "last_seen_at": row[2],
                    "hit_count": row[3],
                    "last_source": row[4],
                    "last_path": row[5],
                }
            )
        return rows

    def clear_pending_device(self, device_id: str) -> bool:
        device_id = normalize_device_id(device_id)
        if not device_id:
            return False
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection(self.COL_PENDING).document(device_id)
            if not ref.get().exists:
                return False
            ref.delete()
            return True
        con = self.users._sqlite()
        cur = con.execute("DELETE FROM pending_devices WHERE device_id=?", (device_id,))
        con.commit()
        con.close()
        return cur.rowcount > 0

    def clear_capture_event_pending_devices(self) -> int:
        """Drop pending rows that used per-event capture ids (filename stems), not serials."""
        removed = 0
        for row in list(self.list_pending_devices()):
            device_id = str(row.get("device_id") or "")
            if looks_like_capture_event_id(device_id) and self.clear_pending_device(device_id):
                removed += 1
        return removed

    def save_last_reject(
        self,
        *,
        venue_id: str,
        camera_id: str,
        reason: str,
        reasons: list[Any],
        metrics: dict[str, Any],
        filename: str,
        image_bytes: bytes | None,
        ts: float | None = None,
    ) -> dict[str, Any]:
        """Persist latest quality/no-face reject for admin monitoring (cross-instance)."""
        import base64
        import json

        def _jsonable(value: Any) -> Any:
            if isinstance(value, dict):
                return {str(k): _jsonable(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_jsonable(v) for v in value]
            if isinstance(value, bool) or value is None:
                return value
            if isinstance(value, (int, float, str)):
                # numpy scalars often subclass int/float — cast for Firestore.
                return value.item() if hasattr(value, "item") else value
            if hasattr(value, "item"):
                try:
                    return value.item()
                except Exception:
                    pass
            return str(value)

        now = float(ts if ts is not None else time.time())
        image = image_bytes or b""
        # Firestore doc limit ~1MiB; keep headroom for meta.
        encoded = ""
        if image and len(image) <= 700_000:
            encoded = base64.b64encode(image).decode("ascii")
        row = {
            "ts": now,
            "venue_id": venue_id or "",
            "camera_id": camera_id or "",
            "reason": reason or "",
            "reasons": [_jsonable(r) for r in (reasons or [])],
            "metrics": _jsonable(dict(metrics or {})),
            "filename": filename or "",
            "image_bytes": len(image),
            "has_image": bool(encoded),
            "image_b64": encoded,
        }
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection(self.COL_DEBUG).document(self.LAST_REJECT_DOC).set(row)
            return {k: v for k, v in row.items() if k != "image_b64"}
        con = self.users._sqlite()
        con.execute(
            """
            INSERT INTO last_reject (
              id, ts, venue_id, camera_id, reason, reasons_json, metrics_json,
              filename, image_bytes, image_b64
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              ts=excluded.ts,
              venue_id=excluded.venue_id,
              camera_id=excluded.camera_id,
              reason=excluded.reason,
              reasons_json=excluded.reasons_json,
              metrics_json=excluded.metrics_json,
              filename=excluded.filename,
              image_bytes=excluded.image_bytes,
              image_b64=excluded.image_b64
            """,
            (
                self.LAST_REJECT_DOC,
                now,
                row["venue_id"],
                row["camera_id"],
                row["reason"],
                json.dumps(row["reasons"], ensure_ascii=False),
                json.dumps(row["metrics"], ensure_ascii=False),
                row["filename"],
                row["image_bytes"],
                encoded,
            ),
        )
        con.commit()
        con.close()
        return {k: v for k, v in row.items() if k != "image_b64"}

    def get_last_reject(self, *, include_image: bool = False) -> dict[str, Any] | None:
        import base64
        import json

        if self.backend == "firestore" and self._fs is not None:
            doc = self._fs.collection(self.COL_DEBUG).document(self.LAST_REJECT_DOC).get()
            if not doc.exists:
                return None
            data = dict(doc.to_dict() or {})
            encoded = str(data.pop("image_b64", "") or "")
            data["has_image"] = bool(encoded) or bool(data.get("has_image"))
            if include_image and encoded:
                try:
                    data["image"] = base64.b64decode(encoded)
                except Exception:
                    data["image"] = b""
            return data
        con = self.users._sqlite()
        row = con.execute(
            """
            SELECT ts, venue_id, camera_id, reason, reasons_json, metrics_json,
                   filename, image_bytes, image_b64
            FROM last_reject WHERE id=?
            """,
            (self.LAST_REJECT_DOC,),
        ).fetchone()
        con.close()
        if not row:
            return None
        encoded = row[8] or ""
        data = {
            "ts": float(row[0]),
            "venue_id": row[1] or "",
            "camera_id": row[2] or "",
            "reason": row[3] or "",
            "reasons": json.loads(row[4] or "[]"),
            "metrics": json.loads(row[5] or "{}"),
            "filename": row[6] or "",
            "image_bytes": int(row[7] or 0),
            "has_image": bool(encoded),
        }
        if include_image and encoded:
            try:
                data["image"] = base64.b64decode(encoded)
            except Exception:
                data["image"] = b""
        return data

    def append_pipeline_event(
        self,
        *,
        venue_id: str,
        venue_name: str = "",
        camera_id: str = "",
        camera_label: str = "",
        filename: str = "",
        status: str = "",
        status_label: str = "",
        details: str = "",
        stages: dict[str, Any] | None = None,
        user_id: str = "",
        short_key: str = "",
        action: str = "",
        similarity: float | None = None,
        role: str = "",
        display_name: str = "",
        image_bytes: bytes | None = None,
        ts: float | None = None,
        keep: int = PIPELINE_FEED_LIMIT,
    ) -> dict[str, Any]:
        """Ring-buffer the last N pipeline frames for /admin debugging (per venue)."""
        import base64
        import json
        import uuid

        now = float(ts if ts is not None else time.time())
        event_id = str(uuid.uuid4())
        image = image_bytes or b""
        encoded = ""
        # Keep thumbs small so 10 docs stay cheap.
        if image and len(image) <= 220_000:
            encoded = base64.b64encode(image).decode("ascii")
        row = {
            "event_id": event_id,
            "ts": now,
            "venue_id": venue_id or "",
            "venue_name": venue_name or "",
            "camera_id": camera_id or "",
            "camera_label": camera_label or "",
            "filename": filename or "",
            "status": status or "",
            "status_label": status_label or status or "",
            "details": details or "",
            "stages": dict(stages or {}),
            "user_id": user_id or "",
            "short_key": short_key or "",
            "action": action or "",
            "similarity": None if similarity is None else float(similarity),
            "role": role or "",
            "display_name": display_name or "",
            "has_image": bool(encoded),
            "image_bytes": len(image),
        }
        if self.backend == "firestore" and self._fs is not None:
            payload = {**row, "image_b64": encoded}
            self._fs.collection(self.COL_PIPELINE_EVENTS).document(event_id).set(payload)
            # Trim older than keep for this venue (best-effort, client-side).
            try:
                all_docs = list(
                    self._fs.collection(self.COL_PIPELINE_EVENTS)
                    .where("venue_id", "==", venue_id)
                    .stream()
                )
                all_docs.sort(
                    key=lambda d: float((d.to_dict() or {}).get("ts") or 0),
                    reverse=True,
                )
                for doc in all_docs[max(int(keep), 1) :]:
                    doc.reference.delete()
            except Exception:
                pass
            return row

        con = self.users._sqlite()
        con.execute(
            """
            INSERT INTO pipeline_events (event_id, ts, venue_id, payload_json, image_b64)
            VALUES (?, ?, ?, ?, ?)
            """,
            (event_id, now, venue_id, json.dumps(row, ensure_ascii=False), encoded),
        )
        old = con.execute(
            """
            SELECT event_id FROM pipeline_events
            WHERE venue_id=?
            ORDER BY ts DESC
            LIMIT -1 OFFSET ?
            """,
            (venue_id, max(int(keep), 1)),
        ).fetchall()
        for (oid,) in old:
            con.execute("DELETE FROM pipeline_events WHERE event_id=?", (oid,))
        con.commit()
        con.close()
        return row

    def list_pipeline_events(
        self,
        venue_id: str,
        *,
        limit: int = PIPELINE_FEED_LIMIT,
        include_image: bool = False,
    ) -> list[dict[str, Any]]:
        import base64
        import json

        limit = max(1, min(int(limit), 20))
        if self.backend == "firestore" and self._fs is not None:
            try:
                docs = (
                    self._fs.collection(self.COL_PIPELINE_EVENTS)
                    .where("venue_id", "==", venue_id)
                    .order_by("ts", direction="DESCENDING")
                    .limit(limit)
                    .stream()
                )
                rows = [dict(doc.to_dict() or {}) for doc in docs]
            except Exception:
                rows = []
                for doc in self._fs.collection(self.COL_PIPELINE_EVENTS).where(
                    "venue_id", "==", venue_id
                ).stream():
                    rows.append(dict(doc.to_dict() or {}))
                rows.sort(key=lambda r: float(r.get("ts") or 0), reverse=True)
                rows = rows[:limit]
            out = []
            for data in rows:
                encoded = str(data.pop("image_b64", "") or "")
                data["has_image"] = bool(encoded) or bool(data.get("has_image"))
                if include_image and encoded:
                    try:
                        data["image"] = base64.b64decode(encoded)
                    except Exception:
                        data["image"] = b""
                out.append(data)
            return out

        con = self.users._sqlite()
        fetched = con.execute(
            """
            SELECT event_id, ts, payload_json, image_b64
            FROM pipeline_events
            WHERE venue_id=?
            ORDER BY ts DESC
            LIMIT ?
            """,
            (venue_id, limit),
        ).fetchall()
        con.close()
        out = []
        for event_id, ts, payload_json, encoded in fetched:
            try:
                data = json.loads(payload_json or "{}")
            except Exception:
                data = {}
            data["event_id"] = event_id
            data["ts"] = float(ts)
            data["has_image"] = bool(encoded)
            if include_image and encoded:
                try:
                    data["image"] = base64.b64decode(encoded)
                except Exception:
                    data["image"] = b""
            out.append(data)
        return out

    def get_pipeline_event(
        self, venue_id: str, event_id: str, *, include_image: bool = False
    ) -> dict[str, Any] | None:
        import base64
        import json

        if self.backend == "firestore" and self._fs is not None:
            doc = self._fs.collection(self.COL_PIPELINE_EVENTS).document(event_id).get()
            if not doc.exists:
                return None
            data = dict(doc.to_dict() or {})
            if str(data.get("venue_id") or "") != venue_id:
                return None
            encoded = str(data.pop("image_b64", "") or "")
            data["has_image"] = bool(encoded) or bool(data.get("has_image"))
            if include_image and encoded:
                try:
                    data["image"] = base64.b64decode(encoded)
                except Exception:
                    data["image"] = b""
            return data

        con = self.users._sqlite()
        row = con.execute(
            """
            SELECT event_id, ts, venue_id, payload_json, image_b64
            FROM pipeline_events WHERE event_id=? AND venue_id=?
            """,
            (event_id, venue_id),
        ).fetchone()
        con.close()
        if not row:
            return None
        try:
            data = json.loads(row[3] or "{}")
        except Exception:
            data = {}
        data["event_id"] = row[0]
        data["ts"] = float(row[1])
        data["venue_id"] = row[2]
        encoded = row[4] or ""
        data["has_image"] = bool(encoded)
        if include_image and encoded:
            try:
                data["image"] = base64.b64decode(encoded)
            except Exception:
                data["image"] = b""
        return data

    def save_last_event(
        self,
        *,
        venue_id: str,
        camera_id: str,
        user_id: str,
        action: str,
        similarity: float | None,
        filename: str,
        image_bytes: bytes | None,
        ts: float | None = None,
    ) -> dict[str, Any]:
        """Persist latest successful face create/match frame for /admin debugging."""
        import base64
        import json

        now = float(ts if ts is not None else time.time())
        image = image_bytes or b""
        encoded = ""
        if image and len(image) <= 700_000:
            encoded = base64.b64encode(image).decode("ascii")
        row = {
            "ts": now,
            "venue_id": venue_id or "",
            "camera_id": camera_id or "",
            "user_id": user_id or "",
            "action": action or "",
            "similarity": None if similarity is None else float(similarity),
            "filename": filename or "",
            "image_bytes": len(image),
            "has_image": bool(encoded),
            "image_b64": encoded,
        }
        doc_id = self._last_event_doc_id(venue_id)
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection(self.COL_DEBUG).document(doc_id).set(row)
            return {k: v for k, v in row.items() if k != "image_b64"}
        # sqlite fallback: reuse last_reject table shape via dedicated id
        con = self.users._sqlite()
        con.execute(
            """
            INSERT INTO last_reject (
              id, ts, venue_id, camera_id, reason, reasons_json, metrics_json,
              filename, image_bytes, image_b64
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              ts=excluded.ts,
              venue_id=excluded.venue_id,
              camera_id=excluded.camera_id,
              reason=excluded.reason,
              reasons_json=excluded.reasons_json,
              metrics_json=excluded.metrics_json,
              filename=excluded.filename,
              image_bytes=excluded.image_bytes,
              image_b64=excluded.image_b64
            """,
            (
                doc_id,
                now,
                row["venue_id"],
                row["camera_id"],
                row["action"],
                "[]",
                json.dumps(
                    {
                        "user_id": row["user_id"],
                        "similarity": row["similarity"],
                    },
                    ensure_ascii=False,
                ),
                row["filename"],
                row["image_bytes"],
                encoded,
            ),
        )
        con.commit()
        con.close()
        return {k: v for k, v in row.items() if k != "image_b64"}

    def get_last_event(self, venue_id: str, *, include_image: bool = False) -> dict[str, Any] | None:
        import base64
        import json

        doc_id = self._last_event_doc_id(venue_id)
        if self.backend == "firestore" and self._fs is not None:
            doc = self._fs.collection(self.COL_DEBUG).document(doc_id).get()
            if not doc.exists:
                return None
            data = dict(doc.to_dict() or {})
            encoded = str(data.pop("image_b64", "") or "")
            data["has_image"] = bool(encoded) or bool(data.get("has_image"))
            if include_image and encoded:
                try:
                    data["image"] = base64.b64decode(encoded)
                except Exception:
                    data["image"] = b""
            return data
        con = self.users._sqlite()
        row = con.execute(
            """
            SELECT ts, venue_id, camera_id, reason, reasons_json, metrics_json,
                   filename, image_bytes, image_b64
            FROM last_reject WHERE id=?
            """,
            (doc_id,),
        ).fetchone()
        con.close()
        if not row:
            return None
        encoded = row[8] or ""
        metrics = json.loads(row[5] or "{}")
        data = {
            "ts": float(row[0]),
            "venue_id": row[1] or "",
            "camera_id": row[2] or "",
            "action": row[3] or "",
            "user_id": str(metrics.get("user_id") or ""),
            "similarity": metrics.get("similarity"),
            "filename": row[6] or "",
            "image_bytes": int(row[7] or 0),
            "has_image": bool(encoded),
        }
        if include_image and encoded:
            try:
                data["image"] = base64.b64decode(encoded)
            except Exception:
                data["image"] = b""
        return data

    def put_telegram_media(
        self,
        image_bytes: bytes,
        *,
        ttl_sec: int | None = None,
    ) -> str:
        """Store a short-lived JPEG for Telegram sendPhoto-by-URL (multi-instance safe)."""
        import base64

        raw = bytes(image_bytes or b"")
        if not raw:
            raise ValueError("empty telegram media")
        if len(raw) > self.TG_MEDIA_MAX_BYTES:
            raise ValueError(f"telegram media too large: {len(raw)}")
        token = secrets.token_urlsafe(18)
        now = time.time()
        ttl = float(ttl_sec if ttl_sec is not None else self.TG_MEDIA_TTL_SEC)
        expires_at = now + max(60.0, ttl)
        encoded = base64.b64encode(raw).decode("ascii")
        row = {
            "token": token,
            "image_b64": encoded,
            "expires_at": expires_at,
            "created_at": now,
        }
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection(self.COL_TG_MEDIA).document(token).set(row)
            return token
        self.ensure_schema()
        con = self.users._sqlite()
        con.execute(
            """
            INSERT INTO tg_media (token, image_b64, expires_at, created_at)
            VALUES (?,?,?,?)
            """,
            (token, encoded, expires_at, now),
        )
        con.execute("DELETE FROM tg_media WHERE expires_at < ?", (now,))
        con.commit()
        con.close()
        return token

    def get_telegram_media(self, token: str) -> bytes | None:
        import base64

        key = str(token or "").strip()
        if not key or len(key) > 80:
            return None
        now = time.time()
        if self.backend == "firestore" and self._fs is not None:
            doc = self._fs.collection(self.COL_TG_MEDIA).document(key).get()
            if not doc.exists:
                return None
            data = doc.to_dict() or {}
            try:
                if float(data.get("expires_at") or 0) < now:
                    return None
                return base64.b64decode(str(data.get("image_b64") or ""))
            except Exception:
                return None
        self.ensure_schema()
        con = self.users._sqlite()
        row = con.execute(
            "SELECT image_b64, expires_at FROM tg_media WHERE token=?",
            (key,),
        ).fetchone()
        con.close()
        if not row:
            return None
        try:
            if float(row[1] or 0) < now:
                return None
            return base64.b64decode(str(row[0] or ""))
        except Exception:
            return None

    def _public_venue(self, data: dict[str, Any]) -> dict[str, Any]:
        token = str(data.get("telegram_bot_token") or "")
        mode = str(data.get("employee_alert_mode") or "all").strip().lower()
        if mode not in {"all", "guests", "off"}:
            mode = "all"
        last_scan = data.get("last_duplicate_scan_at")
        venue_id = str(data.get("venue_id") or "")
        product_line = normalize_product_line(data.get("product_line"), venue_id=venue_id)
        vision_backend = normalize_vision_backend(
            data.get("vision_backend"),
            product_line=product_line,
            venue_id=venue_id,
        )
        return {
            "venue_id": data.get("venue_id"),
            "name": data.get("name") or "",
            "product_line": product_line,
            "vision_backend": vision_backend,
            "hostai_slug": str(data.get("hostai_slug") or "").strip().lower(),
            "telegram_chat_id": data.get("telegram_chat_id") or "",
            "telegram_bot_token_set": bool(token.strip()),
            "telegram_webhook_secret_set": bool(str(data.get("telegram_webhook_secret") or "").strip()),
            "employee_alert_mode": mode,
            "employee_first_checkin": bool(data.get("employee_first_checkin")),
            "quality_policy": self._parse_quality_policy(data.get("quality_policy")),
            "active": bool(data.get("active", True)),
            "last_duplicate_scan_at": float(last_scan) if last_scan is not None else None,
            "created_at": data.get("created_at"),
            "updated_at": data.get("updated_at"),
        }
