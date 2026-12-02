from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import uuid
from typing import Any

from .venue_segments import storage_venue_id, venue_id_lookup_keys

LOG = logging.getLogger("sj-test-vision.store")

# In-process TTL cache for owner-dashboard analytics export (biggest /admin latency win).
_ANALYTICS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_ANALYTICS_CACHE_LOCK = threading.Lock()
_ANALYTICS_CACHE_TTL_SEC = float(os.getenv("ANALYTICS_CACHE_TTL_SEC", "90"))


def _analytics_cache_get(key: str) -> dict[str, Any] | None:
    now = time.time()
    with _ANALYTICS_CACHE_LOCK:
        hit = _ANALYTICS_CACHE.get(key)
        if not hit:
            return None
        expires_at, payload = hit
        if expires_at <= now:
            _ANALYTICS_CACHE.pop(key, None)
            return None
        return payload


def _analytics_cache_set(key: str, payload: dict[str, Any]) -> None:
    ttl = max(5.0, _ANALYTICS_CACHE_TTL_SEC)
    with _ANALYTICS_CACHE_LOCK:
        _ANALYTICS_CACHE[key] = (time.time() + ttl, payload)
        # Bound memory if many venues/since combos appear.
        if len(_ANALYTICS_CACHE) > 64:
            oldest = sorted(_ANALYTICS_CACHE.items(), key=lambda kv: kv[1][0])[:16]
            for dead_key, _ in oldest:
                _ANALYTICS_CACHE.pop(dead_key, None)


class UserStore:
    """Lightweight user profile store: user_id + role (employee|guest).

    backend=sqlite (default, fast local/Cloud Run volume or /tmp)
    backend=firestore (optional multi-instance shared state)
    """

    def __init__(
        self,
        backend: str = "sqlite",
        sqlite_path: str = "/tmp/sj-test-vision-users.db",
        firestore_project: str | None = None,
    ) -> None:
        self.backend = backend
        self.sqlite_path = sqlite_path
        self.firestore_project = firestore_project
        self.firestore_database = os.getenv("FIRESTORE_DATABASE", "").strip() or "(default)"
        self._fs = None

    def _sqlite(self) -> sqlite3.Connection:
        return sqlite3.connect(self.sqlite_path)

    def ensure_schema(self) -> None:
        if self.backend == "firestore":
            try:
                from google.cloud import firestore

                self._fs = firestore.Client(
                    project=self.firestore_project,
                    database=self.firestore_database,
                )
            except Exception as exc:
                LOG.warning("Firestore unavailable (%s); falling back to sqlite", exc)
                self.backend = "sqlite"
        if self.backend == "sqlite":
            con = sqlite3.connect(self.sqlite_path)
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                  venue_id TEXT NOT NULL,
                  user_id TEXT NOT NULL,
                  role TEXT NOT NULL DEFAULT 'visitor',
                  display_name TEXT NOT NULL DEFAULT '',
                  comment TEXT NOT NULL DEFAULT '',
                  short_key TEXT NOT NULL DEFAULT '',
                  created_at REAL NOT NULL,
                  updated_at REAL NOT NULL,
                  PRIMARY KEY (venue_id, user_id)
                )
                """
            )
            cols = {row[1] for row in con.execute("PRAGMA table_info(users)").fetchall()}
            if "display_name" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN display_name TEXT NOT NULL DEFAULT ''")
            if "comment" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN comment TEXT NOT NULL DEFAULT ''")
            if "short_key" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN short_key TEXT NOT NULL DEFAULT ''")
            if "merged_into" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN merged_into TEXT NOT NULL DEFAULT ''")
            if "last_face_b64" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN last_face_b64 TEXT NOT NULL DEFAULT ''")
            if "face_quality" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN face_quality REAL NOT NULL DEFAULT 0")
            if "gender" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN gender TEXT NOT NULL DEFAULT ''")
            if "age_range" not in cols:
                con.execute("ALTER TABLE users ADD COLUMN age_range TEXT NOT NULL DEFAULT ''")
            if "employee_alert_window_start" not in cols:
                con.execute(
                    "ALTER TABLE users ADD COLUMN employee_alert_window_start REAL NOT NULL DEFAULT 0"
                )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_users_venue_short ON users(venue_id, short_key)"
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS review_pairs (
                  pair_id TEXT PRIMARY KEY,
                  venue_id TEXT NOT NULL,
                  user_a TEXT NOT NULL,
                  user_b TEXT NOT NULL,
                  score REAL NOT NULL,
                  status TEXT NOT NULL DEFAULT 'pending',
                  created_at REAL NOT NULL,
                  updated_at REAL NOT NULL
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_review_venue_status ON review_pairs(venue_id, status)"
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                  audit_id TEXT PRIMARY KEY,
                  venue_id TEXT NOT NULL,
                  action TEXT NOT NULL,
                  actor TEXT NOT NULL DEFAULT '',
                  detail_json TEXT NOT NULL DEFAULT '{}',
                  created_at REAL NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS visits (
                  visit_id TEXT PRIMARY KEY,
                  venue_id TEXT NOT NULL,
                  user_id TEXT NOT NULL,
                  camera_id TEXT,
                  device_id TEXT,
                  action TEXT NOT NULL,
                  similarity REAL,
                  external_event_id TEXT,
                  seen_at REAL NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_visits_event
                ON visits(venue_id, external_event_id)
                WHERE external_event_id IS NOT NULL AND external_event_id != ''
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_visits_venue_seen ON visits(venue_id, seen_at)"
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS telegram_prompts (
                  chat_id TEXT NOT NULL,
                  prompt_message_id INTEGER NOT NULL,
                  venue_id TEXT NOT NULL,
                  user_id TEXT NOT NULL,
                  field TEXT NOT NULL,
                  card_message_id INTEGER,
                  created_at REAL NOT NULL,
                  PRIMARY KEY (chat_id, prompt_message_id)
                )
                """
            )
            # HostAI FaceEmployeeLink → /admin staff slice (employee_id may equal face_id on retail).
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS face_employee_links (
                  venue_id TEXT NOT NULL,
                  face_id TEXT NOT NULL,
                  employee_id TEXT NOT NULL,
                  display_name TEXT NOT NULL DEFAULT '',
                  is_active INTEGER NOT NULL DEFAULT 1,
                  created_at REAL NOT NULL,
                  updated_at REAL NOT NULL,
                  PRIMARY KEY (venue_id, face_id)
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_face_emp_venue_emp "
                "ON face_employee_links(venue_id, employee_id)"
            )
            con.commit()
            con.close()

    @property
    def firestore_client(self) -> Any:
        return self._fs

    def ping(self) -> dict[str, Any]:
        return {"ok": True, "backend": self.backend, "database": self.firestore_database if self.backend == "firestore" else "sqlite"}

    @staticmethod
    def _short_key(user_id: str) -> str:
        return (user_id or "").replace("-", "").strip().lower()[:8]

    def _normalize_user(self, data: dict[str, Any]) -> dict[str, Any]:
        data.setdefault("display_name", "")
        data.setdefault("comment", "")
        data.setdefault("merged_into", "")
        data.setdefault("last_face_b64", "")
        data.setdefault("face_quality", 0.0)
        data.setdefault("gender", "")
        data.setdefault("age_range", "")
        data.setdefault("employee_alert_window_start", 0.0)
        try:
            data["face_quality"] = float(data.get("face_quality") or 0.0)
        except (TypeError, ValueError):
            data["face_quality"] = 0.0
        try:
            data["employee_alert_window_start"] = float(
                data.get("employee_alert_window_start") or 0.0
            )
        except (TypeError, ValueError):
            data["employee_alert_window_start"] = 0.0
        gender = str(data.get("gender") or "").strip().lower()
        data["gender"] = gender if gender in {"male", "female"} else ""
        data["age_range"] = str(data.get("age_range") or "").strip()
        role = str(data.get("role") or "visitor")
        if role == "guest":
            role = "visitor"
        data["role"] = role
        data["short_key"] = str(data.get("short_key") or self._short_key(str(data.get("user_id") or "")))
        return data

    _USER_SELECT = (
        "venue_id, user_id, role, display_name, comment, short_key, "
        "created_at, updated_at, merged_into, last_face_b64, "
        "face_quality, gender, age_range, employee_alert_window_start"
    )

    def _row_user(self, row: tuple[Any, ...]) -> dict[str, Any]:
        return self._normalize_user(
            {
                "venue_id": row[0],
                "user_id": row[1],
                "role": row[2],
                "display_name": row[3] or "",
                "comment": row[4] or "",
                "short_key": row[5] or "",
                "created_at": row[6],
                "updated_at": row[7],
                "merged_into": (row[8] if len(row) > 8 else "") or "",
                "last_face_b64": (row[9] if len(row) > 9 else "") or "",
                "face_quality": (row[10] if len(row) > 10 else 0) or 0,
                "gender": (row[11] if len(row) > 11 else "") or "",
                "age_range": (row[12] if len(row) > 12 else "") or "",
                "employee_alert_window_start": (row[13] if len(row) > 13 else 0) or 0,
            }
        )

    @staticmethod
    def _user_doc_ids(venue_id: str, user_id: str) -> list[str]:
        """Canonical underscore id first; colon id is a legacy import alias."""
        vid = str(venue_id or "").strip()
        uid = str(user_id or "").strip()
        if not vid or not uid:
            return []
        out = [f"{vid}_{uid}", f"{vid}:{uid}"]
        return out

    @staticmethod
    def _merge_user_docs(*rows: dict[str, Any] | None) -> dict[str, Any] | None:
        """Prefer non-empty labels / richer face when alias docs disagree."""
        merged: dict[str, Any] | None = None
        for row in rows:
            if not row:
                continue
            data = dict(row)
            if merged is None:
                merged = data
                continue
            for key in (
                "display_name",
                "comment",
                "last_face_b64",
                "gender",
                "age_range",
                "short_key",
            ):
                if not str(merged.get(key) or "").strip() and str(data.get(key) or "").strip():
                    merged[key] = data.get(key)
            # Keep employee if either alias is staff.
            if str(data.get("role") or "") == "employee":
                merged["role"] = "employee"
            try:
                if float(data.get("face_quality") or 0) > float(merged.get("face_quality") or 0):
                    merged["face_quality"] = data.get("face_quality")
                    if str(data.get("last_face_b64") or "").strip():
                        merged["last_face_b64"] = data.get("last_face_b64")
            except (TypeError, ValueError):
                pass
            try:
                if float(data.get("updated_at") or 0) > float(merged.get("updated_at") or 0):
                    merged["updated_at"] = data.get("updated_at")
            except (TypeError, ValueError):
                pass
        return merged

    def get(self, venue_id: str, user_id: str) -> dict[str, Any] | None:
        for vid in venue_id_lookup_keys(venue_id):
            row = self._get_exact(vid, user_id)
            if row is not None:
                return row
        return None

    def _get_exact(self, venue_id: str, user_id: str) -> dict[str, Any] | None:
        uid = str(user_id or "").strip()
        vid = str(venue_id or "").strip()
        if self.backend == "firestore" and self._fs is not None:
            found: list[dict[str, Any]] = []
            for doc_id in self._user_doc_ids(vid, uid):
                doc = self._fs.collection("sj_test_vision_users").document(doc_id).get()
                if not doc.exists:
                    continue
                found.append(self._normalize_user(doc.to_dict() or {}))
            merged = self._merge_user_docs(*found)
            if merged is None:
                return None
            # HostAI / legacy imports often omit user_id inside the doc body —
            # the id lives only in the document name. Always rehydrate it so
            # /admin face URLs never become /users/null/face.jpg.
            merged["user_id"] = uid
            merged["venue_id"] = vid or str(merged.get("venue_id") or "")
            if not str(merged.get("short_key") or "").strip():
                merged["short_key"] = self._short_key(uid)
            return self._normalize_user(merged)
        con = sqlite3.connect(self.sqlite_path)
        row = con.execute(
            f"SELECT {self._USER_SELECT} FROM users WHERE venue_id=? AND user_id=?",
            (vid, uid),
        ).fetchone()
        con.close()
        if not row:
            return None
        return self._row_user(row)

    def upsert(self, venue_id: str, user_id: str, role: str = "visitor") -> dict[str, Any]:
        now = time.time()
        existing = self.get(venue_id, user_id)
        if existing:
            return existing
        # Keep writing under the pre-cutover storage id so gallery/users stay unified.
        venue_id = storage_venue_id(venue_id)
        if role == "guest":
            role = "visitor"
        row = {
            "venue_id": venue_id,
            "user_id": user_id,
            "role": role,
            "display_name": "",
            "comment": "",
            "short_key": self._short_key(user_id),
            "merged_into": "",
            "last_face_b64": "",
            "face_quality": 0.0,
            "gender": "",
            "age_range": "",
            "employee_alert_window_start": 0.0,
            "created_at": now,
            "updated_at": now,
        }
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection("sj_test_vision_users").document(f"{venue_id}_{user_id}").set(row)
            return row
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            """
            INSERT OR IGNORE INTO users (
              venue_id, user_id, role, display_name, comment, short_key,
              created_at, updated_at, merged_into, last_face_b64,
              face_quality, gender, age_range, employee_alert_window_start
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (venue_id, user_id, role, "", "", row["short_key"], now, now, "", "", 0.0, "", "", 0.0),
        )
        con.commit()
        con.close()
        return self.get(venue_id, user_id) or row

    def find_by_short_key(self, venue_id: str, key: str) -> dict[str, Any] | None:
        key = (key or "").replace("-", "").strip().lower()[:8]
        if not key:
            return None
        if self.backend == "firestore" and self._fs is not None:
            docs = (
                self._fs.collection("sj_test_vision_users")
                .where("venue_id", "==", venue_id)
                .where("short_key", "==", key)
                .limit(1)
                .stream()
            )
            found: dict[str, Any] | None = None
            for doc in docs:
                data = self._normalize_user(doc.to_dict() or {})
                # Prefer a live row, but return a merged one so callers can follow it.
                if not data.get("merged_into"):
                    return data
                found = data
            if found:
                return found
            for doc in self._fs.collection("sj_test_vision_users").where("venue_id", "==", venue_id).stream():
                data = self._normalize_user(doc.to_dict() or {})
                if data.get("short_key") == key:
                    if not data.get("merged_into"):
                        return data
                    found = data
            return found
        con = sqlite3.connect(self.sqlite_path)
        row = con.execute(
            f"""
            SELECT {self._USER_SELECT}
            FROM users WHERE venue_id=? AND short_key=?
            ORDER BY CASE WHEN IFNULL(merged_into,'')='' THEN 0 ELSE 1 END
            LIMIT 1
            """,
            (venue_id, key),
        ).fetchone()
        con.close()
        if not row:
            return None
        return self._row_user(row)

    def find_by_user_id_prefix(self, venue_id: str, prefix: str) -> dict[str, Any] | None:
        """Find a profile whose user id starts with an 8-hex Telegram key.

        HoReCa cards print ``guest_id[:8]``. Legacy imports sometimes store a
        different ``short_key``, so short-key search alone misses them.
        """
        raw = (prefix or "").replace("-", "").strip().lower()[:8]
        if len(raw) < 8 or any(ch not in "0123456789abcdef" for ch in raw):
            return None
        upper = raw[:-1] + chr(ord(raw[-1]) + 1)
        if self.backend == "firestore" and self._fs is not None:
            docs = (
                self._fs.collection("sj_test_vision_users")
                .where("user_id", ">=", raw)
                .where("user_id", "<", upper)
                .limit(8)
                .stream()
            )
            found: dict[str, Any] | None = None
            for doc in docs:
                data = self._normalize_user(doc.to_dict() or {})
                if str(data.get("venue_id") or "") != venue_id:
                    continue
                uid = str(data.get("user_id") or "").replace("-", "").lower()
                if not uid.startswith(raw):
                    continue
                if not data.get("merged_into"):
                    return data
                found = data
            return found
        con = sqlite3.connect(self.sqlite_path)
        row = con.execute(
            f"""
            SELECT {self._USER_SELECT}
            FROM users
            WHERE venue_id=? AND REPLACE(user_id, '-', '') LIKE ?
            ORDER BY CASE WHEN IFNULL(merged_into,'')='' THEN 0 ELSE 1 END
            LIMIT 1
            """,
            (venue_id, raw + "%"),
        ).fetchone()
        con.close()
        if not row:
            return None
        return self._row_user(row)

    def set_role(self, venue_id: str, user_id: str, role: str) -> dict[str, Any] | None:
        existing = self.get(venue_id, user_id)
        if not existing:
            return None
        now = time.time()
        if role == "guest":
            role = "visitor"
        if self.backend == "firestore" and self._fs is not None:
            self._patch_user_aliases(venue_id, user_id, {"role": role, "updated_at": now})
            updated = self.get(venue_id, user_id)
        else:
            con = sqlite3.connect(self.sqlite_path)
            con.execute(
                "UPDATE users SET role=?, updated_at=? WHERE venue_id=? AND user_id=?",
                (role, now, venue_id, user_id),
            )
            con.commit()
            con.close()
            updated = self.get(venue_id, user_id)
        if role == "employee" and updated is not None:
            try:
                self.upsert_face_employee_link(
                    venue_id,
                    user_id,
                    user_id,
                    display_name=str(updated.get("display_name") or ""),
                    is_active=True,
                )
            except Exception as exc:
                LOG.warning("face_employee_link upsert failed: %s", exc)
        return updated

    def set_profile(
        self,
        venue_id: str,
        user_id: str,
        *,
        display_name: str | None = None,
        comment: str | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get(venue_id, user_id)
        if not existing:
            return None
        name = existing.get("display_name") or "" if display_name is None else display_name.strip()[:80]
        note = existing.get("comment") or "" if comment is None else comment.strip()[:500]
        now = time.time()
        if self.backend == "firestore" and self._fs is not None:
            patch = {"display_name": name, "comment": note, "updated_at": now}
            # Canonical underscore id; also refresh legacy colon import aliases when present.
            for vid in venue_id_lookup_keys(venue_id):
                coll = self._fs.collection("sj_test_vision_users")
                coll.document(f"{vid}_{user_id}").set(patch, merge=True)
                legacy = coll.document(f"{vid}:{user_id}")
                if legacy.get().exists:
                    legacy.set(patch, merge=True)
            return self.get(venue_id, user_id)
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            "UPDATE users SET display_name=?, comment=?, updated_at=? WHERE venue_id=? AND user_id=?",
            (name, note, now, venue_id, user_id),
        )
        con.commit()
        con.close()
        return self.get(venue_id, user_id)

    def find_user(self, user_id: str) -> dict[str, Any] | None:
        if self.backend == "firestore" and self._fs is not None:
            docs = (
                self._fs.collection("sj_test_vision_users")
                .where("user_id", "==", user_id)
                .limit(1)
                .stream()
            )
            for doc in docs:
                return self._normalize_user(doc.to_dict() or {})
            return None
        con = sqlite3.connect(self.sqlite_path)
        row = con.execute(
            f"""
            SELECT {self._USER_SELECT}
            FROM users WHERE user_id=? ORDER BY updated_at DESC LIMIT 1
            """,
            (user_id,),
        ).fetchone()
        con.close()
        if not row:
            return None
        return self._row_user(row)

    def record_visit(
        self,
        *,
        venue_id: str,
        user_id: str,
        camera_id: str | None,
        device_id: str | None,
        action: str,
        similarity: float | None,
        external_event_id: str | None,
        seen_at: float | None = None,
    ) -> bool:
        """Store one entrance observation. The same external event is stored once."""
        event_id = (external_event_id or "").strip() or None
        now = time.time() if seen_at is None else seen_at
        visit_id = str(uuid.uuid4())
        if self.backend == "firestore" and self._fs is not None:
            coll = self._fs.collection("sj_test_vision_visits")
            doc_id = visit_id
            if event_id:
                doc_id = f"{venue_id}_{event_id}"[:700]
                existing = coll.document(doc_id).get()
                if existing.exists:
                    # HoReCa merge may rewrite guest_id under the same vmga:{id}.
                    # Keep the historical visit row; move it onto the survivor.
                    data = existing.to_dict() or {}
                    if str(data.get("user_id") or "") != str(user_id):
                        existing.reference.update({"user_id": user_id})
                        return True
                    return False
            coll.document(doc_id).set(
                {
                    "visit_id": visit_id,
                    "venue_id": venue_id,
                    "user_id": user_id,
                    "camera_id": camera_id or "",
                    "device_id": device_id or "",
                    "action": action,
                    "similarity": similarity,
                    "external_event_id": event_id or "",
                    "seen_at": now,
                }
            )
            return True
        con = sqlite3.connect(self.sqlite_path)
        try:
            con.execute(
                """
                INSERT INTO visits (
                  visit_id, venue_id, user_id, camera_id, device_id, action,
                  similarity, external_event_id, seen_at
                ) VALUES (?,?,?,?,?,?,?,?,?)
                """,
                (
                    visit_id,
                    venue_id,
                    user_id,
                    camera_id,
                    device_id,
                    action,
                    similarity,
                    event_id,
                    now,
                ),
            )
            con.commit()
        except sqlite3.IntegrityError:
            if event_id:
                cur = con.execute(
                    """
                    SELECT user_id FROM visits
                    WHERE venue_id=? AND external_event_id=?
                    LIMIT 1
                    """,
                    (venue_id, event_id),
                )
                row = cur.fetchone()
                if row and str(row[0] or "") != str(user_id):
                    con.execute(
                        """
                        UPDATE visits SET user_id=?
                        WHERE venue_id=? AND external_event_id=?
                        """,
                        (user_id, venue_id, event_id),
                    )
                    con.commit()
                    return True
            return False
        finally:
            con.close()
        return True

    def visitor_analytics(
        self,
        venue_id: str,
        *,
        since: float | None = None,
        device_id: str | None = None,
    ) -> dict[str, Any]:
        cache_key = (
            f"va|{venue_id}|{float(since) if since is not None else ''}|{device_id or ''}"
        )
        cached = _analytics_cache_get(cache_key)
        if cached is not None:
            return cached

        rows = self._load_visit_rows(venue_id, since=since, device_id=device_id)
        grouped: dict[str, dict[str, Any]] = {}
        seen_lists: dict[str, list[float]] = {}
        for item in rows:
            user_id = str(item.get("user_id") or "")
            if not user_id:
                continue
            seen = float(item.get("seen_at") or 0)
            seen_lists.setdefault(user_id, []).append(seen)
            bucket = grouped.setdefault(
                user_id,
                {
                    "user_id": user_id,
                    "visit_count": 0,
                    "first_seen": seen,
                    "last_seen": seen,
                    "last_camera_id": item.get("camera_id") or "",
                    "last_device_id": item.get("device_id") or "",
                },
            )
            bucket["visit_count"] += 1
            if seen and (not bucket["first_seen"] or seen < float(bucket["first_seen"])):
                bucket["first_seen"] = seen
            if seen >= float(bucket["last_seen"] or 0):
                bucket["last_seen"] = seen
                bucket["last_camera_id"] = item.get("camera_id") or ""
                bucket["last_device_id"] = item.get("device_id") or ""

        # One venue user scan instead of N× get() (was ~1s×guest-count on Cloud Run).
        profiles = self._profiles_by_user(venue_id)

        visitors = []
        for user_id, bucket in grouped.items():
            profile = profiles.get(user_id) or self.get(venue_id, user_id) or {}
            if profile.get("merged_into"):
                continue
            created_at = float(profile.get("created_at") or 0)
            first_visit = float(bucket["first_seen"] or 0)
            candidates = [t for t in (created_at, first_visit) if t > 0]
            first_seen = min(candidates) if candidates else first_visit
            ats = sorted(t for t in seen_lists.get(user_id, []) if t > 0)
            visitors.append(
                {
                    "user_id": user_id,
                    "display_name": profile.get("display_name") or "",
                    "comment": profile.get("comment") or "",
                    "role": profile.get("role") or "guest",
                    "short_key": profile.get("short_key") or "",
                    "visit_count": bucket["visit_count"],
                    "first_seen": first_seen,
                    "created_at": created_at or None,
                    "last_seen": bucket["last_seen"],
                    "last_camera_id": bucket["last_camera_id"],
                    "last_device_id": bucket["last_device_id"],
                    "has_face": bool(str(profile.get("last_face_b64") or "").strip()),
                    "gender": profile.get("gender") or "",
                    "age_range": profile.get("age_range") or "",
                    "seen_ats": ats,
                }
            )
        visitors.sort(key=lambda item: float(item["last_seen"] or 0), reverse=True)
        payload = {
            "venue_id": venue_id,
            "unique_visitors": len(visitors),
            "visits": len(rows),
            "visitors": visitors,
        }
        _analytics_cache_set(cache_key, payload)
        return payload

    def _load_visit_rows(
        self,
        venue_id: str,
        *,
        since: float | None = None,
        device_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if self.backend == "firestore" and self._fs is not None:
            query = self._fs.collection("sj_test_vision_visits").where(
                "venue_id", "==", venue_id
            )
            # Prefer server-side range when since is set (needs composite index).
            used_range = False
            if since is not None:
                try:
                    query = query.where("seen_at", ">=", float(since))
                    used_range = True
                except Exception:
                    used_range = False
            rows: list[dict[str, Any]] = []
            try:
                stream = query.stream()
                for doc in stream:
                    item = doc.to_dict() or {}
                    if (not used_range) and since is not None and float(item.get("seen_at") or 0) < float(since):
                        continue
                    if device_id and (item.get("device_id") or "") != device_id:
                        continue
                    rows.append(item)
                return rows
            except Exception as exc:
                # Missing composite index → fall back to venue-only scan + Python filter.
                LOG.warning(
                    "visit range query failed venue=%s since=%s: %s — falling back",
                    venue_id,
                    since,
                    exc,
                )
                rows = []
                for doc in (
                    self._fs.collection("sj_test_vision_visits")
                    .where("venue_id", "==", venue_id)
                    .stream()
                ):
                    item = doc.to_dict() or {}
                    if since is not None and float(item.get("seen_at") or 0) < float(since):
                        continue
                    if device_id and (item.get("device_id") or "") != device_id:
                        continue
                    rows.append(item)
                return rows

        con = sqlite3.connect(self.sqlite_path)
        sql = """
            SELECT user_id, camera_id, device_id, action, similarity, seen_at
            FROM visits WHERE venue_id=?
        """
        params: list[Any] = [venue_id]
        if since is not None:
            sql += " AND seen_at>=?"
            params.append(since)
        if device_id:
            sql += " AND device_id=?"
            params.append(device_id)
        fetched = con.execute(sql, params).fetchall()
        con.close()
        return [
            {
                "user_id": row[0],
                "camera_id": row[1],
                "device_id": row[2],
                "action": row[3],
                "similarity": row[4],
                "seen_at": row[5],
            }
            for row in fetched
        ]

    def _profiles_by_user(self, venue_id: str) -> dict[str, dict[str, Any]]:
        """Map user_id → profile for one venue (single Firestore/sqlite pass)."""
        out: dict[str, dict[str, Any]] = {}
        if self.backend == "firestore" and self._fs is not None:
            try:
                for doc in (
                    self._fs.collection("sj_test_vision_users")
                    .where("venue_id", "==", venue_id)
                    .stream()
                ):
                    data = self._normalize_user(doc.to_dict() or {})
                    uid = str(data.get("user_id") or "")
                    if uid:
                        out[uid] = data
            except Exception:
                LOG.exception("profiles_by_user failed venue=%s", venue_id)
            return out
        con = sqlite3.connect(self.sqlite_path)
        fetched = con.execute(
            f"SELECT {self._USER_SELECT} FROM users WHERE venue_id=?",
            (venue_id,),
        ).fetchall()
        con.close()
        for row in fetched:
            data = self._row_user(row)
            uid = str(data.get("user_id") or "")
            if uid:
                out[uid] = data
        return out

    def analytics_export(
        self,
        venue_id: str,
        *,
        since: float | None = None,
    ) -> dict[str, Any]:
        """Flat guests + visits for owner dashboard adapters."""
        report = self.visitor_analytics(venue_id, since=since)
        visits_out: list[dict[str, Any]] = []
        for visitor in report.get("visitors") or []:
            uid = str(visitor.get("user_id") or "")
            for idx, ts in enumerate(visitor.get("seen_ats") or []):
                visits_out.append(
                    {
                        "visit_id": f"{uid}_{idx}_{int(float(ts))}",
                        "user_id": uid,
                        "seen_at": float(ts),
                    }
                )
        guests = [
            {
                "user_id": v["user_id"],
                "display_name": v.get("display_name") or "",
                "comment": v.get("comment") or "",
                "role": v.get("role") or "guest",
                "short_key": v.get("short_key") or "",
                "first_seen": v.get("first_seen"),
                "created_at": v.get("created_at"),
                "last_seen": v.get("last_seen"),
                "visit_count": v.get("visit_count") or 0,
                "has_face": bool(v.get("has_face")),
                "gender": v.get("gender") or "",
                "age_range": v.get("age_range") or "",
            }
            for v in (report.get("visitors") or [])
        ]
        return {
            "venue_id": venue_id,
            "guests": guests,
            "visits": visits_out,
            "unique_visitors": report.get("unique_visitors") or 0,
            "visit_count": report.get("visits") or 0,
        }

    def footfall_windows(self, venue_id: str, *, now_ts: float | None = None, tz_name: str = "Asia/Almaty") -> dict[str, Any]:
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo

        from .flow_stats import count_day_start

        zone = ZoneInfo(tz_name)
        # Count day opens at 06:00, not midnight. See flow_stats.COUNT_DAY_START_HOUR.
        today_start = count_day_start(now_ts, zone)
        yesterday_start = today_start - timedelta(days=1)
        week_start = today_start - timedelta(days=6)

        def window(start: datetime, end: datetime) -> dict[str, Any]:
            return self._footfall_count(venue_id, start.timestamp(), end.timestamp())

        return {
            "venue_id": venue_id,
            "tz": tz_name,
            "today": window(today_start, today_start + timedelta(days=1)),
            "yesterday": window(yesterday_start, today_start),
            "week": window(week_start, today_start + timedelta(days=1)),
        }

    def _footfall_count(self, venue_id: str, since: float, until: float) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        if self.backend == "firestore" and self._fs is not None:
            for doc in self._fs.collection("sj_test_vision_visits").where("venue_id", "==", venue_id).stream():
                item = doc.to_dict() or {}
                seen = float(item.get("seen_at") or 0)
                if since <= seen < until:
                    rows.append(item)
        else:
            con = sqlite3.connect(self.sqlite_path)
            fetched = con.execute(
                """
                SELECT user_id, action, seen_at FROM visits
                WHERE venue_id=? AND seen_at>=? AND seen_at<?
                """,
                (venue_id, since, until),
            ).fetchall()
            con.close()
            rows = [{"user_id": r[0], "action": r[1], "seen_at": r[2]} for r in fetched]
        seen_ids: set[str] = set()
        active_uniq: list[str] = []
        for item in rows:
            uid = str(item.get("user_id") or "")
            if not uid or uid in seen_ids:
                continue
            seen_ids.add(uid)
            profile = self.get(venue_id, uid) or {}
            if profile.get("merged_into"):
                continue
            active_uniq.append(uid)
        visitor_unique = 0
        employee_unique = 0
        unnamed = 0
        for uid in active_uniq:
            profile = self.get(venue_id, uid) or {}
            if str(profile.get("role") or "") == "employee":
                employee_unique += 1
            else:
                visitor_unique += 1
                if not str(profile.get("display_name") or "").strip():
                    unnamed += 1
        return {
            "unique_total": visitor_unique + employee_unique,
            "visitor_unique": visitor_unique,
            "employee_unique": employee_unique,
            "detections": len(rows),
            "unnamed": unnamed,
        }

    def list_active_users(self, venue_id: str, limit: int = 200) -> list[dict[str, Any]]:
        if self.backend == "firestore" and self._fs is not None:
            rows = []
            for doc in self._fs.collection("sj_test_vision_users").where("venue_id", "==", venue_id).stream():
                data = self._normalize_user(doc.to_dict() or {})
                if data.get("merged_into"):
                    continue
                rows.append(data)
            rows.sort(key=lambda item: float(item.get("updated_at") or 0), reverse=True)
            return rows[:limit]
        con = sqlite3.connect(self.sqlite_path)
        fetched = con.execute(
            f"""
            SELECT {self._USER_SELECT}
            FROM users WHERE venue_id=? AND IFNULL(merged_into,'')=''
            ORDER BY updated_at DESC LIMIT ?
            """,
            (venue_id, limit),
        ).fetchall()
        con.close()
        return [self._row_user(row) for row in fetched]

    def list_employee_users(self, venue_id: str, limit: int = 500) -> list[dict[str, Any]]:
        """All active role=employee profiles for a venue (not truncated by recent visitors)."""
        limit = max(1, min(int(limit), 2000))
        if self.backend == "firestore" and self._fs is not None:
            rows: list[dict[str, Any]] = []
            # Prefer equality filter when the composite index exists; fall back to venue scan.
            try:
                stream = (
                    self._fs.collection("sj_test_vision_users")
                    .where("venue_id", "==", venue_id)
                    .where("role", "==", "employee")
                    .stream()
                )
                for doc in stream:
                    data = self._normalize_user(doc.to_dict() or {})
                    if data.get("merged_into"):
                        continue
                    rows.append(data)
            except Exception:
                LOG.warning(
                    "list_employee_users role filter failed venue=%s — scanning venue users",
                    venue_id,
                    exc_info=True,
                )
                for doc in (
                    self._fs.collection("sj_test_vision_users")
                    .where("venue_id", "==", venue_id)
                    .stream()
                ):
                    data = self._normalize_user(doc.to_dict() or {})
                    if data.get("merged_into"):
                        continue
                    if str(data.get("role") or "") != "employee":
                        continue
                    rows.append(data)
            # Dedupe alias docs (underscore + colon) for the same user_id.
            by_uid: dict[str, dict[str, Any]] = {}
            for row in rows:
                uid = str(row.get("user_id") or "").strip()
                if not uid:
                    continue
                prev = by_uid.get(uid)
                by_uid[uid] = self._merge_user_docs(prev, row) or row
                by_uid[uid]["role"] = "employee"
            rows = list(by_uid.values())
            rows.sort(key=lambda item: float(item.get("updated_at") or 0), reverse=True)
            return rows[:limit]
        con = sqlite3.connect(self.sqlite_path)
        fetched = con.execute(
            f"""
            SELECT {self._USER_SELECT}
            FROM users
            WHERE venue_id=? AND IFNULL(merged_into,'')='' AND role=?
            ORDER BY updated_at DESC LIMIT ?
            """,
            (venue_id, "employee", limit),
        ).fetchall()
        con.close()
        return [self._row_user(row) for row in fetched]

    def upsert_face_employee_link(
        self,
        venue_id: str,
        face_id: str,
        employee_id: str,
        *,
        display_name: str = "",
        is_active: bool = True,
    ) -> dict[str, Any]:
        """Mirror HostAI FaceEmployeeLink for /admin staff identity list."""

        now = time.time()
        face_id = str(face_id or "").strip()
        employee_id = str(employee_id or "").strip() or face_id
        display_name = str(display_name or "").strip()
        if not face_id:
            raise ValueError("face_id required")
        if self.backend == "firestore" and self._fs is not None:
            ref = (
                self._fs.collection("sj_test_vision_face_employee_links")
                .document(f"{venue_id}__{face_id}")
            )
            payload = {
                "venue_id": venue_id,
                "face_id": face_id,
                "employee_id": employee_id,
                "display_name": display_name,
                "is_active": bool(is_active),
                "updated_at": now,
            }
            existing = ref.get()
            if existing.exists:
                data = existing.to_dict() or {}
                payload["created_at"] = float(data.get("created_at") or now)
                ref.set(payload, merge=True)
            else:
                payload["created_at"] = now
                ref.set(payload)
            return payload
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            """
            INSERT INTO face_employee_links
              (venue_id, face_id, employee_id, display_name, is_active, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(venue_id, face_id) DO UPDATE SET
              employee_id=excluded.employee_id,
              display_name=CASE
                WHEN excluded.display_name != '' THEN excluded.display_name
                ELSE face_employee_links.display_name
              END,
              is_active=excluded.is_active,
              updated_at=excluded.updated_at
            """,
            (
                venue_id,
                face_id,
                employee_id,
                display_name,
                1 if is_active else 0,
                now,
                now,
            ),
        )
        con.commit()
        row = con.execute(
            """
            SELECT venue_id, face_id, employee_id, display_name, is_active, created_at, updated_at
            FROM face_employee_links WHERE venue_id=? AND face_id=?
            """,
            (venue_id, face_id),
        ).fetchone()
        con.close()
        return {
            "venue_id": row[0],
            "face_id": row[1],
            "employee_id": row[2],
            "display_name": row[3],
            "is_active": bool(row[4]),
            "created_at": row[5],
            "updated_at": row[6],
        }

    def get_face_employee_link(
        self, venue_id: str, face_id: str
    ) -> dict[str, Any] | None:
        """Return one face↔employee mirror row (active or inactive)."""

        face_id = str(face_id or "").strip()
        if not face_id:
            return None
        if self.backend == "firestore" and self._fs is not None:
            for vid in venue_id_lookup_keys(venue_id):
                ref = (
                    self._fs.collection("sj_test_vision_face_employee_links")
                    .document(f"{vid}__{face_id}")
                )
                snap = ref.get()
                if not snap.exists:
                    continue
                data = snap.to_dict() or {}
                return {
                    "venue_id": vid,
                    "face_id": str(data.get("face_id") or face_id).strip(),
                    "employee_id": str(data.get("employee_id") or "").strip(),
                    "display_name": str(data.get("display_name") or "").strip(),
                    "is_active": data.get("is_active") is not False,
                    "updated_at": float(data.get("updated_at") or 0),
                }
            return None
        con = sqlite3.connect(self.sqlite_path)
        row = con.execute(
            """
            SELECT venue_id, face_id, employee_id, display_name, is_active, updated_at
            FROM face_employee_links WHERE venue_id=? AND face_id=?
            """,
            (venue_id, face_id),
        ).fetchone()
        con.close()
        if not row:
            return None
        return {
            "venue_id": row[0],
            "face_id": row[1],
            "employee_id": row[2],
            "display_name": row[3] or "",
            "is_active": bool(row[4]),
            "updated_at": float(row[5] or 0),
        }

    def list_face_employee_links(self, venue_id: str, limit: int = 500) -> list[dict[str, Any]]:
        """Active FaceEmployeeLink rows for a venue (name mirror for /admin staff)."""
        limit = max(1, min(int(limit), 2000))
        out: list[dict[str, Any]] = []
        if self.backend == "firestore" and self._fs is not None:
            for vid in venue_id_lookup_keys(venue_id):
                try:
                    stream = (
                        self._fs.collection("sj_test_vision_face_employee_links")
                        .where("venue_id", "==", vid)
                        .stream()
                    )
                except Exception:
                    continue
                for doc in stream:
                    data = doc.to_dict() or {}
                    if data.get("is_active") is False:
                        continue
                    out.append(
                        {
                            "venue_id": vid,
                            "face_id": str(data.get("face_id") or "").strip(),
                            "employee_id": str(data.get("employee_id") or "").strip(),
                            "display_name": str(data.get("display_name") or "").strip(),
                            "updated_at": float(data.get("updated_at") or 0),
                        }
                    )
            return out[:limit]
        con = sqlite3.connect(self.sqlite_path)
        fetched = con.execute(
            """
            SELECT venue_id, face_id, employee_id, display_name, is_active, updated_at
            FROM face_employee_links
            WHERE venue_id=? AND is_active=1
            ORDER BY updated_at DESC LIMIT ?
            """,
            (venue_id, limit),
        ).fetchall()
        con.close()
        return [
            {
                "venue_id": row[0],
                "face_id": row[1],
                "employee_id": row[2],
                "display_name": row[3] or "",
                "updated_at": float(row[5] or 0),
            }
            for row in fetched
        ]

    def list_staff(self, venue_id: str, limit: int = 200) -> list[dict[str, Any]]:
        """Staff = role=employee face identities (one id; retail = HoReCa).

        Vision owns vectors; backend labels display_name + role. FaceEmployeeLink
        remains a soft mirror on set_role(employee) and fills blank names on /admin.
        Active links are included even when role was left as visitor after a
        HostAI → Vision cutover (Admin Staff must match linked faces).
        """
        limit = max(1, min(int(limit), 500))
        link_name: dict[str, str] = {}
        linked_faces: list[str] = []
        for link in self.list_face_employee_links(venue_id, limit=1000):
            face_id = str(link.get("face_id") or "").strip()
            if not face_id:
                continue
            linked_faces.append(face_id)
            name = str(link.get("display_name") or "").strip()
            if name and face_id not in link_name:
                link_name[face_id] = name

        by_uid: dict[str, dict[str, Any]] = {}

        def _add_staff_row(uid: str, merged: dict[str, Any], *, name_hint: str = "") -> None:
            name = (
                str(merged.get("display_name") or "").strip()
                or name_hint
                or link_name.get(uid, "")
            )
            row = {
                "user_id": uid,
                "short_key": str(merged.get("short_key") or "") or self._short_key(uid),
                "display_name": name,
                "role": "employee",
                "has_face": bool(str(merged.get("last_face_b64") or "").strip()),
                "updated_at": float(merged.get("updated_at") or 0),
            }
            prev = by_uid.get(uid)
            if prev is None:
                by_uid[uid] = row
                return
            by_uid[uid] = self._merge_user_docs(prev, row) or row
            by_uid[uid]["role"] = "employee"
            if not str(by_uid[uid].get("display_name") or "").strip():
                by_uid[uid]["display_name"] = name

        for profile in self.list_employee_users(venue_id, limit=max(limit, 500)):
            uid = str(profile.get("user_id") or "").strip()
            if not uid:
                continue
            # Re-read through get() so underscore+colon alias docs merge names.
            merged = self.get(venue_id, uid) or profile
            if str(merged.get("merged_into") or "").strip():
                continue
            _add_staff_row(uid, merged)

        # HostAI face links that never got role=employee on Vision after migrate.
        for face_id in linked_faces:
            if face_id in by_uid:
                continue
            merged = self.get(venue_id, face_id)
            if not merged or str(merged.get("merged_into") or "").strip():
                continue
            _add_staff_row(face_id, merged, name_hint=link_name.get(face_id, ""))
        rows = list(by_uid.values())
        rows.sort(key=lambda item: float(item.get("updated_at") or 0), reverse=True)
        return rows[:limit]

    def set_last_face(
        self,
        venue_id: str,
        user_id: str,
        image_bytes: bytes,
        *,
        max_b64: int = 60000,
        quality: float | None = None,
        gender: str | None = None,
        age_range: str | None = None,
        force: bool = False,
    ) -> bool:
        """Store avatar thumb when missing or when quality improves (benchmark)."""
        import base64

        if not image_bytes:
            return False
        encoded = base64.b64encode(image_bytes).decode("ascii")
        # Never truncate base64 mid-stream — that yields undecodable JPEG stubs.
        if len(encoded) > max_b64:
            LOG.warning(
                "set_last_face skipped oversized image venue=%s user=%s b64_len=%s max=%s",
                venue_id,
                user_id,
                len(encoded),
                max_b64,
            )
            return False

        existing = self.get(venue_id, user_id) or {}
        has_face = bool(str(existing.get("last_face_b64") or "").strip())
        prev_q = float(existing.get("face_quality") or 0.0)
        new_q = float(quality) if quality is not None else prev_q
        from .face_thumb import thumb_looks_usable

        prev_usable = thumb_looks_usable(self.face_bytes(existing)) if has_face else False
        new_usable = thumb_looks_usable(image_bytes)
        # Always allow replacing hairline / broken legacy thumbs with a usable one.
        replace_face = (
            force
            or (not has_face)
            or (quality is not None and new_q > prev_q)
            or (new_usable and not prev_usable)
        )

        gender_norm = str(gender or "").strip().lower()
        if gender_norm not in {"male", "female"}:
            gender_norm = ""
        age_norm = str(age_range or "").strip()
        prev_gender = str(existing.get("gender") or "").strip()
        prev_age = str(existing.get("age_range") or "").strip()
        next_gender = gender_norm if (replace_face and gender_norm) or (not prev_gender and gender_norm) else prev_gender
        next_age = age_norm if (replace_face and age_norm) or (not prev_age and age_norm) else prev_age

        if not replace_face:
            # Still fill empty demographics from a later sighting.
            if (gender_norm and not prev_gender) or (age_norm and not prev_age):
                now = time.time()
                patch = {
                    "gender": next_gender,
                    "age_range": next_age,
                    "updated_at": now,
                }
                if self.backend == "firestore" and self._fs is not None:
                    self._fs.collection("sj_test_vision_users").document(f"{venue_id}_{user_id}").set(
                        patch, merge=True
                    )
                    return False
                con = sqlite3.connect(self.sqlite_path)
                con.execute(
                    "UPDATE users SET gender=?, age_range=?, updated_at=? WHERE venue_id=? AND user_id=?",
                    (next_gender, next_age, now, venue_id, user_id),
                )
                con.commit()
                con.close()
            return False

        now = time.time()
        patch = {
            "last_face_b64": encoded,
            "face_quality": new_q if quality is not None else prev_q,
            "gender": next_gender,
            "age_range": next_age,
            "updated_at": now,
        }
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection("sj_test_vision_users").document(f"{venue_id}_{user_id}")
            # merge=True so a missing doc (or race after upsert) still stores the thumb.
            ref.set(patch, merge=True)
            return True
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            """
            UPDATE users
            SET last_face_b64=?, face_quality=?, gender=?, age_range=?, updated_at=?
            WHERE venue_id=? AND user_id=?
            """,
            (encoded, patch["face_quality"], next_gender, next_age, now, venue_id, user_id),
        )
        con.commit()
        con.close()
        return True

    def clear_last_face(self, venue_id: str, user_id: str) -> bool:
        """Drop a broken/hairline avatar so the next sighting can store a clean square thumb."""
        existing = self.get(venue_id, user_id)
        if not existing:
            return False
        now = time.time()
        patch = {
            "last_face_b64": "",
            "face_quality": 0.0,
            "updated_at": now,
        }
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection("sj_test_vision_users").document(f"{venue_id}_{user_id}").set(
                patch, merge=True
            )
            return True
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            """
            UPDATE users
            SET last_face_b64='', face_quality=0, updated_at=?
            WHERE venue_id=? AND user_id=?
            """,
            (now, venue_id, user_id),
        )
        con.commit()
        con.close()
        return True

    def face_bytes(self, user: dict[str, Any]) -> bytes | None:
        import base64

        raw = str(user.get("last_face_b64") or "").strip()
        if not raw:
            return None
        try:
            return base64.b64decode(raw)
        except Exception:
            return None

    def claim_employee_alert_window(
        self, venue_id: str, user_id: str, window_start: float
    ) -> bool:
        """Claim this work-day window for employee Telegram alerts.

        Returns True if this call owns the window (send the card).
        Returns False if the window was already claimed (suppress).
        """
        target = float(window_start)
        now = time.time()
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection("sj_test_vision_users").document(f"{venue_id}_{user_id}")
            try:
                from google.cloud import firestore as gcf

                @gcf.transactional
                def _claim(transaction: Any) -> bool:
                    snap = ref.get(transaction=transaction)
                    data = snap.to_dict() if snap.exists else {}
                    prev = float((data or {}).get("employee_alert_window_start") or 0.0)
                    if prev == target:
                        return False
                    transaction.set(
                        ref,
                        {"employee_alert_window_start": target, "updated_at": now},
                        merge=True,
                    )
                    return True

                return bool(_claim(self._fs.transaction()))
            except Exception as exc:
                LOG.warning("claim_employee_alert_window firestore failed: %s", exc)
                existing = self.get(venue_id, user_id) or {}
                prev = float(existing.get("employee_alert_window_start") or 0.0)
                if prev == target:
                    return False
                ref.set({"employee_alert_window_start": target, "updated_at": now}, merge=True)
                return True
        con = sqlite3.connect(self.sqlite_path)
        cur = con.execute(
            """
            UPDATE users
            SET employee_alert_window_start=?, updated_at=?
            WHERE venue_id=? AND user_id=?
              AND IFNULL(employee_alert_window_start, 0) != ?
            """,
            (target, now, venue_id, user_id, target),
        )
        con.commit()
        changed = cur.rowcount > 0
        con.close()
        return changed

    def set_employee_alert_window(
        self, venue_id: str, user_id: str, window_start: float
    ) -> None:
        """Force-set the claimed window (e.g. on merge)."""
        now = time.time()
        target = float(window_start)
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection("sj_test_vision_users").document(f"{venue_id}_{user_id}").set(
                {"employee_alert_window_start": target, "updated_at": now},
                merge=True,
            )
            return
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            """
            UPDATE users SET employee_alert_window_start=?, updated_at=?
            WHERE venue_id=? AND user_id=?
            """,
            (target, now, venue_id, user_id),
        )
        con.commit()
        con.close()

    def _patch_user_aliases(
        self, venue_id: str, user_id: str, patch: dict[str, Any]
    ) -> None:
        """Merge-patch every known Firestore user-doc alias for this identity.

        ``get()`` reads both ``{venue}_{uid}`` and legacy ``{venue}:{uid}`` import
        ids (plus venue aliases). Writes that only ``update()`` the underscore
        doc 404 when the profile exists solely under the colon alias — which
        broke /admin Merge for HostAI-imported gallery rows.
        """
        if self.backend != "firestore" or self._fs is None:
            return
        coll = self._fs.collection("sj_test_vision_users")
        for vid in venue_id_lookup_keys(venue_id):
            coll.document(f"{vid}_{user_id}").set(patch, merge=True)
            legacy = coll.document(f"{vid}:{user_id}")
            if legacy.get().exists:
                legacy.set(patch, merge=True)

    def mark_merged(self, venue_id: str, loser_id: str, survivor_id: str) -> dict[str, Any] | None:
        existing = self.get(venue_id, loser_id)
        if not existing:
            return None
        now = time.time()
        # Move / drop the Vision face↔employee mirror so /admin Staff does not
        # keep showing the discarded Face ID after merge.
        try:
            loser_link = self.get_face_employee_link(venue_id, loser_id)
        except Exception:
            loser_link = None
        try:
            if loser_link:
                self.upsert_face_employee_link(
                    venue_id,
                    survivor_id,
                    str(loser_link.get("employee_id") or survivor_id),
                    display_name=str(
                        loser_link.get("display_name")
                        or existing.get("display_name")
                        or ""
                    ),
                    is_active=True,
                )
                self.upsert_face_employee_link(
                    venue_id,
                    loser_id,
                    str(loser_link.get("employee_id") or loser_id),
                    display_name=str(loser_link.get("display_name") or ""),
                    is_active=False,
                )
            else:
                self.upsert_face_employee_link(
                    venue_id,
                    loser_id,
                    loser_id,
                    display_name=str(existing.get("display_name") or ""),
                    is_active=False,
                )
        except Exception as exc:
            LOG.warning(
                "face_employee_link retarget failed venue=%s loser=%s survivor=%s: %s",
                venue_id,
                loser_id,
                survivor_id,
                exc,
            )
        if self.backend == "firestore" and self._fs is not None:
            self._patch_user_aliases(
                venue_id, loser_id, {"merged_into": survivor_id, "updated_at": now}
            )
            return self.get(venue_id, loser_id)
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            "UPDATE users SET merged_into=?, updated_at=? WHERE venue_id=? AND user_id=?",
            (survivor_id, now, venue_id, loser_id),
        )
        con.commit()
        con.close()
        return self.get(venue_id, loser_id)

    def purge_user(self, venue_id: str, user_id: str) -> dict[str, Any]:
        """Permanently remove a user profile (+ their visits) from the store."""
        existing = self.get(venue_id, user_id)
        visits_removed = 0
        if self.backend == "firestore" and self._fs is not None:
            coll = self._fs.collection("sj_test_vision_users")
            for vid in venue_id_lookup_keys(venue_id):
                for doc_id in self._user_doc_ids(vid, user_id):
                    coll.document(doc_id).delete()
            for doc in (
                self._fs.collection("sj_test_vision_visits")
                .where("venue_id", "==", venue_id)
                .where("user_id", "==", user_id)
                .stream()
            ):
                doc.reference.delete()
                visits_removed += 1
            return {
                "ok": True,
                "user_id": user_id,
                "existed": bool(existing),
                "visits_removed": visits_removed,
            }
        con = sqlite3.connect(self.sqlite_path)
        cur = con.execute(
            "DELETE FROM visits WHERE venue_id=? AND user_id=?",
            (venue_id, user_id),
        )
        visits_removed = cur.rowcount
        con.execute(
            "DELETE FROM users WHERE venue_id=? AND user_id=?",
            (venue_id, user_id),
        )
        con.commit()
        con.close()
        return {
            "ok": True,
            "user_id": user_id,
            "existed": bool(existing),
            "visits_removed": visits_removed,
        }

    def reattribute_visits(self, venue_id: str, from_user: str, to_user: str) -> int:
        """Move every historical visit from loser → survivor before mark_merged."""
        count = 0
        if self.backend == "firestore" and self._fs is not None:
            for doc in (
                self._fs.collection("sj_test_vision_visits")
                .where("venue_id", "==", venue_id)
                .where("user_id", "==", from_user)
                .stream()
            ):
                doc.reference.update({"user_id": to_user})
                count += 1
            return count
        con = sqlite3.connect(self.sqlite_path)
        cur = con.execute(
            "UPDATE visits SET user_id=? WHERE venue_id=? AND user_id=?",
            (to_user, venue_id, from_user),
        )
        con.commit()
        count = cur.rowcount
        con.close()
        return count

    @staticmethod
    def _pair_id(venue_id: str, user_a: str, user_b: str) -> str:
        a, b = sorted([user_a, user_b])
        return f"{venue_id}_{a}_{b}"[:700]

    def enqueue_review_pair(
        self,
        venue_id: str,
        user_a: str,
        user_b: str,
        score: float,
    ) -> dict[str, Any] | None:
        if user_a == user_b:
            return None
        pair_id = self._pair_id(venue_id, user_a, user_b)
        now = time.time()
        a, b = sorted([user_a, user_b])
        row = {
            "pair_id": pair_id,
            "venue_id": venue_id,
            "user_a": a,
            "user_b": b,
            "score": float(score),
            "status": "pending",
            "created_at": now,
            "updated_at": now,
            "created": True,
        }
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection("sj_test_vision_review_pairs").document(pair_id)
            existing = ref.get()
            if existing.exists:
                data = existing.to_dict() or {}
                if str(data.get("status") or "") == "pending":
                    data["created"] = False
                    return data
            ref.set({k: v for k, v in row.items() if k != "created"})
            return row
        con = sqlite3.connect(self.sqlite_path)
        existing = con.execute(
            "SELECT status FROM review_pairs WHERE pair_id=?", (pair_id,)
        ).fetchone()
        if existing and existing[0] == "pending":
            con.close()
            found = self.get_review_pair(pair_id)
            if found:
                found["created"] = False
            return found
        con.execute(
            """
            INSERT INTO review_pairs (pair_id, venue_id, user_a, user_b, score, status, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(pair_id) DO UPDATE SET
              score=excluded.score,
              status='pending',
              created_at=excluded.created_at,
              updated_at=excluded.updated_at
            """,
            (pair_id, venue_id, a, b, float(score), "pending", now, now),
        )
        con.commit()
        con.close()
        return row

    def get_review_pair(self, pair_id: str) -> dict[str, Any] | None:
        if self.backend == "firestore" and self._fs is not None:
            doc = self._fs.collection("sj_test_vision_review_pairs").document(pair_id).get()
            return doc.to_dict() if doc.exists else None
        con = sqlite3.connect(self.sqlite_path)
        row = con.execute(
            """
            SELECT pair_id, venue_id, user_a, user_b, score, status, created_at, updated_at
            FROM review_pairs WHERE pair_id=?
            """,
            (pair_id,),
        ).fetchone()
        con.close()
        if not row:
            return None
        return {
            "pair_id": row[0],
            "venue_id": row[1],
            "user_a": row[2],
            "user_b": row[3],
            "score": row[4],
            "status": row[5],
            "created_at": row[6],
            "updated_at": row[7],
        }

    def list_review_pairs(
        self,
        venue_id: str,
        *,
        status: str = "pending",
        limit: int = 20,
        order: str | None = None,
    ) -> list[dict[str, Any]]:
        """List pending pairs. Default FIFO (oldest created_at first).

        order: fifo (default) | lifo | score
        Override default via REVIEW_QUEUE_ORDER env (fifo|lifo|score).
        """
        mode = (order or os.getenv("REVIEW_QUEUE_ORDER", "fifo") or "fifo").strip().lower()
        if mode not in {"fifo", "lifo", "score"}:
            mode = "fifo"

        def _sort_key(item: dict[str, Any]) -> tuple:
            created = float(item.get("created_at") or 0)
            score = float(item.get("score") or 0)
            if mode == "score":
                return (-score, created)
            if mode == "lifo":
                return (-created, -score)
            return (created, -score)

        if self.backend == "firestore" and self._fs is not None:
            rows = []
            for doc in (
                self._fs.collection("sj_test_vision_review_pairs")
                .where("venue_id", "==", venue_id)
                .where("status", "==", status)
                .stream()
            ):
                rows.append(doc.to_dict() or {})
            rows.sort(key=_sort_key)
            return rows[:limit]
        if mode == "score":
            sql_order = "score DESC, created_at ASC"
        elif mode == "lifo":
            sql_order = "created_at DESC, score DESC"
        else:
            sql_order = "created_at ASC, score DESC"
        con = sqlite3.connect(self.sqlite_path)
        fetched = con.execute(
            f"""
            SELECT pair_id, venue_id, user_a, user_b, score, status, created_at, updated_at
            FROM review_pairs WHERE venue_id=? AND status=?
            ORDER BY {sql_order} LIMIT ?
            """,
            (venue_id, status, limit),
        ).fetchall()
        con.close()
        return [
            {
                "pair_id": row[0],
                "venue_id": row[1],
                "user_a": row[2],
                "user_b": row[3],
                "score": row[4],
                "status": row[5],
                "created_at": row[6],
                "updated_at": row[7],
            }
            for row in fetched
        ]

    def set_review_status(self, pair_id: str, status: str) -> dict[str, Any] | None:
        now = time.time()
        if self.backend == "firestore" and self._fs is not None:
            ref = self._fs.collection("sj_test_vision_review_pairs").document(pair_id)
            if not ref.get().exists:
                return None
            ref.update({"status": status, "updated_at": now})
            return self.get_review_pair(pair_id)
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            "UPDATE review_pairs SET status=?, updated_at=? WHERE pair_id=?",
            (status, now, pair_id),
        )
        con.commit()
        con.close()
        return self.get_review_pair(pair_id)

    def write_audit(
        self,
        venue_id: str,
        action: str,
        *,
        actor: str = "",
        detail: dict[str, Any] | None = None,
    ) -> None:
        import json

        now = time.time()
        audit_id = str(uuid.uuid4())
        row = {
            "audit_id": audit_id,
            "venue_id": venue_id,
            "action": action,
            "actor": actor or "",
            "detail": detail or {},
            "created_at": now,
        }
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection("sj_test_vision_audit").document(audit_id).set(row)
            return
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            """
            INSERT INTO audit_log (audit_id, venue_id, action, actor, detail_json, created_at)
            VALUES (?,?,?,?,?,?)
            """,
            (audit_id, venue_id, action, actor or "", json.dumps(detail or {}, ensure_ascii=False), now),
        )
        con.commit()
        con.close()

    def save_prompt(
        self,
        *,
        chat_id: str,
        prompt_message_id: int,
        venue_id: str,
        user_id: str,
        field: str,
        card_message_id: int | None,
    ) -> None:
        now = time.time()
        row = {
            "chat_id": str(chat_id),
            "prompt_message_id": int(prompt_message_id),
            "venue_id": venue_id,
            "user_id": user_id,
            "field": field,
            "card_message_id": card_message_id,
            "created_at": now,
        }
        if self.backend == "firestore" and self._fs is not None:
            self._fs.collection("sj_test_vision_prompts").document(
                f"{chat_id}_{prompt_message_id}"
            ).set(row)
            return
        con = sqlite3.connect(self.sqlite_path)
        con.execute(
            """
            INSERT OR REPLACE INTO telegram_prompts (
              chat_id, prompt_message_id, venue_id, user_id, field, card_message_id, created_at
            ) VALUES (?,?,?,?,?,?,?)
            """,
            (
                str(chat_id),
                int(prompt_message_id),
                venue_id,
                user_id,
                field,
                card_message_id,
                now,
            ),
        )
        con.commit()
        con.close()

    def take_prompt(self, chat_id: str, prompt_message_id: int | None) -> dict[str, Any] | None:
        if self.backend == "firestore" and self._fs is not None:
            coll = self._fs.collection("sj_test_vision_prompts")
            if prompt_message_id is not None:
                doc_ref = coll.document(f"{chat_id}_{prompt_message_id}")
                doc = doc_ref.get()
                data = doc.to_dict() if doc.exists else None
                if data:
                    doc_ref.delete()
                return data
            latest = None
            latest_ref = None
            for doc in coll.where("chat_id", "==", str(chat_id)).stream():
                data = doc.to_dict() or {}
                if latest is None or float(data.get("created_at") or 0) > float(latest.get("created_at") or 0):
                    latest = data
                    latest_ref = doc.reference
            if not latest or latest_ref is None:
                return None
            latest_ref.delete()
            return latest
        con = sqlite3.connect(self.sqlite_path)
        if prompt_message_id is not None:
            row = con.execute(
                """
                SELECT chat_id, prompt_message_id, venue_id, user_id, field, card_message_id, created_at
                FROM telegram_prompts WHERE chat_id=? AND prompt_message_id=?
                """,
                (str(chat_id), int(prompt_message_id)),
            ).fetchone()
        else:
            row = con.execute(
                """
                SELECT chat_id, prompt_message_id, venue_id, user_id, field, card_message_id, created_at
                FROM telegram_prompts WHERE chat_id=?
                ORDER BY created_at DESC LIMIT 1
                """,
                (str(chat_id),),
            ).fetchone()
        if not row:
            con.close()
            return None
        con.execute(
            "DELETE FROM telegram_prompts WHERE chat_id=? AND prompt_message_id=?",
            (row[0], row[1]),
        )
        con.commit()
        con.close()
        return {
            "chat_id": row[0],
            "prompt_message_id": row[1],
            "venue_id": row[2],
            "user_id": row[3],
            "field": row[4],
            "card_message_id": row[5],
            "created_at": row[6],
        }

    def take_reply_prompt(
        self,
        chat_id: str,
        reply_message_id: int | None,
        field: str | None = None,
    ) -> dict[str, Any] | None:
        """Match a typed reply to the open name or comment question.

        A reply to the photo card counts, as does a reply to the question itself.
        """
        prompts = self._prompts_for_chat(chat_id)
        chosen = None
        if reply_message_id is not None:
            for item in prompts:
                prompt_id = int(item.get("prompt_message_id") or -1)
                card_id = int(item.get("card_message_id") or -1)
                if int(reply_message_id) in (prompt_id, card_id):
                    if field is None or item.get("field") == field:
                        chosen = item
                        break
        if chosen is None and (reply_message_id is not None or field):
            pool = [item for item in prompts if field is None or item.get("field") == field]
            if pool:
                chosen = max(pool, key=lambda item: float(item.get("created_at") or 0))
        if chosen is None:
            return None
        return self.take_prompt(chat_id, int(chosen["prompt_message_id"]))

    def _prompts_for_chat(self, chat_id: str) -> list[dict[str, Any]]:
        if self.backend == "firestore" and self._fs is not None:
            return [
                doc.to_dict() or {}
                for doc in self._fs.collection("sj_test_vision_prompts").where("chat_id", "==", str(chat_id)).stream()
            ]
        con = sqlite3.connect(self.sqlite_path)
        rows = con.execute(
            """
            SELECT chat_id, prompt_message_id, venue_id, user_id, field, card_message_id, created_at
            FROM telegram_prompts WHERE chat_id=?
            """,
            (str(chat_id),),
        ).fetchall()
        con.close()
        return [
            {
                "chat_id": row[0],
                "prompt_message_id": row[1],
                "venue_id": row[2],
                "user_id": row[3],
                "field": row[4],
                "card_message_id": row[5],
                "created_at": row[6],
            }
            for row in rows
        ]
