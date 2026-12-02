"""Read Tenant Management (owners sheet) for /admin venue context."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any

LOG = logging.getLogger("sj-test-vision.sheet_tenants")

DEFAULT_SHEET_ID = "1RYXdVHz4glg8ks5ExFD0mtxDRyFvbyYWHJlUhsq4WDk"
DEFAULT_RANGE = "owners!A:Z"

# Cache sheet rows briefly — the Admin page polls often.
_CACHE: dict[str, Any] = {"ts": 0.0, "rows": [], "error": ""}
_CACHE_TTL_SEC = 45.0
# The Admin page may show a copy up to this old at once; it is renewed in the
# background, so opening the page never waits for Google Sheets.
_CACHE_STALE_OK_SEC = 600.0
_REFRESH_LOCK = threading.Lock()


def _sa_info() -> dict[str, Any] | None:
    raw = (os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON") or "").strip()
    if not raw:
        path = (os.environ.get("GOOGLE_APPLICATION_CREDENTIALS") or "").strip()
        if path and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    raw = fh.read()
            except OSError as exc:
                LOG.warning("sheet sa file read failed: %s", exc)
                return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        LOG.warning("sheet sa json invalid: %s", exc)
        return None
    return data if isinstance(data, dict) else None


def _header_map(headers: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for i, h in enumerate(headers):
        key = str(h or "").strip().lower().replace(" ", "_")
        if key and key not in out:
            out[key] = i
    return out


def _cell(row: list[Any], idx: int | None) -> str:
    if idx is None or idx < 0 or idx >= len(row):
        return ""
    return str(row[idx] if row[idx] is not None else "").strip()


def _rows_from_values(values: list[list[Any]]) -> list[dict[str, str]]:
    if not values:
        return []
    headers = [str(h or "").strip() for h in values[0]]
    col = _header_map(headers)
    rows: list[dict[str, str]] = []
    for raw in values[1:]:
        venue_id = _cell(raw, col.get("venue_id"))
        if not venue_id:
            continue
        rows.append(
            {
                "email": _cell(raw, col.get("email")),
                "venue_id": venue_id,
                "owner_name": _cell(raw, col.get("owner_name")) or _cell(raw, col.get("name")),
                "active": _cell(raw, col.get("active")).lower() or "true",
                "venue_name": _cell(raw, col.get("venue_name")),
                "city": _cell(raw, col.get("city")),
                "address": _cell(raw, col.get("address")),
                "device_id": _cell(raw, col.get("device_id")),
                "cameras_note": _cell(raw, col.get("cameras_note")),
                "telegram_chat_id": _cell(raw, col.get("telegram_chat_id")),
                "telegram_bot": _cell(raw, col.get("telegram_bot")),
                "onboarded_at": _cell(raw, col.get("onboarded_at")),
                "owner_phone": _cell(raw, col.get("owner_phone")),
                "timezone": _cell(raw, col.get("timezone")),
                "notes": _cell(raw, col.get("notes")),
            }
        )
    return rows


SHEET_HEADERS = [
    "venue_name",
    "venue_id",
    "city",
    "address",
    "device_id",
    "cameras_note",
    "telegram_chat_id",
    "telegram_bot",
    "owner_name",
    "owner_phone",
    "email",
    "password",
    "onboarded_at",
    "active",
    "timezone",
    "notes",
]

_SHEETS_SCOPE_RO = "https://www.googleapis.com/auth/spreadsheets.readonly"
_SHEETS_SCOPE_RW = "https://www.googleapis.com/auth/spreadsheets"


def _sheet_ids() -> tuple[str, str]:
    sheet_id = (os.environ.get("OWNERS_SHEET_ID") or DEFAULT_SHEET_ID).strip()
    range_name = (os.environ.get("OWNERS_SHEET_RANGE") or DEFAULT_RANGE).strip()
    return sheet_id, range_name


def _access_token(*, write: bool = False) -> str:
    from google.auth.transport.requests import Request
    from google.oauth2 import service_account

    sa = _sa_info()
    if not sa:
        raise RuntimeError("missing_service_account")
    scope = _SHEETS_SCOPE_RW if write else _SHEETS_SCOPE_RO
    creds = service_account.Credentials.from_service_account_info(sa, scopes=[scope])
    creds.refresh(Request())
    if not creds.token:
        raise RuntimeError("sheet_token_missing")
    return str(creds.token)


def _sheets_request(
    method: str,
    url: str,
    *,
    token: str,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import urllib.request

    data = None
    headers = {"Authorization": f"Bearer {token}"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8") or "{}"
    return json.loads(raw) if raw.strip() else {}


def _fetch_rows_now() -> dict[str, Any]:
    """Read the sheet from Google and renew the cache."""
    now = time.time()
    sheet_id, range_name = _sheet_ids()
    try:
        import urllib.parse

        token = _access_token(write=False)
        encoded_range = urllib.parse.quote(range_name, safe="!")
        url = (
            f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values/{encoded_range}"
        )
        payload = _sheets_request("GET", url, token=token)
        values = payload.get("values") or []
        rows = _rows_from_values(values if isinstance(values, list) else [])
        # Never expose passwords to /admin clients.
        public_rows = [{k: v for k, v in row.items() if k != "password"} for row in rows]
        _CACHE.update({"ts": now, "rows": public_rows, "error": ""})
        return {
            "ok": True,
            "rows": public_rows,
            "error": "",
            "sheet_id": sheet_id,
            "cached": False,
        }
    except Exception as exc:
        LOG.warning("sheet fetch failed: %s", exc)
        _CACHE.update({"ts": now, "rows": list(_CACHE.get("rows") or []), "error": str(exc)})
        return {
            "ok": False,
            "rows": list(_CACHE.get("rows") or []),
            "error": str(exc),
            "sheet_id": sheet_id,
            "cached": bool(_CACHE.get("rows")),
        }


def _refresh_in_background() -> None:
    """Renew the cache without making anyone wait. One renewal at a time."""
    if not _REFRESH_LOCK.acquire(blocking=False):
        return

    def _run() -> None:
        try:
            _fetch_rows_now()
        finally:
            _REFRESH_LOCK.release()

    threading.Thread(target=_run, name="sjtv-sheet-refresh", daemon=True).start()


def fetch_tenant_rows(*, force: bool = False, allow_stale: bool = False) -> dict[str, Any]:
    """Return `{ok, rows, error, sheet_id, cached}` from Tenant Management sheet.

    ``allow_stale`` is for page loads: a copy older than the cache time (but
    younger than ten minutes) is returned at once, marked ``stale``, while a
    background read renews it.
    """
    sheet_id, _ = _sheet_ids()
    age = time.time() - float(_CACHE["ts"] or 0)
    usable = bool(_CACHE["rows"]) and not _CACHE.get("error")
    if not force and usable and (age < _CACHE_TTL_SEC or (allow_stale and age < _CACHE_STALE_OK_SEC)):
        stale = age >= _CACHE_TTL_SEC
        if stale:
            _refresh_in_background()
        return {
            "ok": True,
            "rows": list(_CACHE["rows"]),
            "error": "",
            "sheet_id": sheet_id,
            "cached": True,
            "stale": stale,
        }
    return _fetch_rows_now()


def _parse_csv_text(text: str) -> list[list[str]]:
    import csv
    import io

    reader = csv.reader(io.StringIO(text or ""))
    return [[str(c or "").strip() for c in row] for row in reader if any(str(c or "").strip() for c in row)]


def _normalize_upload_matrix(values: list[list[str]]) -> list[list[str]]:
    if not values:
        raise ValueError("empty sheet upload")
    headers = [str(h or "").strip().lower().replace(" ", "_") for h in values[0]]
    if "venue_id" not in headers or "email" not in headers:
        raise ValueError("CSV must include venue_id and email headers")
    col = {h: i for i, h in enumerate(headers) if h}
    out = [list(SHEET_HEADERS)]
    for raw in values[1:]:
        def cell(key: str) -> str:
            i = col.get(key)
            if i is None or i >= len(raw):
                return ""
            return str(raw[i] or "").strip()

        venue_id = cell("venue_id")
        email = cell("email")
        if not venue_id or not email:
            continue
        out.append([cell(h) for h in SHEET_HEADERS])
    if len(out) < 2:
        raise ValueError("no data rows with venue_id + email")
    return out


def _preserve_passwords(
    new_matrix: list[list[str]], existing_values: list[list[Any]]
) -> list[list[str]]:
    """Keep prior password when upload cell is blank (same email)."""
    existing_rows = _rows_from_values(existing_values)
    by_email = {
        str(r.get("email") or "").strip().lower(): str(r.get("password") or "")
        for r in existing_rows
        if str(r.get("email") or "").strip()
    }
    # password may not be in _rows_from_values — pull from raw matrix
    if existing_values:
        headers = [str(h or "").strip().lower().replace(" ", "_") for h in existing_values[0]]
        try:
            email_i = headers.index("email")
            pass_i = headers.index("password")
        except ValueError:
            email_i = pass_i = -1
        if email_i >= 0 and pass_i >= 0:
            for raw in existing_values[1:]:
                email = _cell(raw, email_i).lower()
                if email:
                    by_email[email] = _cell(raw, pass_i)
    pass_idx = SHEET_HEADERS.index("password")
    email_idx = SHEET_HEADERS.index("email")
    fixed = [new_matrix[0]]
    for row in new_matrix[1:]:
        copy = list(row)
        email = (copy[email_idx] if len(copy) > email_idx else "").strip().lower()
        if email and not (copy[pass_idx] if len(copy) > pass_idx else "").strip():
            prev = by_email.get(email) or ""
            while len(copy) <= pass_idx:
                copy.append("")
            copy[pass_idx] = prev
        fixed.append(copy)
    return fixed


def _raw_sheet_values() -> tuple[str, str, list[list[Any]]]:
    import urllib.parse

    sheet_id, range_name = _sheet_ids()
    token = _access_token(write=False)
    encoded_range = urllib.parse.quote(range_name, safe="!")
    get_url = (
        f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values/{encoded_range}"
    )
    existing = _sheets_request("GET", get_url, token=token)
    values = existing.get("values") or []
    if not isinstance(values, list):
        values = []
    return sheet_id, range_name, values


def _write_sheet_matrix(sheet_id: str, range_name: str, matrix: list[list[str]]) -> None:
    import urllib.parse

    token_rw = _access_token(write=True)
    encoded_range = urllib.parse.quote(range_name, safe="!")
    clear_url = (
        f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values/{encoded_range}:clear"
    )
    _sheets_request("POST", clear_url, token=token_rw, body={})
    put_url = (
        f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values/{encoded_range}"
        f"?valueInputOption=RAW"
    )
    _sheets_request(
        "PUT",
        put_url,
        token=token_rw,
        body={"range": range_name, "majorDimension": "ROWS", "values": matrix},
    )


def _dict_to_sheet_row(fields: dict[str, Any], *, existing: dict[str, str] | None = None) -> list[str]:
    prev = existing or {}
    password = str(fields.get("password") if fields.get("password") is not None else "").strip()
    if not password:
        password = str(prev.get("password") or "")
    row_map = {
        "venue_name": str(fields.get("venue_name") if fields.get("venue_name") is not None else prev.get("venue_name") or ""),
        "venue_id": str(fields.get("venue_id") or prev.get("venue_id") or "").strip(),
        "city": str(fields.get("city") if fields.get("city") is not None else prev.get("city") or ""),
        "address": str(fields.get("address") if fields.get("address") is not None else prev.get("address") or ""),
        "device_id": str(fields.get("device_id") if fields.get("device_id") is not None else prev.get("device_id") or ""),
        "cameras_note": str(
            fields.get("cameras_note") if fields.get("cameras_note") is not None else prev.get("cameras_note") or ""
        ),
        "telegram_chat_id": str(
            fields.get("telegram_chat_id")
            if fields.get("telegram_chat_id") is not None
            else prev.get("telegram_chat_id") or ""
        ),
        "telegram_bot": str(
            fields.get("telegram_bot") if fields.get("telegram_bot") is not None else prev.get("telegram_bot") or ""
        ),
        "owner_name": str(
            fields.get("owner_name") if fields.get("owner_name") is not None else prev.get("owner_name") or ""
        ),
        "owner_phone": str(
            fields.get("owner_phone") if fields.get("owner_phone") is not None else prev.get("owner_phone") or ""
        ),
        "email": str(fields.get("email") if fields.get("email") is not None else prev.get("email") or "").strip(),
        "password": password,
        "onboarded_at": str(
            fields.get("onboarded_at") if fields.get("onboarded_at") is not None else prev.get("onboarded_at") or ""
        ),
        "active": str(fields.get("active") if fields.get("active") is not None else prev.get("active") or "true"),
        "timezone": str(
            fields.get("timezone") if fields.get("timezone") is not None else prev.get("timezone") or "Asia/Almaty"
        ),
        "notes": str(fields.get("notes") if fields.get("notes") is not None else prev.get("notes") or ""),
    }
    if not row_map["venue_id"]:
        raise ValueError("venue_id required")
    if not row_map["email"]:
        raise ValueError("email required for Sheet owner login row")
    return [row_map[h] for h in SHEET_HEADERS]


def _existing_password_map(values: list[list[Any]]) -> dict[str, str]:
    if not values:
        return {}
    headers = [str(h or "").strip().lower().replace(" ", "_") for h in values[0]]
    try:
        email_i = headers.index("email")
        pass_i = headers.index("password")
        venue_i = headers.index("venue_id")
    except ValueError:
        return {}
    out: dict[str, str] = {}
    for raw in values[1:]:
        email = _cell(raw, email_i).lower()
        venue_id = _cell(raw, venue_i)
        pwd = _cell(raw, pass_i)
        if email:
            out[f"email:{email}"] = pwd
        if venue_id:
            out[f"venue:{venue_id}"] = pwd
    return out


def upsert_tenant_ledger(fields: dict[str, Any]) -> dict[str, Any]:
    """Admin → Sheet: upsert one owners-tab row by venue_id (create or edit)."""
    sheet_id, range_name, values = _raw_sheet_values()
    if not values:
        values = [list(SHEET_HEADERS)]
    headers = [str(h or "").strip().lower().replace(" ", "_") for h in values[0]]
    if headers != [h.lower() for h in SHEET_HEADERS]:
        # Normalize header row to canonical shape while keeping data by name.
        normalized = [list(SHEET_HEADERS)]
        parsed = _rows_from_values(values)
        pw = _existing_password_map(values)
        for row in parsed:
            email = str(row.get("email") or "").lower()
            vid = str(row.get("venue_id") or "")
            row = dict(row)
            row["password"] = pw.get(f"email:{email}") or pw.get(f"venue:{vid}") or ""
            normalized.append(_dict_to_sheet_row(row, existing=row))
        values = normalized

    venue_id = str(fields.get("venue_id") or "").strip()
    if not venue_id:
        raise ValueError("venue_id required")
    try:
        venue_idx = SHEET_HEADERS.index("venue_id")
    except ValueError as exc:
        raise RuntimeError("sheet headers missing venue_id") from exc

    pw_map = _existing_password_map(values)
    match_i = -1
    existing_row: dict[str, str] | None = None
    for i, raw in enumerate(values[1:], start=1):
        # Pad short rows.
        padded = list(raw) + [""] * max(0, len(SHEET_HEADERS) - len(raw))
        if str(padded[venue_idx] if venue_idx < len(padded) else "").strip() == venue_id:
            match_i = i
            existing_row = {
                SHEET_HEADERS[j]: str(padded[j] if j < len(padded) else "")
                for j in range(len(SHEET_HEADERS))
            }
            break

    if existing_row is None:
        existing_row = {"password": pw_map.get(f"venue:{venue_id}") or ""}
    new_row = _dict_to_sheet_row(fields, existing=existing_row)
    matrix = [list(SHEET_HEADERS)]
    replaced = False
    for i, raw in enumerate(values[1:], start=1):
        if i == match_i:
            matrix.append(new_row)
            replaced = True
        else:
            padded = list(raw) + [""] * max(0, len(SHEET_HEADERS) - len(raw))
            matrix.append([str(padded[j] if j < len(padded) else "") for j in range(len(SHEET_HEADERS))])
    if not replaced:
        matrix.append(new_row)

    _write_sheet_matrix(sheet_id, range_name, matrix)
    public = [{k: v for k, v in row.items() if k != "password"} for row in _rows_from_values(matrix)]
    _CACHE.update({"ts": time.time(), "rows": public, "error": ""})
    return {
        "ok": True,
        "sheet_id": sheet_id,
        "venue_id": venue_id,
        "created": not replaced,
        "row": {k: v for k, v in zip(SHEET_HEADERS, new_row) if k != "password"},
        "rows": public,
    }


def upload_tenant_csv(text: str) -> dict[str, Any]:
    """Optional bulk import helper — Admin UI remains the primary write path."""
    sheet_id, range_name, existing_values = _raw_sheet_values()
    matrix = _normalize_upload_matrix(_parse_csv_text(text))
    matrix = _preserve_passwords(matrix, existing_values if isinstance(existing_values, list) else [])
    _write_sheet_matrix(sheet_id, range_name, matrix)
    rows = _rows_from_values(matrix)
    public = [{k: v for k, v in row.items() if k != "password"} for row in rows]
    _CACHE.update({"ts": time.time(), "rows": public, "error": ""})
    return {
        "ok": True,
        "sheet_id": sheet_id,
        "rows_written": len(public),
        "rows": public,
    }


def row_for_venue(venue_id: str) -> dict[str, str] | None:
    vid = (venue_id or "").strip()
    if not vid:
        return None
    data = fetch_tenant_rows()
    for row in data.get("rows") or []:
        if str(row.get("venue_id") or "").strip() == vid:
            return row
    return None
