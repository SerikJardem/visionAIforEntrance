"""Login for the HostAI Admin console (``/admin``).

The console creates venues, approves cameras and merges or deletes faces, so
every page and every console API call needs a signed-in admin.

Accounts live in the ``ADMIN_USERS_JSON`` setting (Secret Manager secret
``hostai-admin-console-users``), a JSON list of::

    {"email": "...", "name": "...", "salt": "<hex>", "hash": "<hex>", "active": true}

``hash`` is scrypt(password, salt). Passwords are never stored. Manage accounts
with ``scripts/admin_user.py``.

A signed-in browser carries the ``hostai_admin_session`` cookie, signed with
``ADMIN_SESSION_SECRET``. Scripts and jobs may instead send the existing
``X-Internal-Job-Secret`` header to the console API (never to the pages).

If either setting is missing the console answers 503 for everyone: it must
never fall back to being open.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import logging
import os
import re
import threading
import time
from typing import Any, Awaitable, Callable
from urllib.parse import quote

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

LOG = logging.getLogger("sj-test-vision.admin_auth")

SESSION_COOKIE = "hostai_admin_session"
SESSION_MAX_AGE_SEC = 7 * 24 * 3600
LOGIN_PATH = "/admin/login"
LOGOUT_PATH = "/admin/logout"
HOME_PATH = "/admin"

MAX_FAILED_LOGINS = 5
FAILED_LOGIN_WINDOW_SEC = 600.0

_SCRYPT = {"n": 2**14, "r": 8, "p": 1, "dklen": 32}

# Console actions that live outside /v1/admin/ but only the console uses.
_VENUE_ACTION = re.compile(r"^/v1/venues/[^/]+/(launch|quality-policy|faces(/.*)?)$")


def protected_kind(method: str, path: str) -> str | None:
    """``"page"`` or ``"api"`` when the request needs a signed-in admin, else None."""
    path = path.rstrip("/") or "/"
    if path in (LOGIN_PATH, LOGOUT_PATH):
        return None
    if path == HOME_PATH or path.startswith(HOME_PATH + "/"):
        return "page"
    if path.startswith("/v1/admin/"):
        return "api"
    if path == "/v1/cameras" or path.startswith("/v1/cameras/"):
        return "api"
    if path == "/v1/pending-devices" or path.startswith("/v1/pending-devices/"):
        return "api"
    if path == "/v1/venues" or _VENUE_ACTION.match(path):
        return "api"
    # Guest and staff records. The face photo alone stays reachable for the
    # owner dashboard, which proves itself with the dashboard key instead.
    if path.startswith("/v1/users/") and not path.endswith("/face.jpg"):
        return "api"
    # Last rejected camera frame: a face photo, only useful for debugging.
    if path.startswith(("/v1/monitoring/", "/v1/debug/")):
        return "api"
    return None


def hash_password(password: str, salt_hex: str) -> str:
    digest = hashlib.scrypt(password.encode("utf-8"), salt=bytes.fromhex(salt_hex), **_SCRYPT)
    return digest.hex()


def new_user_record(email: str, name: str, password: str) -> dict[str, Any]:
    salt = os.urandom(16).hex()
    return {
        "email": email.strip().lower(),
        "name": name.strip() or email.strip().lower(),
        "salt": salt,
        "hash": hash_password(password, salt),
        "active": True,
    }


def _session_secret() -> bytes:
    return os.getenv("ADMIN_SESSION_SECRET", "").strip().encode("utf-8")


def _users() -> list[dict[str, Any]]:
    raw = os.getenv("ADMIN_USERS_JSON", "").strip()
    if not raw:
        return []
    try:
        rows = json.loads(raw)
    except ValueError:
        LOG.error("ADMIN_USERS_JSON is not valid JSON; admin login is disabled")
        return []
    return [row for row in rows if isinstance(row, dict) and row.get("email") and row.get("hash")]


def is_configured() -> bool:
    return bool(_session_secret()) and bool(_users())


def _find_user(email: str) -> dict[str, Any] | None:
    want = email.strip().lower()
    for row in _users():
        if str(row.get("email", "")).strip().lower() == want and row.get("active", True) is not False:
            return row
    return None


def authenticate(email: str, password: str) -> dict[str, Any] | None:
    user = _find_user(email)
    # Hash even when the account is unknown, so both cases take the same time.
    salt = str(user["salt"]) if user else "00" * 16
    try:
        got = hash_password(password, salt)
    except ValueError:
        return None
    if user and hmac.compare_digest(got, str(user["hash"])):
        return user
    return None


def _sign(payload: str) -> str:
    mac = hmac.new(_session_secret(), payload.encode("ascii"), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(mac).decode("ascii").rstrip("=")


def encode_session(email: str, *, now: float | None = None) -> str:
    moment = time.time() if now is None else now
    body = json.dumps({"email": email.strip().lower(), "exp": int(moment) + SESSION_MAX_AGE_SEC})
    payload = base64.urlsafe_b64encode(body.encode("utf-8")).decode("ascii").rstrip("=")
    return f"{payload}.{_sign(payload)}"


def decode_session(token: str | None, *, now: float | None = None) -> dict[str, Any] | None:
    """The signed-in admin, or None. An account removed from the list is signed out at once."""
    if not token or not _session_secret():
        return None
    payload, _, signature = token.partition(".")
    if not payload or not signature or not hmac.compare_digest(signature, _sign(payload)):
        return None
    try:
        body = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (ValueError, UnicodeDecodeError):
        return None
    moment = time.time() if now is None else now
    if not isinstance(body, dict) or int(body.get("exp") or 0) < moment:
        return None
    user = _find_user(str(body.get("email") or ""))
    if not user:
        return None
    return {"email": user["email"], "name": user.get("name") or user["email"]}


def session_from_request(request: Request) -> dict[str, Any] | None:
    return decode_session(request.cookies.get(SESSION_COOKIE))


class _FailedLogins:
    """Per-instance brake on password guessing: 5 misses per address and email in 10 minutes."""

    def __init__(self) -> None:
        self._misses: dict[tuple[str, str], list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: tuple[str, str], now: float) -> list[float]:
        kept = [t for t in self._misses.get(key, []) if now - t < FAILED_LOGIN_WINDOW_SEC]
        if kept:
            self._misses[key] = kept
        else:
            self._misses.pop(key, None)
        return kept

    def blocked(self, key: tuple[str, str]) -> bool:
        with self._lock:
            return len(self._recent(key, time.time())) >= MAX_FAILED_LOGINS

    def miss(self, key: tuple[str, str]) -> None:
        now = time.time()
        with self._lock:
            if len(self._misses) > 2048:
                for other in list(self._misses):
                    self._recent(other, now)
            self._misses[key] = self._recent(key, now) + [now]

    def clear(self, key: tuple[str, str]) -> None:
        with self._lock:
            self._misses.pop(key, None)


_FAILED = _FailedLogins()


def _client_ip(request: Request) -> str:
    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "")


def _is_https(request: Request) -> bool:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme).split(",")[0].strip()
    return proto == "https"


def safe_next(target: str | None) -> str:
    """Only ever send people back to a console page."""
    value = (target or "").strip()
    if value == HOME_PATH or (value.startswith(HOME_PATH + "/") and "//" not in value and "\\" not in value):
        if value.rstrip("/") not in (LOGIN_PATH, LOGOUT_PATH):
            return value
    return HOME_PATH


_LOGIN_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="robots" content="noindex, nofollow" />
  <title>HostAI Admin · Sign in</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
  <style>
    :root {{ --ink:#15202b; --muted:#5c6b7a; --line:#d5dde5; --accent:#0b6e4f; --danger:#b42318; --danger-soft:#fde8e6; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; min-height:100vh; display:grid; place-items:center; padding:24px;
      font-family:"IBM Plex Sans","Avenir Next",sans-serif; font-size:14px; color:var(--ink);
      background:linear-gradient(160deg,#e8eef3 0%,#f4f1ec 48%,#e7ece8 100%); }}
    form {{ width:100%; max-width:360px; background:#fff; border:1px solid var(--line); border-radius:16px;
      padding:28px; box-shadow:0 10px 30px rgba(21,32,43,.06); }}
    h1 {{ margin:0 0 4px; font-size:20px; letter-spacing:-.02em; }}
    p.sub {{ margin:0 0 20px; color:var(--muted); font-size:13px; }}
    label {{ display:block; margin:14px 0 4px; color:var(--muted); font-size:11px; font-weight:600;
      letter-spacing:.04em; text-transform:uppercase; }}
    input {{ width:100%; font:inherit; padding:10px 12px; border-radius:10px; border:1px solid var(--line); }}
    input:focus-visible, button:focus-visible, a:focus-visible {{ outline:2px solid var(--accent); outline-offset:2px; }}
    button {{ width:100%; margin-top:20px; font:inherit; font-weight:600; padding:11px 12px; border-radius:10px;
      border:1px solid var(--accent); background:var(--accent); color:#fff; cursor:pointer; }}
    .error {{ margin:0 0 4px; padding:10px 12px; border-radius:10px; background:var(--danger-soft); color:var(--danger); }}
    p.foot {{ margin:18px 0 0; color:var(--muted); font-size:12px; text-align:center; }}
    a {{ color:var(--accent); }}
  </style>
</head>
<body>
  <form method="post" action="/admin/login" autocomplete="on">
    <h1>HostAI Admin</h1>
    <p class="sub">Product administration. Sign in to continue.</p>
    {error}
    <input type="hidden" name="next" value="{next}" />
    <label for="email">Email</label>
    <input id="email" name="email" type="email" required autofocus autocomplete="username" value="{email}" />
    <label for="password">Password</label>
    <input id="password" name="password" type="password" required autocomplete="current-password" />
    <button type="submit">Sign in</button>
    <p class="foot">Venue owner? Your dashboard is at <a href="/analytics">Analytics</a>.</p>
  </form>
</body>
</html>
"""


def _login_page(*, next_path: str, email: str = "", error: str = "", status_code: int = 200) -> HTMLResponse:
    body = _LOGIN_PAGE.format(
        next=html.escape(next_path, quote=True),
        email=html.escape(email, quote=True),
        error=f'<p class="error" role="alert">{html.escape(error)}</p>' if error else "",
    )
    return HTMLResponse(body, status_code=status_code, headers={"Cache-Control": "no-store"})


def _not_configured(kind: str) -> Response:
    detail = "Admin login is not configured (ADMIN_USERS_JSON / ADMIN_SESSION_SECRET)."
    if kind == "api":
        return JSONResponse({"detail": detail}, status_code=503)
    return HTMLResponse(f"<h1>503</h1><p>{detail}</p>", status_code=503, headers={"Cache-Control": "no-store"})


class AdminGate:
    """Stops console pages and console API calls that carry no admin sign-in.

    Every other request (camera frames, health checks, webhooks) passes straight
    through untouched.
    """

    def __init__(self, app: Any, machine_ok: Callable[[Request], bool]) -> None:
        self.app = app
        self._machine_ok = machine_ok

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[Any]],
        send: Callable[[Any], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        kind = protected_kind(scope.get("method", "GET"), scope.get("path", ""))
        if kind is None:
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        if kind == "api" and self._machine_ok(request):
            await self.app(scope, receive, send)
            return
        if not is_configured():
            await _not_configured(kind)(scope, receive, send)
            return
        if session_from_request(request):
            await self.app(scope, receive, send)
            return
        if kind == "api":
            denied: Response = JSONResponse(
                {"detail": "Admin sign-in required.", "login": LOGIN_PATH}, status_code=401
            )
        else:
            target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
            denied = RedirectResponse(f"{LOGIN_PATH}?next={quote(safe_next(target), safe='/')}", status_code=303)
        await denied(scope, receive, send)


def install(app: FastAPI, machine_ok: Callable[[Request], bool]) -> None:
    """Add the sign-in pages and put the gate in front of the whole app."""

    @app.get(LOGIN_PATH, include_in_schema=False)
    def admin_login_page(request: Request, next: str = HOME_PATH) -> Response:
        if not is_configured():
            return _not_configured("page")
        if session_from_request(request):
            return RedirectResponse(safe_next(next), status_code=303)
        return _login_page(next_path=safe_next(next))

    @app.post(LOGIN_PATH, include_in_schema=False)
    def admin_login(
        request: Request,
        email: str = Form(""),
        password: str = Form(""),
        next: str = Form(HOME_PATH),
    ) -> Response:
        if not is_configured():
            return _not_configured("page")
        target = safe_next(next)
        key = (_client_ip(request), email.strip().lower())
        if _FAILED.blocked(key):
            return _login_page(
                next_path=target,
                email=email,
                error="Too many attempts. Wait 10 minutes and try again.",
                status_code=429,
            )
        user = authenticate(email, password)
        if not user:
            _FAILED.miss(key)
            LOG.warning("admin login failed email=%s ip=%s", key[1], key[0])
            return _login_page(
                next_path=target, email=email, error="Wrong email or password.", status_code=401
            )
        _FAILED.clear(key)
        LOG.info("admin login ok email=%s", user["email"])
        response = RedirectResponse(target, status_code=303)
        response.set_cookie(
            SESSION_COOKIE,
            encode_session(str(user["email"])),
            max_age=SESSION_MAX_AGE_SEC,
            httponly=True,
            secure=_is_https(request),
            samesite="lax",
            path="/",
        )
        return response

    @app.api_route(LOGOUT_PATH, methods=["GET", "POST"], include_in_schema=False)
    def admin_logout() -> Response:
        response = RedirectResponse(LOGIN_PATH, status_code=303)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response

    @app.get("/v1/admin/me", include_in_schema=False)
    def admin_me(request: Request) -> dict[str, Any]:
        session = session_from_request(request)
        return {"ok": True, "email": (session or {}).get("email"), "name": (session or {}).get("name")}

    app.add_middleware(AdminGate, machine_ok=machine_ok)
