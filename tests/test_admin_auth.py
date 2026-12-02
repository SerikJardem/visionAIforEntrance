"""The Admin console (pages + console API) is closed to anyone not signed in."""

from __future__ import annotations

import json
import os
import tempfile

import pytest

os.environ.setdefault("USE_INSIGHTFACE", "false")
os.environ["USER_STORE"] = "sqlite"
os.environ["USER_DB_PATH"] = os.path.join(tempfile.mkdtemp(prefix="admin-auth-"), "users.db")

from fastapi.testclient import TestClient  # noqa: E402

from app import admin_auth  # noqa: E402
from app.main import app, tenants, users  # noqa: E402

# The app creates its tables on startup; these tests call it without starting it.
users.ensure_schema()
tenants.ensure_schema()

EMAIL = "founder@example.com"
PASSWORD = "correct horse battery staple"


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADMIN_SESSION_SECRET", "test-session-secret")
    monkeypatch.setenv("INTERNAL_JOB_SECRET", "test-job-secret")
    monkeypatch.setenv(
        "ADMIN_USERS_JSON", json.dumps([admin_auth.new_user_record(EMAIL, "Founder", PASSWORD)])
    )
    admin_auth._FAILED._misses.clear()


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app, follow_redirects=False)


def sign_in(client: TestClient, password: str = PASSWORD, email: str = EMAIL, next_path: str = "/admin"):
    return client.post("/admin/login", data={"email": email, "password": password, "next": next_path})


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/admin"),
        ("GET", "/admin/venue/akula-jubanovyh"),
    ],
)
def test_pages_send_anonymous_visitors_to_login(client: TestClient, method: str, path: str) -> None:
    res = client.request(method, path)
    assert res.status_code == 303
    assert res.headers["location"].startswith("/admin/login?next=/admin")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/v1/admin/sheet-tenants"),
        ("GET", "/v1/admin/overview"),
        ("GET", "/v1/admin/venues/akula-jubanovyh/debug"),
        ("POST", "/v1/admin/tenants"),
        ("GET", "/v1/admin/venues/akula-jubanovyh/review-pairs"),
        ("POST", "/v1/admin/venues/akula-jubanovyh/users/merge"),
        ("POST", "/v1/admin/venues/akula-jubanovyh/users/u1/delete"),
        ("GET", "/v1/admin/venues/akula-jubanovyh/users/u1/face.jpg"),
        ("GET", "/v1/venues"),
        ("POST", "/v1/venues"),
        ("POST", "/v1/venues/akula-jubanovyh/launch"),
        ("PATCH", "/v1/venues/akula-jubanovyh/quality-policy"),
        ("POST", "/v1/venues/akula-jubanovyh/faces/merge"),
        ("DELETE", "/v1/venues/akula-jubanovyh/faces/u1"),
        ("GET", "/v1/cameras"),
        ("POST", "/v1/cameras"),
        ("DELETE", "/v1/cameras/aa:bb"),
        ("GET", "/v1/pending-devices"),
        ("DELETE", "/v1/pending-devices/aa:bb"),
        ("PATCH", "/v1/users/u1/role"),
        ("PATCH", "/v1/users/u1/profile"),
        ("GET", "/v1/users/u1"),
        ("GET", "/v1/monitoring/last-reject"),
        ("GET", "/v1/monitoring/last-reject.jpg"),
        ("GET", "/v1/debug/last-reject.jpg"),
    ],
)
def test_console_api_refuses_anonymous_calls(client: TestClient, method: str, path: str) -> None:
    res = client.request(method, path)
    assert res.status_code == 401, (method, path, res.status_code)


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/health"),
        ("GET", "/v1/venues/no-such-venue"),
        ("GET", "/v1/users/no-such-user/face.jpg?venue_id=no-such-venue"),
        ("POST", "/api/v1/face-ingest"),
        ("POST", "/v1/camera/alarm"),
        ("POST", "/v1/telegram/webhook/no-such-venue"),
        ("GET", "/v1/analytics/export"),
    ],
)
def test_cameras_webhooks_and_dashboard_reads_are_not_gated(
    client: TestClient, method: str, path: str
) -> None:
    res = client.request(method, path)
    assert res.status_code not in (401, 303, 503), (method, path, res.status_code)


def test_wrong_password_is_refused(client: TestClient) -> None:
    res = sign_in(client, password="nope")
    assert res.status_code == 401
    assert admin_auth.SESSION_COOKIE not in res.cookies


def test_unknown_email_is_refused(client: TestClient) -> None:
    assert sign_in(client, email="stranger@example.com").status_code == 401


def test_sign_in_opens_pages_and_api_and_sign_out_closes_them(client: TestClient) -> None:
    res = sign_in(client, next_path="/admin/venue/akula-jubanovyh")
    assert res.status_code == 303
    assert res.headers["location"] == "/admin/venue/akula-jubanovyh"
    cookie = res.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie

    assert client.get("/admin").status_code == 200
    assert client.get("/v1/admin/me").json()["email"] == EMAIL
    assert client.get("/v1/venues").status_code == 200

    assert client.get("/admin/logout").status_code == 303
    assert client.get("/admin").status_code == 303
    assert client.get("/v1/venues").status_code == 401


def test_five_misses_lock_the_login_even_for_the_right_password(client: TestClient) -> None:
    for _ in range(admin_auth.MAX_FAILED_LOGINS):
        assert sign_in(client, password="nope").status_code == 401
    assert sign_in(client).status_code == 429


def test_tampered_or_expired_cookie_is_refused(client: TestClient) -> None:
    good = admin_auth.encode_session(EMAIL)
    payload, _, signature = good.partition(".")
    assert admin_auth.decode_session(good)["email"] == EMAIL
    assert admin_auth.decode_session(f"{payload}.{signature[:-2]}xx") is None
    assert admin_auth.decode_session(admin_auth.encode_session("stranger@example.com")) is None
    old = admin_auth.encode_session(EMAIL, now=0)
    assert admin_auth.decode_session(old) is None


def test_removed_account_is_signed_out_immediately(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sign_in(client)
    assert client.get("/admin").status_code == 200
    monkeypatch.setenv(
        "ADMIN_USERS_JSON",
        json.dumps([admin_auth.new_user_record("someone-else@example.com", "Else", "x" * 12)]),
    )
    assert client.get("/admin").status_code == 303


def test_job_secret_opens_the_api_but_not_the_pages(client: TestClient) -> None:
    headers = {"X-Internal-Job-Secret": "test-job-secret"}
    assert client.get("/v1/venues", headers=headers).status_code == 200
    assert client.get("/v1/venues", headers={"X-Internal-Job-Secret": "wrong"}).status_code == 401
    assert client.get("/admin", headers=headers).status_code == 303


def test_missing_configuration_closes_the_console(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ADMIN_USERS_JSON")
    assert client.get("/admin").status_code == 503
    assert client.get("/v1/venues").status_code == 503
    assert client.get("/admin/login").status_code == 503
    assert client.get("/health").status_code == 200


def test_old_ops_addresses_lead_to_the_new_ones(client: TestClient) -> None:
    assert client.get("/ops").headers["location"] == "/admin"
    assert client.get("/ops/main/akula-jubanovyh").headers["location"] == "/admin/venue/akula-jubanovyh"
    res = client.post("/v1/ops/venues/akula-jubanovyh/users/merge?x=1")
    assert res.status_code == 308
    assert res.headers["location"] == "/v1/admin/venues/akula-jubanovyh/users/merge?x=1"


@pytest.mark.parametrize(
    "target",
    ["https://evil.example", "//evil.example", "/admin//evil.example", "/analytics", "/admin/login", ""],
)
def test_login_never_redirects_outside_the_console(target: str) -> None:
    assert admin_auth.safe_next(target) == "/admin"


def test_visitor_data_needs_the_dashboard_key_once_it_is_set(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DASHBOARD_API_KEY", "test-dashboard-key")
    export = "/v1/analytics/export?venue_id=no-such-venue"
    face = "/v1/users/u1/face.jpg?venue_id=no-such-venue"
    assert client.get(export).status_code == 401
    assert client.get(face).status_code == 401
    assert client.get("/v1/analytics/visitors?venue_id=no-such-venue").status_code == 401
    key = {"X-Dashboard-Key": "test-dashboard-key"}
    assert client.get(export, headers=key).status_code == 404
    assert client.get(face, headers=key).status_code == 404
    assert client.get(export, headers={"X-Dashboard-Key": "wrong"}).status_code == 401
