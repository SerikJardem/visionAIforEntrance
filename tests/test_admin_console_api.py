"""The calls that feed the Admin pages, and what the venue route may reveal to whom."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time

import pytest

os.environ.setdefault("USE_INSIGHTFACE", "false")
os.environ.setdefault("USER_STORE", "sqlite")
os.environ.setdefault(
    "USER_DB_PATH", os.path.join(tempfile.mkdtemp(prefix="admin-console-"), "users.db")
)

from fastapi.testclient import TestClient  # noqa: E402

from app import admin_auth, sheet_tenants  # noqa: E402
from app.main import FACE_MATCH_THRESHOLD, app, tenants, users  # noqa: E402

# The app creates its tables on startup; these tests call it without starting it.
users.ensure_schema()
tenants.ensure_schema()

EMAIL = "founder@example.com"
PASSWORD = "correct horse battery staple"
JOB_KEY = {"X-Internal-Job-Secret": "test-job-secret"}
SHEET_ROW = {"venue_id": "cafe-one", "venue_name": "Cafe One", "email": "owner@example.com"}


@pytest.fixture(autouse=True)
def configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADMIN_SESSION_SECRET", "test-session-secret")
    monkeypatch.setenv("INTERNAL_JOB_SECRET", "test-job-secret")
    monkeypatch.setenv(
        "ADMIN_USERS_JSON", json.dumps([admin_auth.new_user_record(EMAIL, "Founder", PASSWORD)])
    )
    monkeypatch.delenv("DASHBOARD_API_KEY", raising=False)
    admin_auth._FAILED._misses.clear()
    # No test reads the real owners sheet.
    monkeypatch.setattr(
        sheet_tenants,
        "_fetch_rows_now",
        lambda: {"ok": True, "rows": [dict(SHEET_ROW)], "error": "", "sheet_id": "x", "cached": False},
    )
    monkeypatch.setitem(sheet_tenants._CACHE, "ts", 0.0)
    monkeypatch.setitem(sheet_tenants._CACHE, "rows", [])
    monkeypatch.setitem(sheet_tenants._CACHE, "error", "")


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app, follow_redirects=False)


@pytest.fixture()
def admin(client: TestClient) -> TestClient:
    res = client.post("/admin/login", data={"email": EMAIL, "password": PASSWORD, "next": "/admin"})
    assert res.status_code == 303
    return client


@pytest.fixture()
def cafe() -> str:
    tenants.upsert_venue(venue_id="cafe-one", name="Cafe One", product_line="horeca")
    tenants.upsert_camera(device_id="AA:01", venue_id="cafe-one", label="Door")
    return "cafe-one"


# ---------- the venue route ----------


def test_venue_route_needs_the_dashboard_key_and_never_gives_it_the_cameras(
    client: TestClient, cafe: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DASHBOARD_API_KEY", "test-dashboard-key")
    path = f"/v1/venues/{cafe}"
    assert client.get(path).status_code == 401
    assert client.get(path, headers={"X-Dashboard-Key": "wrong"}).status_code == 401
    res = client.get(path, headers={"X-Dashboard-Key": "test-dashboard-key"})
    assert res.status_code == 200
    assert res.json()["venue"]["name"] == "Cafe One"
    assert "cameras" not in res.json()
    assert "AA:01" not in res.text


def test_venue_route_lists_cameras_for_an_admin_and_for_the_job_key(
    client: TestClient, cafe: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DASHBOARD_API_KEY", "test-dashboard-key")
    path = f"/v1/venues/{cafe}"
    by_job = client.get(path, headers=JOB_KEY)
    assert by_job.status_code == 200
    assert [c["device_id"] for c in by_job.json()["cameras"]] == ["AA:01"]
    client.post("/admin/login", data={"email": EMAIL, "password": PASSWORD, "next": "/admin"})
    by_admin = client.get(path)
    assert by_admin.status_code == 200
    assert [c["device_id"] for c in by_admin.json()["cameras"]] == ["AA:01"]


def test_venue_route_keeps_cameras_back_even_when_no_dashboard_key_is_configured(
    client: TestClient, cafe: str
) -> None:
    res = client.get(f"/v1/venues/{cafe}")
    assert res.status_code == 200
    assert "cameras" not in res.json()
    assert "AA:01" not in res.text


# ---------- /admin: the venue list in one call ----------


def test_overview_needs_an_admin(client: TestClient) -> None:
    assert client.get("/v1/admin/overview").status_code == 401
    assert client.get("/v1/admin/venues/cafe-one/debug").status_code == 401


def test_overview_carries_everything_the_venue_list_shows(admin: TestClient, cafe: str) -> None:
    from app import flow_stats

    flow_stats.clear_memory()
    tenants.touch_pending_device("ZZ:99")
    flow_stats.record_flow(
        venue_id=cafe, endpoint="/api/v1/face-ingest", gate="telegram_ready", final="visitor"
    )
    body = admin.get("/v1/admin/overview").json()
    assert body["admin"]["email"] == EMAIL
    assert cafe in [v["venue_id"] for v in body["venues"]]
    venue = next(v for v in body["venues"] if v["venue_id"] == cafe)
    policy = venue["effective_quality_policy"]
    assert policy["match_threshold"] == FACE_MATCH_THRESHOLD
    assert "max_yaw_deg" in policy and "sharpness_min" in policy
    camera = next(c for c in body["cameras"] if c["device_id"] == "AA:01")
    assert {"device_id": "AA:01", "venue_id": cafe}.items() <= camera.items()
    assert camera["capture"] == {
        "view": "",
        "resolution": "",
        "shutter": "",
        "picture": "",
        "light": "",
        "note": "",
    }
    pending = [d["device_id"] for d in body["pending_devices"]]
    assert "ZZ:99" in pending and "AA:01" not in pending
    assert body["sheet"]["rows"] == [SHEET_ROW]
    assert body["core_web_url"].startswith("http")
    assert body["flow"]["total"] >= 1
    assert body["flow"]["tz"] == "Asia/Almaty"
    assert body["flow"]["gates"].get("telegram_ready", 0) >= 1
    tenants.clear_pending_device("ZZ:99")
    flow_stats.clear_memory()


def test_overview_fresh_reads_the_sheet_again(admin: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sheet_tenants._CACHE, "ts", time.time())
    monkeypatch.setitem(sheet_tenants._CACHE, "rows", [{"venue_id": "old-copy"}])
    assert admin.get("/v1/admin/overview").json()["sheet"]["rows"] == [{"venue_id": "old-copy"}]
    assert admin.get("/v1/admin/overview?fresh=1").json()["sheet"]["rows"] == [SHEET_ROW]


def test_pending_list_accepts_known_cameras_instead_of_looking_each_one_up() -> None:
    tenants.touch_pending_device("CC:03")
    tenants.touch_pending_device("DD:04")
    listed = [d["device_id"] for d in tenants.list_pending_devices(mapped_device_ids=["CC:03"])]
    assert "DD:04" in listed and "CC:03" not in listed
    # A device that turned out to be attached is also dropped from the pending table.
    assert "CC:03" not in [d["device_id"] for d in tenants.list_pending_devices()]
    tenants.clear_pending_device("DD:04")


# ---------- /admin/venue/{id}: the debug page in one call ----------


def test_venue_debug_carries_everything_the_page_shows(admin: TestClient, cafe: str) -> None:
    tenants.upsert_venue(venue_id="cafe-two", name="Cafe Two")
    tenants.upsert_camera(device_id="BB:02", venue_id="cafe-two", label="Hall")
    tenants.append_pipeline_event(venue_id=cafe, camera_id="AA:01", status="created", filename="a.jpg")
    res = admin.get(f"/v1/admin/venues/{cafe}/debug?limit=8&offset=0")
    assert res.status_code == 200
    body = res.json()
    assert body["venue"]["venue_id"] == cafe
    assert body["sheet"] == SHEET_ROW
    assert [c["device_id"] for c in body["cameras"]] == ["AA:01"]  # this venue's only
    assert {cafe, "cafe-two"} <= {v["venue_id"] for v in body["venues"]}  # for the venue switcher
    assert body["pairs"]["total"] == 0 and body["pairs"]["pairs"] == []
    assert [e["filename"] for e in body["events"]] == ["a.jpg"]
    assert body["staff"] == []
    assert body["admin"]["email"] == EMAIL


def test_venue_debug_says_when_the_venue_does_not_exist(admin: TestClient) -> None:
    assert admin.get("/v1/admin/venues/no-such-venue/debug").status_code == 404


# ---------- owners sheet: an older copy at once, renewed behind the scenes ----------


def test_page_loads_get_an_older_sheet_copy_at_once_while_it_is_renewed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renewed = threading.Event()

    def renew() -> dict:
        renewed.set()
        return {"ok": True, "rows": [dict(SHEET_ROW)], "error": "", "sheet_id": "x", "cached": False}

    monkeypatch.setattr(sheet_tenants, "_fetch_rows_now", renew)
    monkeypatch.setitem(sheet_tenants._CACHE, "ts", time.time() - 120)  # past the 45 s cache time
    monkeypatch.setitem(sheet_tenants._CACHE, "rows", [{"venue_id": "old-copy"}])

    got = sheet_tenants.fetch_tenant_rows(allow_stale=True)
    assert got["rows"] == [{"venue_id": "old-copy"}]
    assert got["stale"] is True
    assert renewed.wait(2), "the background renewal did not run"


def test_other_callers_and_very_old_copies_wait_for_the_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sheet_tenants._CACHE, "rows", [{"venue_id": "old-copy"}])
    monkeypatch.setitem(sheet_tenants._CACHE, "ts", time.time() - 120)
    assert sheet_tenants.fetch_tenant_rows()["rows"] == [SHEET_ROW]  # no allow_stale: read now
    monkeypatch.setitem(sheet_tenants._CACHE, "ts", time.time() - 3600)
    assert sheet_tenants.fetch_tenant_rows(allow_stale=True)["rows"] == [SHEET_ROW]  # too old to show
