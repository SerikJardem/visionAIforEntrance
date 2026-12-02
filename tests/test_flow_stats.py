"""Daily Admin Sankey counters (venue → endpoint → ready/rejected → finals)."""

from __future__ import annotations

from app import flow_stats


def setup_function() -> None:
    flow_stats.clear_memory()


def test_normalize_endpoint_aliases() -> None:
    assert flow_stats.normalize_endpoint("/api/v1/face-ingest") == "face-ingest"
    assert flow_stats.normalize_endpoint("/api/v1/camera-ingest/foo") == "camera-ingest"
    assert flow_stats.normalize_endpoint("/v1/camera/alarm") == "camera-alarm"


def test_record_builds_sankey_links() -> None:
    flow_stats.record_flow(
        venue_id="cafe-one", endpoint="/api/v1/face-ingest", gate="telegram_ready", final="visitor"
    )
    flow_stats.record_flow(
        venue_id="cafe-one", endpoint="/api/v1/face-ingest", gate="telegram_ready", final="cooldown"
    )
    flow_stats.record_flow(
        venue_id="cafe-one", endpoint="/api/v1/camera-ingest", gate="rejected"
    )
    flow_stats.record_flow(
        venue_id="bar-two", endpoint="/api/v1/face-ingest", gate="telegram_ready", final="employee"
    )
    snap = flow_stats.snapshot(venue_names={"cafe-one": "Cafe One", "bar-two": "Bar Two"})
    assert snap["total"] == 4
    assert snap["endpoints"]["face-ingest"] == 3
    assert snap["endpoints"]["camera-ingest"] == 1
    assert snap["gates"]["telegram_ready"] == 3
    assert snap["gates"]["rejected"] == 1
    assert snap["finals"] == {"visitor": 1, "cooldown": 1, "employee": 1}
    labels = {v["id"]: v["label"] for v in snap["venues"]}
    assert labels["cafe-one"] == "Cafe One"
    assert any(l["from"] == "venue:cafe-one" and l["to"] == "endpoint:face-ingest" for l in snap["links"])
    assert any(l["from"] == "gate:telegram_ready" and l["to"] == "final:visitor" for l in snap["links"])


def test_hits_count_every_image_not_unique_visitors() -> None:
    # Two images at the endpoint, one later classified as a visitor card, one rejected.
    when = flow_stats.almaty_day
    day = "2026-11-27"
    from datetime import datetime
    from zoneinfo import ZoneInfo

    ts = datetime(2026, 11, 27, 12, 0, tzinfo=ZoneInfo("Asia/Almaty")).timestamp()
    assert when(ts) == day
    flow_stats.record_flow(
        venue_id="akula-jubanovyh", endpoint="/api/v1/face-ingest", count_hit=True, ts=ts
    )
    flow_stats.record_flow(
        venue_id="akula-jubanovyh", endpoint="/api/v1/face-ingest", count_hit=True, ts=ts
    )
    flow_stats.record_flow(
        venue_id="akula-jubanovyh",
        endpoint="/api/v1/face-ingest",
        gate="telegram_ready",
        final="visitor",
        count_hit=False,
        ts=ts,
    )
    flow_stats.record_flow(
        venue_id="akula-jubanovyh",
        endpoint="/api/v1/face-ingest",
        gate="rejected",
        count_hit=False,
        ts=ts,
    )
    snap = flow_stats.snapshot(day=day)
    assert snap["total"] == 2
    assert snap["endpoints"]["face-ingest"] == 2
    assert snap["gates"] == {"telegram_ready": 1, "rejected": 1}
    assert snap["finals"] == {"visitor": 1}
    assert snap["counts_from"] == "11:24 Asia/Almaty"
    assert snap["day_open"] == "06:00"


def test_count_day_opens_at_6am() -> None:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("Asia/Almaty")
    at_559 = datetime(2026, 11, 28, 5, 59, tzinfo=zone).timestamp()
    at_600 = datetime(2026, 11, 28, 6, 0, tzinfo=zone).timestamp()
    assert flow_stats.almaty_day(at_559) == "2026-11-27"
    assert flow_stats.almaty_day(at_600) == "2026-11-28"
    assert flow_stats.count_day_start(at_600).strftime("%Y-%m-%d %H:%M") == "2026-11-28 06:00"

