"""Product-line tenancy: retail vs HoReCa.

Same technical backend for every Vision venue:
  edge → Vision recognize → enqueue HostAI ``/guest-arrivals`` → Admin Celery Telegram.

Product-line differences are config only:
- which Telegram bot / recipients (HoReCa open-shift staff vs retail channel)
- whether Google Sheet schedule sync runs (HoReCa)

Vision never steals HoReCa staff-bot webhooks; it only POSTs guest-arrival events.
"""

from __future__ import annotations

from typing import Any

PRODUCT_RETAIL = "retail"
PRODUCT_HORECA = "horeca"
PRODUCT_LINES = frozenset({PRODUCT_RETAIL, PRODUCT_HORECA})

VISION_HOSTAI = "hostai"
VISION_SJ_TEST = "sj-test-vision"
# Logical aliases accepted by normalize_vision_backend (map → VISION_SJ_TEST).
VISION_ALIASES = frozenset({"sjtv", "sj-test", "vision", "retail-vision", "hostai-vision"})
VISION_BACKENDS = frozenset({VISION_HOSTAI, VISION_SJ_TEST})

# Canonical map: VM Postgres venues.slug == analytics venue_id.
# Do not invent marketing slugs (e.g. there is no shishka-premium id).
HORECA_VENUES: dict[str, dict[str, str]] = {
    "hookahplace-estet-2": {
        "name": "Hookah Place Estet",
        "vm_slug": "hookahplace-estet-2",
        "notes": "Active Estet; sibling hookahplace-estet was renamed to shishka-markova",
    },
    "ng-7hills": {
        "name": "NG 7hills",
        "vm_slug": "ng-7hills",
        "notes": "Edge posts face-ingest directly",
    },
    "ng-markova": {
        "name": "NG Markova",
        "vm_slug": "ng-markova",
        "notes": "Camera-ingest → Admin forward → face-ingest (same Vision path)",
    },
    "shishka-markova": {
        "name": "Shishka Premium",
        "vm_slug": "shishka-markova",
        "notes": "Marketing name Shishka Premium; slug remains shishka-markova",
    },
    "hookahplace-metropole": {
        "name": "Hookah Place Metropole",
        "vm_slug": "hookahplace-metropole",
        "notes": "HoReCa ledger; no live cameras yet — Vision-ready when mapped",
    },
    "negorchit-jeltoqsan": {
        "name": "NG Jeltoqsan",
        "vm_slug": "negorchit-jeltoqsan",
        "notes": "HoReCa ledger; no live cameras yet — Vision-ready when mapped",
    },
}

RETAIL_VENUES: dict[str, dict[str, str]] = {
    "akula-jubanovyh": {
        "name": "Akula Jubanovyh",
        "vm_slug": "akula-jubanovyh",
        "notes": "Retail on Vision; Telegram via HostAI guest-arrival (channel recipient)",
    },
}

# Edge / legacy ids that must resolve to the HostAI + analytics canonical slug.
VENUE_ID_ALIASES: dict[str, str] = {
    "ng7hills": "ng-7hills",
    "ng_7hills": "ng-7hills",
    "ng-7-hills": "ng-7hills",
}

# Physical Qdrant / Firestore id for venues whose live index predates the
# canonical HostAI slug (edge wrote venue_id=ng7hills). Used only as a legacy
# read alias — new writes use hostai_{canonical}_face.
STORAGE_VENUE_IDS: dict[str, str] = {
    "ng-7hills": "ng7hills",
}

# HoReCa venues that recognize on Vision (face-ingest or Admin camera-ingest
# forward → face-ingest). Telegram still fans out through HostAI guest-arrival
# via the bridge. Admin forward_capture sends ALL mapped venues here — this set
# drives bridge defaults, quality policy, and gallery-skip coverage.
VISION_CUTOVER_VENUES: frozenset[str] = frozenset(HORECA_VENUES.keys())

# Stable edge device_id → canonical venue_id for /admin camera map + docs.
# Optional when payloads always carry venue_id; still register under /admin.
# Many HoReCa edges still arrive via hostai-camera-ingest; Admin forwards to
# face-ingest. On-box URL flip to face-ingest remains the long-term producer cutover.
CUTOVER_DEVICE_IDS: dict[str, str] = {
    "ng-7hills-domophone": "ng-7hills",
    "hookahplace-estet-2-domophone": "hookahplace-estet-2",
    "24:48:45:48:77:37": "hookahplace-estet-2",
    "55218000-eff9-11b4-8397-244845487737": "hookahplace-estet-2",
    "shishka-markova-domophone": "shishka-markova",
    "shisha_markova": "shishka-markova",
    "65adc000-40e9-11b5-83fe-24484599c9ad": "shishka-markova",
    "ng-markova-street": "ng-markova",
    "31501CCPSF27F8D": "ng-markova",
    "ng-markova-domophone": "ng-markova",
}

# Historical / retired VM slugs — never treat as analytics tenants by accident.
RETIRED_VM_SLUGS = frozenset({"hookahplace-estet"})


def canonicalize_venue_id(venue_id: str) -> str:
    """Map legacy edge ids (e.g. ng7hills) onto HostAI canonical slugs."""
    raw = str(venue_id or "").strip().lower()
    if not raw:
        return ""
    return VENUE_ID_ALIASES.get(raw, raw)


def storage_venue_id(venue_id: str) -> str:
    """Legacy physical id for pre-cutover Qdrant/Firestore rows (e.g. ng7hills)."""
    vid = canonicalize_venue_id(venue_id)
    return STORAGE_VENUE_IDS.get(vid, vid)


def _safe_collection_token(venue_id: str) -> str:
    raw = canonicalize_venue_id(venue_id) or str(venue_id or "").strip().lower()
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in raw)[:80]


def face_collection_name(venue_id: str, crop_type: str = "face") -> str:
    """Production Qdrant collection: hostai_{canonical_venue}_{crop}.

    Matches HostAI VM index naming (hostai_<slug>_face) so Vision and Admin
    share one hierarchy. No sjtv_ / test prefixes on new writes.
    """
    crop = str(crop_type or "face").strip().lower() or "face"
    return f"hostai_{_safe_collection_token(venue_id)}_{crop}"


def legacy_face_collections(venue_id: str, crop_type: str = "face") -> list[str]:
    """Older Vision collection names to read until import finishes."""
    crop = str(crop_type or "face").strip().lower() or "face"
    names: list[str] = []
    for key in venue_id_lookup_keys(venue_id):
        token = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)[:80]
        if not token:
            continue
        for prefix in ("sjtv", "hostai"):
            name = f"{prefix}_{token}_{crop}"
            if name not in names:
                names.append(name)
    primary = face_collection_name(venue_id, crop)
    return [name for name in names if name != primary]


def venue_id_lookup_keys(venue_id: str) -> list[str]:
    """Ordered unique venue ids to try when reading pre-alias Firestore rows."""
    raw = str(venue_id or "").strip().lower()
    canon = canonicalize_venue_id(raw)
    storage = storage_venue_id(canon)
    keys: list[str] = []
    for key in (
        canon,
        storage,
        raw,
        *(alias for alias, target in VENUE_ID_ALIASES.items() if target == canon),
    ):
        if key and key not in keys:
            keys.append(key)
    return keys


def normalize_product_line(value: str | None, *, venue_id: str = "") -> str:
    raw = str(value or "").strip().lower()
    if raw in PRODUCT_LINES:
        return raw
    vid = canonicalize_venue_id(venue_id)
    if vid in HORECA_VENUES:
        return PRODUCT_HORECA
    if vid in RETAIL_VENUES:
        return PRODUCT_RETAIL
    return PRODUCT_RETAIL


def normalize_vision_backend(
    value: str | None,
    *,
    product_line: str | None = None,
    venue_id: str = "",
) -> str:
    raw = str(value or "").strip().lower().replace("_", "-")
    if raw in VISION_ALIASES:
        raw = VISION_SJ_TEST
    if raw in {"vm", "fastapi", "fast-api", "hostai-vm", "hostai-admin", "admin"}:
        raw = VISION_HOSTAI
    if raw in VISION_BACKENDS:
        return raw
    vid = canonicalize_venue_id(venue_id)
    if vid in VISION_CUTOVER_VENUES:
        return VISION_SJ_TEST
    line = normalize_product_line(product_line, venue_id=vid)
    # Retail already lives on Vision. HoReCa stays on Admin ingest until cut over.
    return VISION_SJ_TEST if line == PRODUCT_RETAIL else VISION_HOSTAI


def is_horeca(venue: dict[str, Any] | None = None, *, venue_id: str = "") -> bool:
    if venue:
        return normalize_product_line(
            venue.get("product_line"),
            venue_id=str(venue.get("venue_id") or venue_id),
        ) == PRODUCT_HORECA
    return normalize_product_line(None, venue_id=venue_id) == PRODUCT_HORECA


def uses_vision_telegram(venue: dict[str, Any] | None = None, *, venue_id: str = "") -> bool:
    """Legacy Vision-owned Telegram webhooks (off when HostAI bridge owns delivery)."""
    if uses_hostai_telegram_bridge(venue, venue_id=venue_id):
        return False
    return not is_horeca(venue, venue_id=venue_id)


def uses_hostai_telegram_bridge(
    venue: dict[str, Any] | None = None, *, venue_id: str = ""
) -> bool:
    """All Vision-recognized venues notify via HostAI ``/guest-arrivals``."""
    backend = normalize_vision_backend(
        (venue or {}).get("vision_backend") if venue else None,
        product_line=(venue or {}).get("product_line") if venue else None,
        venue_id=str((venue or {}).get("venue_id") or venue_id),
    )
    return backend == VISION_SJ_TEST


def hostai_place_id(venue: dict[str, Any] | None = None, *, venue_id: str = "") -> str:
    """VM Postgres venues.slug used by POST /guest-arrivals/{slug}."""
    vid = canonicalize_venue_id(str((venue or {}).get("venue_id") or venue_id))
    if venue:
        override = str(venue.get("hostai_slug") or "").strip().lower()
        if override:
            return canonicalize_venue_id(override)
    meta = HORECA_VENUES.get(vid) or RETAIL_VENUES.get(vid) or {}
    return str(meta.get("vm_slug") or vid)


def horeca_sync_targets() -> list[dict[str, str]]:
    rows = []
    for venue_id, meta in HORECA_VENUES.items():
        rows.append(
            {
                "venue_id": venue_id,
                "vm_slug": meta["vm_slug"],
                "name": meta["name"],
                "product_line": PRODUCT_HORECA,
            }
        )
    return rows
