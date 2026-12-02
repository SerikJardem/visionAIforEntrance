"""Keep a face profile's name and comment when an arrival already has one.

HoReCa staff type the label on a Telegram arrival. That text lives on the
arrival row. The face profile Admin reads is a different record and was often
imported blank. Filling only a blank (or placeholder) field keeps a name
someone already set on the profile.
"""

from __future__ import annotations

from typing import Any

from app.identity import _is_placeholder_name

_SKIP_GUEST_PREFIXES = ("unregistered:", "merge-ask:")


def labels_to_fill(
    profile: dict[str, Any] | None,
    *,
    name: str = "",
    comment: str = "",
) -> dict[str, str]:
    """Fields to write. Empty when the profile already has a real label."""
    current_name = str((profile or {}).get("display_name") or "").strip()
    current_comment = str((profile or {}).get("comment") or "").strip()
    incoming_name = str(name or "").strip()[:80]
    incoming_comment = str(comment or "").strip()[:500]
    patch: dict[str, str] = {}
    if incoming_name and (not current_name or _is_placeholder_name(current_name)):
        if incoming_name != current_name and not _is_placeholder_name(incoming_name):
            patch["display_name"] = incoming_name
        elif not current_name:
            patch["display_name"] = incoming_name
    if incoming_comment and not current_comment:
        patch["comment"] = incoming_comment
    return patch


def fold_latest_labels(rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    """Latest non-empty name and comment per guest. Rows must be oldest first."""
    folded: dict[str, dict[str, str]] = {}
    for row in rows:
        guest_id = str(row.get("guest_id") or "").strip()
        if not guest_id or guest_id.startswith(_SKIP_GUEST_PREFIXES):
            continue
        if str(row.get("source_kind") or "") == "merge_review":
            continue
        slot = folded.setdefault(guest_id, {"name": "", "comment": ""})
        incoming_name = str(row.get("name") or "").strip()[:80]
        incoming_comment = str(row.get("comment") or "").strip()[:500]
        if incoming_name:
            slot["name"] = incoming_name
        if incoming_comment:
            slot["comment"] = incoming_comment
    return folded


def live_profile(users: Any, venue_id: str, user_id: str) -> dict[str, Any] | None:
    """Follow merged_into so a label is written on the profile Admin still shows."""
    seen: set[str] = set()
    current = str(user_id or "").strip()
    row: dict[str, Any] | None = None
    while current and current not in seen:
        seen.add(current)
        row = users.get(venue_id, current)
        if not row:
            return None
        nxt = str(row.get("merged_into") or "").strip()
        if not nxt or nxt == current:
            return row
        current = nxt
    return row


def apply_label_map(
    users: Any,
    venue_id: str,
    labels: dict[str, dict[str, str]],
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    filled = 0
    kept = 0
    missing = 0
    for guest_id, label in labels.items():
        profile = live_profile(users, venue_id, guest_id)
        if not profile:
            missing += 1
            continue
        patch = labels_to_fill(
            profile,
            name=str(label.get("name") or ""),
            comment=str(label.get("comment") or ""),
        )
        if not patch:
            kept += 1
            continue
        filled += 1
        if dry_run:
            continue
        users.set_profile(
            venue_id,
            str(profile.get("user_id") or guest_id),
            display_name=patch.get("display_name"),
            comment=patch.get("comment"),
        )
    return {"labels_filled": filled, "labels_kept": kept, "labels_no_profile": missing}
