"""Backfill /admin employee display names from alias docs + HostAI face_users."""

from __future__ import annotations

import logging
import os
import time
from typing import Any

from .venue_segments import (
    canonicalize_venue_id,
    hostai_place_id,
    venue_id_lookup_keys,
)

LOG = logging.getLogger("sj-test-vision.staff_names")

HOSTAI_FS_DB = os.getenv("HOSTAI_FIRESTORE_DATABASE", "guest-recognition-ew4")
PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "hostai-505414")


def _name_from_profile(data: dict[str, Any]) -> str:
    for key in ("display_name", "name", "full_name", "fullName"):
        val = str(data.get(key) or "").strip()
        if val:
            return val[:80]
    first = str(data.get("first_name") or "").strip()
    last = str(data.get("last_name") or "").strip()
    joined = f"{first} {last}".strip()
    return joined[:80] if joined else ""


def consolidate_alias_names(
    vision_fs: Any,
    *,
    venue_id: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Copy non-empty names from legacy ``venue:user`` docs onto ``venue_user``."""
    vid = canonicalize_venue_id(venue_id)
    stats = {
        "venue_id": vid,
        "scanned": 0,
        "filled": 0,
        "already_named": 0,
        "dry_run": bool(dry_run),
    }
    # Map user_id → best name found on any alias doc.
    names: dict[str, str] = {}
    roles: dict[str, str] = {}
    for key in venue_id_lookup_keys(vid):
        for doc in (
            vision_fs.collection("sj_test_vision_users")
            .where("venue_id", "==", key)
            .stream()
        ):
            data = doc.to_dict() or {}
            if data.get("merged_into"):
                continue
            uid = str(data.get("user_id") or "").strip()
            if not uid:
                continue
            stats["scanned"] += 1
            name = _name_from_profile(data)
            if name and (
                uid not in names
                or len(name) > len(names[uid])
            ):
                names[uid] = name
            if str(data.get("role") or "") == "employee":
                roles[uid] = "employee"

    for uid, name in names.items():
        for key in venue_id_lookup_keys(vid):
            canon = vision_fs.collection("sj_test_vision_users").document(f"{key}_{uid}")
            snap = canon.get()
            if snap.exists:
                cur = snap.to_dict() or {}
                if str(cur.get("display_name") or "").strip():
                    stats["already_named"] += 1
                    continue
                stats["filled"] += 1
                if dry_run:
                    continue
                patch = {"display_name": name, "updated_at": time.time()}
                if roles.get(uid) == "employee" and str(cur.get("role") or "") != "employee":
                    patch["role"] = "employee"
                canon.set(patch, merge=True)
            else:
                # Materialize canonical doc from legacy colon alias when missing.
                legacy = vision_fs.collection("sj_test_vision_users").document(f"{key}:{uid}")
                leg = legacy.get()
                if not leg.exists:
                    continue
                data = leg.to_dict() or {}
                stats["filled"] += 1
                if dry_run:
                    continue
                payload = dict(data)
                payload["venue_id"] = key
                payload["user_id"] = uid
                payload["display_name"] = name or _name_from_profile(data)
                payload["updated_at"] = time.time()
                canon.set(payload, merge=True)
    return stats


def backfill_from_hostai_face_users(
    vision_fs: Any,
    hostai_fs: Any,
    *,
    venue_id: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Fill blank Vision employee names from HostAI ``face_users`` profiles."""
    vid = canonicalize_venue_id(venue_id)
    slug = hostai_place_id(venue_id=vid)
    stats = {
        "venue_id": vid,
        "hostai_slug": slug,
        "hostai_named": 0,
        "filled": 0,
        "dry_run": bool(dry_run),
    }
    hostai_names: dict[str, str] = {}
    for doc in (
        hostai_fs.collection("venues").document(slug).collection("face_users").stream()
    ):
        data = doc.to_dict() or {}
        if data.get("active") is False or data.get("merged_into"):
            continue
        uid = str(data.get("user_id") or doc.id).strip()
        name = _name_from_profile(data)
        if uid and name:
            hostai_names[uid] = name
    stats["hostai_named"] = len(hostai_names)

    for uid, name in hostai_names.items():
        for key in venue_id_lookup_keys(vid):
            ref = vision_fs.collection("sj_test_vision_users").document(f"{key}_{uid}")
            snap = ref.get()
            if not snap.exists:
                # Also try colon alias existence before skipping.
                legacy = vision_fs.collection("sj_test_vision_users").document(f"{key}:{uid}")
                if not legacy.get().exists:
                    continue
                data = legacy.to_dict() or {}
                if str(data.get("display_name") or "").strip():
                    continue
                stats["filled"] += 1
                if dry_run:
                    continue
                payload = dict(data)
                payload.update(
                    {
                        "venue_id": key,
                        "user_id": uid,
                        "display_name": name,
                        "updated_at": time.time(),
                    }
                )
                ref.set(payload, merge=True)
                continue
            data = snap.to_dict() or {}
            if str(data.get("display_name") or "").strip():
                continue
            stats["filled"] += 1
            if dry_run:
                continue
            ref.set({"display_name": name, "updated_at": time.time()}, merge=True)
    return stats


def apply_hostai_face_links(
    users: Any,
    *,
    venue_id: str,
    links: list[dict[str, Any]],
    dry_run: bool = False,
    roster_complete: bool = False,
    allow_empty: bool = False,
) -> dict[str, Any]:
    """Apply the HoReCa staff directory onto Vision faces.

    Links in the payload are the people still in the directory: they become
    role=employee with an active face link. When ``roster_complete`` is set,
    every other active face link and role=employee profile at this venue
    becomes a visitor and the link is turned off. That is how a person who
    was fired, marked «не работает», or removed from Справочник leaves
    Admin, Analytics, and the arrival card together.

    An empty payload does nothing unless ``allow_empty`` is also set. A failed
    sheet read must not wipe the staff list. Retail venues are not callers of
    the complete-roster path.
    """

    vid = canonicalize_venue_id(venue_id)
    stats: dict[str, Any] = {
        "venue_id": vid,
        "received": len(links),
        "promoted": 0,
        "named": 0,
        "linked": 0,
        "missing_user": 0,
        "retired": 0,
        "roster_complete": bool(roster_complete),
        "dry_run": bool(dry_run),
        "faces": [],
    }
    kept: set[str] = set()
    for raw in links:
        face_id = str(raw.get("face_id") or "").strip()
        if not face_id:
            continue
        kept.add(face_id)
        employee_id = str(raw.get("employee_id") or face_id).strip() or face_id
        name = _name_from_profile(raw) or str(raw.get("display_name") or "").strip()
        existing = users.get(vid, face_id)
        if not existing:
            stats["missing_user"] += 1
            stats["faces"].append({"face_id": face_id, "ok": False, "error": "missing_user"})
            continue
        role = str(existing.get("role") or "").strip().lower()
        cur_name = str(existing.get("display_name") or "").strip()
        need_role = role != "employee"
        need_name = bool(name) and not cur_name
        row_out: dict[str, Any] = {
            "face_id": face_id,
            "employee_id": employee_id,
            "display_name": name or cur_name,
            "need_role": need_role,
            "need_name": need_name,
        }
        if dry_run:
            stats["faces"].append(row_out)
            if need_role:
                stats["promoted"] += 1
            if need_name:
                stats["named"] += 1
            continue
        if need_name:
            users.set_profile(vid, face_id, display_name=name, comment=None)
            stats["named"] += 1
        if need_role:
            users.set_role(vid, face_id, "employee")
            stats["promoted"] += 1
        # Keep / refresh the Vision mirror of Core links (set_role also upserts).
        try:
            users.upsert_face_employee_link(
                vid,
                face_id,
                employee_id,
                display_name=name or cur_name,
                is_active=True,
            )
        except Exception as exc:
            LOG.warning("upsert face link failed venue=%s face=%s: %s", vid, face_id, exc)
        stats["linked"] += 1
        row_out["ok"] = True
        stats["faces"].append(row_out)
    if not roster_complete:
        return stats
    if not kept and not allow_empty:
        stats["refused"] = "empty_roster"
        return stats
    retire_faces: list[str] = []
    link_pairs: list[tuple[str, str]] = []
    seen_faces: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for link in users.list_face_employee_links(vid, limit=2000):
        face_id = str(link.get("face_id") or "").strip()
        if not face_id or face_id in kept:
            continue
        link_venue = str(link.get("venue_id") or vid).strip() or vid
        pair = (link_venue, face_id)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        link_pairs.append(pair)
        if face_id not in seen_faces:
            seen_faces.add(face_id)
            retire_faces.append(face_id)
    try:
        employees = users.list_employee_users(vid, limit=2000)
    except Exception as exc:
        LOG.warning("list employees for roster retire failed venue=%s: %s", vid, exc)
        employees = []
    for row in employees:
        face_id = str(row.get("user_id") or "").strip()
        if not face_id or face_id in kept or face_id in seen_faces:
            continue
        seen_faces.add(face_id)
        retire_faces.append(face_id)
    if dry_run:
        stats["retired"] = len(retire_faces)
        for face_id in retire_faces:
            stats["faces"].append({"face_id": face_id, "retire": True})
        return stats
    retired_roles: set[str] = set()
    for face_id in retire_faces:
        users.set_role(vid, face_id, "visitor")
        retired_roles.add(face_id)
        stats["retired"] += 1
    for link_venue, face_id in link_pairs:
        try:
            current = users.get_face_employee_link(link_venue, face_id)
        except Exception as exc:
            LOG.warning(
                "read face link failed venue=%s face=%s: %s", link_venue, face_id, exc
            )
            continue
        if not current or current.get("is_active") is False:
            continue
        try:
            users.upsert_face_employee_link(
                link_venue,
                face_id,
                str(current.get("employee_id") or face_id),
                display_name=str(current.get("display_name") or ""),
                is_active=False,
            )
        except Exception as exc:
            LOG.warning(
                "retire face link failed venue=%s face=%s: %s", link_venue, face_id, exc
            )
        if face_id not in retired_roles:
            users.set_role(vid, face_id, "visitor")
            retired_roles.add(face_id)
            stats["retired"] += 1
    return stats


def backfill_venue_staff_names(
    vision_fs: Any,
    *,
    venue_id: str,
    dry_run: bool = False,
    hostai_fs: Any | None = None,
) -> dict[str, Any]:
    """Alias consolidate + optional HostAI face_users name fill for one venue."""
    alias = consolidate_alias_names(vision_fs, venue_id=venue_id, dry_run=dry_run)
    hostai_stats: dict[str, Any] = {"skipped": True}
    client = hostai_fs
    if client is None:
        try:
            from google.cloud import firestore

            client = firestore.Client(project=PROJECT, database=HOSTAI_FS_DB)
        except Exception as exc:
            LOG.warning("hostai firestore unavailable: %s", exc)
            client = None
    if client is not None:
        try:
            hostai_stats = backfill_from_hostai_face_users(
                vision_fs,
                client,
                venue_id=venue_id,
                dry_run=dry_run,
            )
        except Exception as exc:
            LOG.warning("hostai name backfill failed venue=%s: %s", venue_id, exc)
            hostai_stats = {"ok": False, "error": str(exc)}
    return {
        "venue_id": canonicalize_venue_id(venue_id),
        "alias": alias,
        "hostai": hostai_stats,
    }
