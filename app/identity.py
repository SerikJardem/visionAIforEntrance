"""Identity merge / split / duplicate review for venue self-serve cleanup."""

from __future__ import annotations

import logging
import math
import os
import uuid
from typing import Any

LOG = logging.getLogger("sj-test-vision.identity")

FACE_MERGE_AUTO_THRESHOLD = float(os.getenv("FACE_MERGE_AUTO_THRESHOLD", "0.70"))
# /admin Дубли review floor — show pairs from this cosine up (auto-merge stays higher).
FACE_MERGE_REVIEW_MIN = float(os.getenv("FACE_MERGE_REVIEW_MIN", "0.39"))
# Near-miss creates (below match) still land in Дубли — same floor as merge review.
FACE_CREATE_REVIEW_MIN = float(os.getenv("FACE_CREATE_REVIEW_MIN", "0.39"))


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 1e-12:
        return 0.0
    return float(dot / denom)


_PLACEHOLDER_NAMES = {
    "сотрудник",
    "сотрудница",
    "employee",
    "staff",
    "worker",
    "без имени",
    "unknown",
    "n/a",
    "na",
}


def _is_placeholder_name(value: Any) -> bool:
    text = str(value or "").strip().casefold()
    return (not text) or text in _PLACEHOLDER_NAMES


def _richer_text(primary: Any, secondary: Any) -> str:
    """Keep the more informative non-empty string.

    Real personal names beat generic placeholders like «Сотрудник», even when
    the placeholder is longer. Otherwise longer wins.
    """
    a = str(primary or "").strip()
    b = str(secondary or "").strip()
    if not a:
        return b
    if not b:
        return a
    a_ph = _is_placeholder_name(a)
    b_ph = _is_placeholder_name(b)
    if a_ph and not b_ph:
        return b
    if b_ph and not a_ph:
        return a
    return a if len(a) >= len(b) else b


def pick_survivor(
    users: Any,
    venue_id: str,
    user_a: str,
    user_b: str,
    *,
    vectors: Any,
    collection: str,
) -> tuple[str, str]:
    """Return (survivor_id, loser_id). Prefer named, then better face etalon, then more vectors."""
    a = users.get(venue_id, user_a) or {"user_id": user_a}
    b = users.get(venue_id, user_b) or {"user_id": user_b}
    pts_a = vectors.list_user_points(collection, user_a, limit=50)
    pts_b = vectors.list_user_points(collection, user_b, limit=50)
    name_a = str(a.get("display_name") or "").strip()
    name_b = str(b.get("display_name") or "").strip()
    # Placeholders like «Сотрудник» do not count as a real name — prefer the
    # labeled identity (vectors still move onto the survivor either way).
    named_a = bool(name_a) and not _is_placeholder_name(name_a)
    named_b = bool(name_b) and not _is_placeholder_name(name_b)
    if named_a and not named_b:
        return user_a, user_b
    if named_b and not named_a:
        return user_b, user_a
    qa = float(a.get("face_quality") or 0.0)
    qb = float(b.get("face_quality") or 0.0)
    if abs(qa - qb) > 1e-9:
        return (user_a, user_b) if qa > qb else (user_b, user_a)
    has_face_a = bool(users.face_bytes(a))
    has_face_b = bool(users.face_bytes(b))
    if has_face_a and not has_face_b:
        return user_a, user_b
    if has_face_b and not has_face_a:
        return user_b, user_a
    if len(pts_a) != len(pts_b):
        return (user_a, user_b) if len(pts_a) > len(pts_b) else (user_b, user_a)
    created_a = float(a.get("created_at") or 0)
    created_b = float(b.get("created_at") or 0)
    if created_a and created_b and created_a != created_b:
        return (user_a, user_b) if created_a < created_b else (user_b, user_a)
    return (user_a, user_b) if user_a <= user_b else (user_b, user_a)

def merge_users(
    users: Any,
    vectors: Any,
    *,
    venue_id: str,
    collection: str,
    user_a: str,
    user_b: str,
    actor: str = "",
    score: float | None = None,
) -> dict[str, Any]:
    """Merge two retail identities without losing historical visits.

    Rule (retail + HoReCa analytics): rewrite visit history onto the survivor
    *before* marking the loser ``merged_into``. Deleting vectors/templates must
    never orphan past visits under the discarded Face ID.
    """
    if user_a == user_b:
        return {"ok": False, "error": "same_user"}
    left = users.get(venue_id, user_a)
    right = users.get(venue_id, user_b)
    if not left or not right:
        return {"ok": False, "error": "user_not_found"}
    if left.get("merged_into") or right.get("merged_into"):
        return {"ok": False, "error": "already_merged"}
    survivor_id, loser_id = pick_survivor(
        users, venue_id, user_a, user_b, vectors=vectors, collection=collection
    )
    survivor = users.get(venue_id, survivor_id) or {}
    loser = users.get(venue_id, loser_id) or {}
    # Prefer richer name/comment (non-empty / longer), never wipe good text with empty.
    patch: dict[str, Any] = {}
    richer_name = _richer_text(survivor.get("display_name"), loser.get("display_name"))
    if richer_name and richer_name != str(survivor.get("display_name") or "").strip():
        patch["display_name"] = richer_name
    richer_comment = _richer_text(survivor.get("comment"), loser.get("comment"))
    if richer_comment and richer_comment != str(survivor.get("comment") or "").strip():
        patch["comment"] = richer_comment
    if patch:
        users.set_profile(venue_id, survivor_id, **patch)
    if str(survivor.get("role") or "") != "employee" and str(loser.get("role") or "") == "employee":
        users.set_role(venue_id, survivor_id, "employee")
    # Keep the better face etalon (quality), or any face if survivor has none.
    surv_q = float(survivor.get("face_quality") or 0.0)
    lose_q = float(loser.get("face_quality") or 0.0)
    lose_face = users.face_bytes(loser) or b""
    surv_face = users.face_bytes(survivor) or b""
    if lose_face and (not surv_face or lose_q > surv_q + 1e-9):
        users.set_last_face(
            venue_id,
            survivor_id,
            lose_face,
            quality=lose_q,
            gender=str(loser.get("gender") or survivor.get("gender") or "") or None,
            age_range=str(loser.get("age_range") or survivor.get("age_range") or "") or None,
            force=True,
        )
    # Keep the later employee work-day alert claim so a merge cannot re-spam.
    surv_win = float(survivor.get("employee_alert_window_start") or 0.0)
    lose_win = float(loser.get("employee_alert_window_start") or 0.0)
    if lose_win > surv_win:
        users.set_employee_alert_window(venue_id, survivor_id, lose_win)

    moved = 0
    for point in vectors.list_user_points(collection, loser_id, limit=100):
        if vectors.set_point_user_id(collection, point["id"], survivor_id):
            moved += 1
    visits = users.reattribute_visits(venue_id, loser_id, survivor_id)
    users.mark_merged(venue_id, loser_id, survivor_id)
    users.write_audit(
        venue_id,
        "merge",
        actor=actor,
        detail={
            "survivor": survivor_id,
            "loser": loser_id,
            "vectors_moved": moved,
            "visits_moved": visits,
            "score": score,
        },
    )
    # Close open review pairs involving either id.
    for pair in users.list_review_pairs(venue_id, status="pending", limit=50):
        if {pair.get("user_a"), pair.get("user_b")} & {user_a, user_b}:
            users.set_review_status(str(pair["pair_id"]), "accepted" if score and score >= FACE_MERGE_AUTO_THRESHOLD else "merged")
    survivor = users.get(venue_id, survivor_id) or survivor
    # Never ship last_face_b64 in API payloads — megabyte JPEGs break /admin Merge UX.
    survivor_out = {k: v for k, v in dict(survivor).items() if k != "last_face_b64"}
    return {
        "ok": True,
        "survivor": survivor_out,
        "loser_id": loser_id,
        "vectors_moved": moved,
        "visits_moved": visits,
    }


def split_vector(
    users: Any,
    vectors: Any,
    *,
    venue_id: str,
    collection: str,
    user_id: str,
    point_id: str,
    actor: str = "",
) -> dict[str, Any]:
    source = users.get(venue_id, user_id)
    if not source or source.get("merged_into"):
        return {"ok": False, "error": "user_not_found"}
    points = vectors.list_user_points(collection, user_id, limit=100, with_vectors=True)
    target = next((p for p in points if str(p.get("id")) == str(point_id)), None)
    if not target:
        return {"ok": False, "error": "point_not_found"}
    if len(points) <= 1:
        return {"ok": False, "error": "only_one_face"}
    new_id = str(uuid.uuid4())
    created = users.upsert(venue_id, new_id, role=str(source.get("role") or "visitor"))
    if not vectors.set_point_user_id(collection, point_id, new_id):
        return {"ok": False, "error": "move_failed"}
    users.write_audit(
        venue_id,
        "split",
        actor=actor,
        detail={"from_user": user_id, "new_user": new_id, "point_id": point_id},
    )
    return {"ok": True, "user": created, "point_id": point_id}


def best_pair_score(
    vectors: Any,
    collection: str,
    user_a: str,
    user_b: str,
) -> float:
    pts_a = vectors.list_user_points(collection, user_a, limit=5, with_vectors=True)
    pts_b = vectors.list_user_points(collection, user_b, limit=5, with_vectors=True)
    best = 0.0
    for pa in pts_a:
        va = pa.get("vector") or []
        if not va:
            continue
        for pb in pts_b:
            vb = pb.get("vector") or []
            if not vb:
                continue
            best = max(best, _cosine(va, vb))
    return best


class _ScanGalleries:
    """Reads each person's gallery once per scan.

    A scan compares every pair of people, and a gallery read is a network call.
    """

    def __init__(self, vectors: Any) -> None:
        self._vectors = vectors
        self._cache: dict[tuple[str, str, int, bool], list[dict[str, Any]]] = {}

    def list_user_points(
        self,
        collection: str,
        user_id: str,
        limit: int = 50,
        *,
        with_vectors: bool = False,
    ) -> list[dict[str, Any]]:
        key = (collection, user_id, limit, with_vectors)
        if key not in self._cache:
            self._cache[key] = self._vectors.list_user_points(
                collection, user_id, limit=limit, with_vectors=with_vectors
            )
        return self._cache[key]

    def forget(self, *user_ids: str) -> None:
        """A merge moved these people's faces; read them again next time."""
        for key in [k for k in self._cache if k[1] in user_ids]:
            del self._cache[key]


def _reviewable_face(users: Any, venue_id: str, user: dict[str, Any] | None) -> bool:
    """True when the profile has a thumb humans can review (square-ish, min size)."""
    from .face_thumb import thumb_looks_usable

    if not user:
        return False
    face = users.face_bytes(user)
    if thumb_looks_usable(face):
        return True
    return False


def pairs_above_review_min(
    pairs: list[dict[str, Any]],
    *,
    min_score: float | None = None,
) -> list[dict[str, Any]]:
    """Keep only Дубли pairs at/above the global review floor (default 0.39)."""
    floor = FACE_MERGE_REVIEW_MIN if min_score is None else float(min_score)
    return [p for p in pairs if float(p.get("score") or 0.0) >= floor]


def prune_subthreshold_pending(users: Any, venue_id: str) -> int:
    """Skip pending pairs below FACE_MERGE_REVIEW_MIN so /admin + Telegram stay clean."""
    pruned = 0
    for pair in users.list_review_pairs(venue_id, status="pending", limit=2000):
        if float(pair.get("score") or 0.0) >= FACE_MERGE_REVIEW_MIN:
            continue
        pid = str(pair.get("pair_id") or "")
        if not pid:
            continue
        try:
            users.set_review_status(pid, "skipped")
            pruned += 1
        except Exception:
            LOG.exception("failed to prune subthreshold pair %s", pid)
    return pruned


def enqueue_near_miss_pair(
    users: Any,
    *,
    venue_id: str,
    new_user_id: str,
    neighbor_user_id: str,
    score: float,
) -> dict[str, Any] | None:
    """Queue a create↔best-hit pair when similarity is suspiciously high but below match."""
    if not new_user_id or not neighbor_user_id or new_user_id == neighbor_user_id:
        return None
    # Same floor as offline scan /admin Дубли (0.39).
    if float(score) < FACE_MERGE_REVIEW_MIN:
        return None
    if float(score) >= FACE_MERGE_AUTO_THRESHOLD:
        return None
    left = users.get(venue_id, new_user_id) or {}
    right = users.get(venue_id, neighbor_user_id) or {}
    if not _reviewable_face(users, venue_id, left) or not _reviewable_face(
        users, venue_id, right
    ):
        return None
    return users.enqueue_review_pair(venue_id, new_user_id, neighbor_user_id, float(score))


def scan_duplicate_pairs(
    users: Any,
    vectors: Any,
    *,
    venue_id: str,
    collection: str,
    limit_users: int = 40,
) -> dict[str, Any]:
    """Compare recent active users; auto-merge >=AUTO, enqueue REVIEW_MIN..AUTO.

    Idempotent for already-pending pair_ids (counted as already_pending, not enqueued).
    Also re-opens skipped pairs once both sides again have usable faces.
    """
    pruned_low = prune_subthreshold_pending(users, venue_id)
    active = users.list_active_users(venue_id, limit=limit_users)
    by_id = {str(u["user_id"]): u for u in active if u.get("user_id")}
    auto_merged = []
    enqueued = []
    already_pending = 0
    reopened = 0

    # Recover Dubli cards that refresh marked skipped after faces were wiped.
    for pair in users.list_review_pairs(venue_id, status="skipped", limit=100):
        ua = str(pair.get("user_a") or "")
        ub = str(pair.get("user_b") or "")
        left = by_id.get(ua) or users.get(venue_id, ua)
        right = by_id.get(ub) or users.get(venue_id, ub)
        if not _reviewable_face(users, venue_id, left) or not _reviewable_face(
            users, venue_id, right
        ):
            continue
        score = float(pair.get("score") or 0.0)
        if score < FACE_MERGE_REVIEW_MIN:
            continue
        restored = users.enqueue_review_pair(venue_id, ua, ub, score)
        if restored and restored.get("created") is not False:
            reopened += 1
            enqueued.append(restored)
        elif restored:
            already_pending += 1

    galleries = _ScanGalleries(vectors)
    for i, left in enumerate(active):
        for right in active[i + 1 :]:
            score = best_pair_score(
                galleries, collection, str(left["user_id"]), str(right["user_id"])
            )
            if score < FACE_MERGE_REVIEW_MIN:
                continue
            if score >= FACE_MERGE_AUTO_THRESHOLD:
                result = merge_users(
                    users,
                    vectors,
                    venue_id=venue_id,
                    collection=collection,
                    user_a=str(left["user_id"]),
                    user_b=str(right["user_id"]),
                    actor="auto",
                    score=score,
                )
                galleries.forget(str(left["user_id"]), str(right["user_id"]))
                if result.get("ok"):
                    auto_merged.append(result)
                continue
            # Human review (ops + Telegram) needs usable square thumbs — skip hairline strips.
            if not _reviewable_face(users, venue_id, left) or not _reviewable_face(
                users, venue_id, right
            ):
                continue
            pair = users.enqueue_review_pair(
                venue_id, str(left["user_id"]), str(right["user_id"]), score
            )
            if not pair:
                continue
            if pair.get("created") is False:
                already_pending += 1
            else:
                enqueued.append(pair)
    pending = pairs_above_review_min(
        users.list_review_pairs(venue_id, status="pending", limit=200)
    )
    return {
        "ok": True,
        "auto_merged": len(auto_merged),
        "enqueued": len(enqueued),
        "already_pending": already_pending,
        "reopened": reopened,
        "pruned_below_min": pruned_low,
        "pending_count": len(pending),
        "pending": pending[:20],
    }


def refresh_review_queue(
    users: Any,
    vectors: Any,
    *,
    venue_id: str,
    collection: str,
    limit_users: int = 120,
) -> dict[str, Any]:
    """Drop only unreviewable pending pairs; keep good cards; then re-scan."""
    from .face_thumb import thumb_looks_usable

    cleared_faces = 0
    skipped_pairs = 0
    kept_pairs = 0
    pending = users.list_review_pairs(venue_id, status="pending", limit=500)
    for pair in pending:
        score = float(pair.get("score") or 0.0)
        if score < FACE_MERGE_REVIEW_MIN:
            try:
                users.set_review_status(str(pair["pair_id"]), "skipped")
                skipped_pairs += 1
            except Exception:
                LOG.exception("failed to skip subthreshold pair %s", pair.get("pair_id"))
            continue
        left = users.get(venue_id, str(pair.get("user_a") or "")) or {}
        right = users.get(venue_id, str(pair.get("user_b") or "")) or {}
        if _reviewable_face(users, venue_id, left) and _reviewable_face(
            users, venue_id, right
        ):
            kept_pairs += 1
            continue
        try:
            users.set_review_status(str(pair["pair_id"]), "skipped")
            skipped_pairs += 1
        except Exception:
            LOG.exception("failed to skip pair %s", pair.get("pair_id"))

    # Clear hairline avatars only when they fail the usable gate (next sighting can reseed).
    for row in users.list_active_users(venue_id, limit=limit_users):
        uid = str(row.get("user_id") or "")
        if not uid:
            continue
        face = users.face_bytes(row)
        if face and not thumb_looks_usable(face):
            if users.clear_last_face(venue_id, uid):
                cleared_faces += 1

    scanned = scan_duplicate_pairs(
        users,
        vectors,
        venue_id=venue_id,
        collection=collection,
        limit_users=limit_users,
    )
    return {
        "ok": True,
        "cleared_faces": cleared_faces,
        "skipped_pairs": skipped_pairs,
        "kept_pairs": kept_pairs,
        **scanned,
    }


def resolve_review(
    users: Any,
    vectors: Any,
    *,
    venue_id: str,
    collection: str,
    pair_id: str,
    same: bool,
    actor: str = "",
) -> dict[str, Any]:
    pair = users.get_review_pair(pair_id)
    if not pair or str(pair.get("venue_id")) != venue_id:
        return {"ok": False, "error": "pair_not_found"}
    if str(pair.get("status")) != "pending":
        return {"ok": False, "error": "not_pending"}
    if same:
        result = merge_users(
            users,
            vectors,
            venue_id=venue_id,
            collection=collection,
            user_a=str(pair["user_a"]),
            user_b=str(pair["user_b"]),
            actor=actor,
            score=float(pair.get("score") or 0),
        )
        users.set_review_status(pair_id, "accepted")
        users.write_audit(venue_id, "review_accept", actor=actor, detail={"pair_id": pair_id})
        return result
    users.set_review_status(pair_id, "rejected")
    users.write_audit(venue_id, "review_reject", actor=actor, detail={"pair_id": pair_id})
    return {"ok": True, "rejected": True, "pair_id": pair_id}
