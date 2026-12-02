"""Canonical gallery promote: sjtv_* + hostai-* ids → hostai_{venue}_face UUIDs."""

from __future__ import annotations

import unittest
from typing import Any

from app.gallery_migrate import (
    normalize_qdrant_point_id,
    promote_venue_galleries,
    venue_face_collections,
)


class _Ref:
    def __init__(self, store: "_Store", doc_id: str) -> None:
        self._store = store
        self.id = doc_id
        self.path = f"sj_test_vision_vectors/{doc_id}"


class _Doc:
    def __init__(self, store: "_Store", doc_id: str, data: dict[str, Any]) -> None:
        self.id = doc_id
        self._data = data
        self.reference = _Ref(store, doc_id)

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)


class _Batch:
    def __init__(self, store: "_Store") -> None:
        self._store = store
        self._ops: list[tuple[str, str, dict[str, Any] | None]] = []

    def set(self, ref: _Ref, payload: dict[str, Any], merge: bool = False) -> None:
        self._ops.append(("set", ref.id, payload))

    def delete(self, ref: _Ref) -> None:
        self._ops.append(("delete", ref.id, None))

    def commit(self) -> None:
        for kind, doc_id, payload in self._ops:
            if kind == "set" and payload is not None:
                self._store.docs[doc_id] = payload
            elif kind == "delete":
                self._store.docs.pop(doc_id, None)
        self._ops.clear()


class _Collection:
    def __init__(self, store: "_Store") -> None:
        self._store = store

    def stream(self):
        for doc_id, data in list(self._store.docs.items()):
            yield _Doc(self._store, doc_id, data)

    def document(self, doc_id: str) -> _Ref:
        return _Ref(self._store, doc_id)


class _Store:
    def __init__(self, docs: dict[str, dict[str, Any]]) -> None:
        self.docs = docs

    def collection(self, name: str) -> _Collection:
        assert name == "sj_test_vision_vectors"
        return _Collection(self)

    def batch(self) -> _Batch:
        return _Batch(self)


class GalleryMigrateTests(unittest.TestCase):
    def test_normalize_strips_hostai_prefix(self) -> None:
        raw = "hostai-06c62b14-daee-53c9-b764-ceca068ca22f"
        self.assertEqual(
            normalize_qdrant_point_id(raw),
            "06c62b14-daee-53c9-b764-ceca068ca22f",
        )
        self.assertEqual(
            normalize_qdrant_point_id("0c86a01b-6552-4d10-9a5c-2b921d44b221"),
            "0c86a01b-6552-4d10-9a5c-2b921d44b221",
        )

    def test_venue_collections_include_legacy(self) -> None:
        names = venue_face_collections("akula-jubanovyh")
        self.assertEqual(names[0], "hostai_akula-jubanovyh_face")
        self.assertIn("sjtv_akula-jubanovyh_face", names)

    def test_promote_moves_sjtv_and_normalizes_hostai_prefix(self) -> None:
        uid = "290456df-057c-4f62-9798-5f84a3044f16"
        vec = [0.1] * 512
        store = _Store(
            {
                "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa": {
                    "collection": "sjtv_akula-jubanovyh_face",
                    "vector": vec,
                    "payload": {
                        "user_id": uid,
                        "face_quality": 10.0,
                        "associated_at": 1.0,
                    },
                },
                "hostai-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb": {
                    "collection": "hostai_akula-jubanovyh_face",
                    "vector": vec,
                    "payload": {
                        "user_id": uid,
                        "face_quality": 20.0,
                        "associated_at": 2.0,
                        "hostai_template_id": "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
                    },
                },
            }
        )
        stats = promote_venue_galleries(
            store,
            venue_id="akula-jubanovyh",
            max_associations=12,
            dry_run=False,
        )
        self.assertEqual(stats["users"], 1)
        self.assertEqual(stats["kept"], 2)
        self.assertGreaterEqual(stats["written"], 1)
        # Legacy UUID doc stays, collection field flipped to primary.
        self.assertIn("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa", store.docs)
        self.assertEqual(
            store.docs["aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"]["collection"],
            "hostai_akula-jubanovyh_face",
        )
        self.assertEqual(
            store.docs["aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"]["payload"].get(
                "migrated_from"
            ),
            "sjtv_akula-jubanovyh_face",
        )
        # hostai-{uuid} rewritten to bare UUID; prefixed id removed.
        self.assertIn("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", store.docs)
        self.assertEqual(
            store.docs["bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"]["collection"],
            "hostai_akula-jubanovyh_face",
        )
        self.assertNotIn(
            "hostai-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb", store.docs
        )
        primary_docs = [
            d
            for d in store.docs.values()
            if d.get("collection") == "hostai_akula-jubanovyh_face"
        ]
        self.assertEqual(len(primary_docs), 2)


if __name__ == "__main__":
    unittest.main()
