from __future__ import annotations

import unittest

from google.cloud.firestore_v1.vector import Vector

from app.identity import _ScanGalleries
from app.vector_store import VectorSearchError, VectorStore, vector_document


def _unit(*head: float) -> list[float]:
    vec = list(head) + [0.0] * (8 - len(head))
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec]


class MemoryVectorStoreTest(unittest.TestCase):
    """Local runs have no Firestore; the store must still behave the same."""

    def setUp(self) -> None:
        self.store = VectorStore()

    def test_best_match_first_with_cosine_score(self) -> None:
        near = self.store.upsert("hostai_cafe_face", _unit(1.0, 0.1), {"user_id": "ann"})
        self.store.upsert("hostai_cafe_face", _unit(0.0, 1.0), {"user_id": "bob"})
        hits = self.store.search("hostai_cafe_face", _unit(1.0), limit=5)
        self.assertEqual([h["payload"]["user_id"] for h in hits], ["ann", "bob"])
        self.assertEqual(hits[0]["id"], near)
        self.assertAlmostEqual(hits[0]["score"], 0.995037, places=5)
        self.assertAlmostEqual(hits[1]["score"], 0.0, places=6)

    def test_search_never_crosses_venues(self) -> None:
        self.store.upsert("hostai_cafe_face", _unit(1.0), {"user_id": "ann"})
        self.assertEqual(self.store.search("hostai_bar_face", _unit(1.0)), [])

    def test_search_across_merges_legacy_names_and_respects_limit(self) -> None:
        self.store.upsert("hostai_cafe_face", _unit(1.0, 0.3), {"user_id": "new"})
        self.store.upsert("sjtv_cafe_face", _unit(1.0, 0.1), {"user_id": "old"})
        self.store.upsert("sjtv_cafe_face", _unit(0.0, 1.0), {"user_id": "far"})
        hits = self.store.search_across(["hostai_cafe_face", "sjtv_cafe_face"], _unit(1.0), limit=2)
        self.assertEqual([h["payload"]["user_id"] for h in hits], ["old", "new"])

    def test_deactivated_face_is_not_matched(self) -> None:
        self.store.upsert("hostai_cafe_face", _unit(1.0), {"user_id": "ann", "active": False})
        self.assertEqual(self.store.search("hostai_cafe_face", _unit(1.0)), [])

    def test_gallery_is_per_person_and_best_quality_first(self) -> None:
        self.store.upsert("hostai_cafe_face", _unit(1.0), {"user_id": "ann", "face_quality": 0.2})
        best = self.store.upsert("hostai_cafe_face", _unit(1.0, 0.2), {"user_id": "ann", "face_quality": 0.9})
        self.store.upsert("hostai_cafe_face", _unit(0.0, 1.0), {"user_id": "bob"})
        points = self.store.list_user_points("hostai_cafe_face", "ann", with_vectors=True)
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0]["id"], best)
        self.assertEqual(points[0]["face_quality"], 0.9)
        self.assertEqual(len(points[0]["vector"]), 8)
        self.assertNotIn("vector", self.store.list_user_points("hostai_cafe_face", "ann")[0])

    def test_moving_a_face_to_another_person(self) -> None:
        point = self.store.upsert("hostai_cafe_face", _unit(1.0), {"user_id": "ann"})
        self.assertTrue(self.store.set_point_user_id("hostai_cafe_face", point, "bob"))
        self.assertEqual(self.store.list_user_points("hostai_cafe_face", "ann"), [])
        self.assertEqual(len(self.store.list_user_points("hostai_cafe_face", "bob")), 1)
        self.assertFalse(self.store.set_point_user_id("hostai_cafe_face", "missing", "bob"))

    def test_deleted_face_is_gone_from_search(self) -> None:
        point = self.store.upsert("hostai_cafe_face", _unit(1.0), {"user_id": "ann"})
        self.assertTrue(self.store.delete_point("hostai_cafe_face", point))
        self.assertEqual(self.store.search("hostai_cafe_face", _unit(1.0)), [])

    def test_gallery_exists_once_declared_or_filled(self) -> None:
        self.assertFalse(self.store.collection_exists("hostai_cafe_face"))
        self.store.ensure_collection("hostai_cafe_face", dim=8)
        self.assertTrue(self.store.collection_exists("hostai_cafe_face"))
        self.store.upsert("hostai_bar_face", _unit(1.0), {"user_id": "ann"})
        self.assertTrue(self.store.collection_exists("hostai_bar_face"))


class _Doc:
    def __init__(self, doc_id: str, data: dict) -> None:
        self.id = doc_id
        self._data = data

    def to_dict(self) -> dict:
        return dict(self._data)


class _Query:
    """Records how the store queries Firestore and replays canned documents."""

    def __init__(self, fs: "_Firestore") -> None:
        self.fs = fs
        self.filters: list[tuple[str, str, object]] = []
        self.nearest: dict | None = None
        self.fields: list[str] | None = None

    def where(self, *, filter):  # noqa: A002 - Firestore's own keyword
        self.filters.append((filter.field_path, filter.op_string, filter.value))
        return self

    def select(self, fields):
        self.fields = list(fields)
        return self

    def limit(self, count):
        return self

    def find_nearest(self, **kwargs):
        self.nearest = kwargs
        return self

    def get(self, timeout=None):
        self.fs.queries.append(self)
        if self.fs.fail:
            raise RuntimeError("503 unavailable")
        return list(self.fs.docs)


class _DocRef:
    def __init__(self, fs: "_Firestore", doc_id: str) -> None:
        self.fs = fs
        self.id = doc_id

    def set(self, data):
        self.fs.written[self.id] = data


class _Collection(_Query):
    def document(self, doc_id):
        return _DocRef(self.fs, doc_id)


class _Firestore:
    def __init__(self) -> None:
        self.docs: list[_Doc] = []
        self.queries: list[_Query] = []
        self.written: dict[str, dict] = {}
        self.fail = False

    def collection(self, name):
        assert name == "sj_test_vision_vectors"
        return _Collection(self)


class FirestoreVectorStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = _Firestore()
        self.store = VectorStore()
        self.store.bind_firestore(self.fs)

    def test_every_written_face_carries_the_indexed_embedding(self) -> None:
        point = self.store.upsert("hostai_cafe_face", _unit(1.0), {"user_id": "ann"})
        doc = self.fs.written[point]
        self.assertEqual(doc["collection"], "hostai_cafe_face")
        self.assertIsInstance(doc["embedding"], Vector)
        self.assertEqual(list(doc["embedding"]), doc["vector"])
        self.assertEqual(doc["payload"], {"user_id": "ann"})

    def test_distance_becomes_similarity_and_inactive_is_dropped(self) -> None:
        self.fs.docs = [
            _Doc("p1", {"cosine_distance": 0.25, "payload": {"user_id": "ann"}}),
            _Doc("p2", {"cosine_distance": 0.10, "payload": {"user_id": "bob", "active": False}}),
            _Doc("p3", {"cosine_distance": 0.60, "payload": {"user_id": "cat"}}),
        ]
        hits = self.store.search("hostai_cafe_face", _unit(1.0), limit=5)
        self.assertEqual([(h["id"], round(h["score"], 6)) for h in hits], [("p1", 0.75), ("p3", 0.4)])
        query = self.fs.queries[0]
        self.assertEqual(query.filters, [("collection", "==", "hostai_cafe_face")])
        self.assertEqual(query.nearest["vector_field"], "embedding")
        self.assertEqual(query.nearest["limit"], 5)

    def test_all_gallery_names_of_a_venue_go_in_one_query(self) -> None:
        names = ["hostai_cafe_face", "sjtv_cafe_face", "hostai_cafe_face"]
        self.store.search_across(names, _unit(1.0), limit=5)
        self.assertEqual(len(self.fs.queries), 1)
        self.assertEqual(
            self.fs.queries[0].filters,
            [("collection", "in", ["hostai_cafe_face", "sjtv_cafe_face"])],
        )

    def test_failed_search_is_an_error_not_an_empty_gallery(self) -> None:
        # An empty answer would enroll a known guest as a new person.
        self.fs.fail = True
        with self.assertRaises(VectorSearchError):
            self.store.search("hostai_cafe_face", _unit(1.0))

    def test_gallery_read_skips_the_embedding_blob(self) -> None:
        self.fs.docs = [_Doc("p1", {"payload": {"user_id": "ann", "face_quality": 0.5}})]
        points = self.store.list_user_points("hostai_cafe_face", "ann")
        self.assertEqual(points[0]["id"], "p1")
        query = self.fs.queries[0]
        self.assertEqual(
            query.filters,
            [("collection", "==", "hostai_cafe_face"), ("payload.user_id", "==", "ann")],
        )
        self.assertEqual(query.fields, ["payload"])


class VectorDocumentTest(unittest.TestCase):
    def test_numpy_values_are_stored_as_plain_numbers(self) -> None:
        import numpy as np

        doc = vector_document("c", np.asarray([1.0, 0.0], dtype=np.float32), {"q": np.float32(0.5)})
        self.assertEqual(doc["vector"], [1.0, 0.0])
        self.assertIs(type(doc["vector"][0]), float)
        self.assertIs(type(doc["payload"]["q"]), float)


class ScanGalleriesTest(unittest.TestCase):
    def test_one_read_per_person_until_a_merge_moves_faces(self) -> None:
        store = VectorStore()
        store.upsert("c", _unit(1.0), {"user_id": "ann"})
        reads: list[str] = []
        real = store.list_user_points

        def counting(collection, user_id, limit=50, *, with_vectors=False):
            reads.append(user_id)
            return real(collection, user_id, limit=limit, with_vectors=with_vectors)

        store.list_user_points = counting  # type: ignore[method-assign]
        galleries = _ScanGalleries(store)
        for _ in range(3):
            galleries.list_user_points("c", "ann", limit=5, with_vectors=True)
        self.assertEqual(reads, ["ann"])
        galleries.forget("ann")
        galleries.list_user_points("c", "ann", limit=5, with_vectors=True)
        self.assertEqual(reads, ["ann", "ann"])


if __name__ == "__main__":
    unittest.main()
