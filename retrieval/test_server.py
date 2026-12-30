"""Offline smoke tests. All documents and scores in this module are synthetic."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .server import SETTINGS, Passages, Retriever, create_app, hybrid, load_index


class ToyEncoder:
    def encode(self, texts, **kwargs):
        out = {}
        if kwargs["return_dense"]:
            out["dense_vecs"] = np.eye(1, 1024).repeat(len(texts), axis=0)
        if kwargs["return_sparse"]:
            out["lexical_weights"] = [{"3": 1.0}] * len(texts)
        return out


def toy_search(vector, k):
    assert vector.shape == (1, 1024) and k == 100
    return np.arange(k, 0, -1)[None], np.arange(k)[None]


def toy_rerank(query, pairs):
    assert len(pairs) == 30 and pairs[0] == "Passage 0: A café"
    return np.linspace(0.0, 1.0, len(pairs))


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "rows.jsonl"
        lines = [
            json.dumps({"title": f"Passage {i}", "text": "A café"}, ensure_ascii=False)
            for i in range(100)
        ]
        self.path.write_bytes("\n".join(lines).encode())
        self.passages = Passages(self.path, 100)
        self.addCleanup(self.passages.data.close)
        self.engine = Retriever(
            SimpleNamespace(ntotal=100, search=toy_search),
            self.passages,
            ToyEncoder(),
            toy_rerank,
        )

    def test_three_stages(self):
        result = self.engine.search("café")
        self.assertEqual(result["dense_top100"], list(range(100)))
        self.assertEqual(result["hybrid_top30"], list(range(30)))
        self.assertEqual(
            [d["doc_id"] for d in result["documents"]], list(range(29, 19, -1))
        )
        self.assertEqual(result["documents"][0]["score"], 1.0)
        self.assertEqual(self.engine.encode(["coffee", "tea"]).shape, (2, 1024))

    def test_weights_and_stable_ties(self):
        sparse, scores, ids = hybrid(
            np.array([0.9, 0.9, 0.5]), {"3": 0.5}, [{"3": 1.0}, {"3": 2.0}, {}]
        )
        np.testing.assert_allclose(sparse, [0.5, 1.0, 0])
        np.testing.assert_allclose(scores, [0.825, 1.0, 0])
        np.testing.assert_array_equal(ids, [1, 0, 2])
        _, scores, ids = hybrid(np.ones(3), {}, [{}, {}, {}])
        np.testing.assert_allclose(scores, [0.65] * 3)
        np.testing.assert_array_equal(ids, [0, 1, 2])

    def test_metadata_offsets(self):
        offsets = self.path.with_suffix(".npy")
        np.save(offsets, self.passages.boundaries[:-1])
        other = Passages(self.path, 100, offsets)
        self.addCleanup(other.data.close)
        self.assertEqual(other[99], ("Passage 99", "A café"))
        with self.assertRaises(ValueError):
            Passages(self.path, 101, offsets)

    def test_faiss(self):
        try:
            import faiss
        except ImportError:
            self.skipTest("Requires faiss-cpu")
        index = faiss.IndexFlatIP(1024)
        dense = np.zeros((100, 1024), dtype=np.float32)
        dense[:, 0] = np.arange(100, 0, -1)
        index.add(dense)
        index_path = self.path.with_suffix(".faiss")
        faiss.write_index(index, str(index_path))
        self.engine.index = load_index(index_path, 1)
        self.test_three_stages()

    def test_http(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest("Requires FastAPI and httpx")
        with TestClient(create_app(self.engine)) as client:
            self.assertEqual(client.get("/health").json()["parameters"], SETTINGS)
            result = client.post("/retrieve", json={"query": "café", **SETTINGS})
            self.assertEqual(result.json(), self.engine.search("café"))
            resp = client.post("/encode", json={"texts": ["tea"]})
            self.assertEqual(len(resp.json()["dense_vecs"][0]), 1024)
            for body in ({}, {"query": "x", "top_k": 12}, {"query": "x", "extra": 1}):
                self.assertEqual(client.post("/retrieve", json=body).status_code, 422)
