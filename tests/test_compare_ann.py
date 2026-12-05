import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import compare_ann


class FakeUSearchIndex:
    """Small deterministic adapter for checking the optional-library contract."""

    def __init__(self, **settings):
        self.settings = settings
        self.expansion_search = settings["expansion_search"]
        self.vectors = None
        self.keys = None
        self.add_threads = None

    def add(self, keys, vectors, threads):
        self.keys = np.asarray(keys).copy()
        self.vectors = np.asarray(vectors).copy()
        self.add_threads = threads

    def search(self, query, count, threads):
        matches = compare_ann.exact_top_k(self.vectors, query, count)
        return SimpleNamespace(keys=self.keys[matches])


class CompareANNTests(unittest.TestCase):
    def test_exact_cosine_adapter_matches_shared_oracle(self):
        corpus = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 0.]], dtype=np.float32)
        index = compare_ann.ExactCosineIndex(corpus)
        self.assertEqual(index.search(np.array([1., 0.]), 3), [0, 1, 2])
        self.assertEqual(index.search(np.zeros(2), 4), [0, 1, 2, 3])

    def test_vectorized_exact_scan_matches_scalar_oracle(self):
        corpus, queries, _ = compare_ann.generate_dataset(137, 23, 9, 314)
        corpus[0] = corpus[1]
        corpus[2] = 0.0
        queries = np.vstack([queries, np.zeros(corpus.shape[1], dtype=np.float32)])
        index = compare_ann.ExactCosineIndex(corpus)
        for query in queries:
            for k in (1, 10, len(corpus) + 2):
                self.assertEqual(
                    index.search(query, k),
                    compare_ann.exact_top_k(corpus, query, k),
                )

    def test_comparison_uses_shared_data_and_reports_real_adapter_contract(self):
        created = []

        def factory(**settings):
            item = FakeUSearchIndex(**settings)
            created.append(item)
            return item

        result = compare_ann.run_comparison(
            size=24, dimensions=6, query_count=4, k=5, M=4,
            ef_construction=16, ef_values=(8, 16), seed=19,
            warmup_queries=1, usearch_index_factory=factory,
            usearch_version="test-double",
        )
        self.assertEqual([row["method"] for row in result["runs"]], [
            "exact-cosine", "atlasdba-hnsw-style", "usearch",
            "atlasdba-hnsw-style", "usearch",
        ])
        self.assertEqual(result["runs"][0]["recall_at_k"], 1.0)
        self.assertEqual(result["runs"][2]["recall_at_k"], 1.0)
        self.assertEqual(result["runs"][4]["recall_at_k"], 1.0)
        self.assertEqual([row["search_ef"] for row in result["runs"]], [None, 8, 8, 16, 16])
        self.assertEqual(result["workload"]["seed"], 19)
        self.assertEqual(result["workload"]["corpus_size"], 24)
        self.assertEqual(len(created), 1, "one external graph should be reused across ef settings")
        self.assertEqual(created[0].settings["metric"], "cos")
        self.assertEqual(created[0].settings["dtype"], "f32")
        self.assertEqual(created[0].add_threads, 1)
        for row in result["runs"]:
            self.assertEqual(row["query_count"], 4)
            self.assertEqual(len(row["query_latencies_ms"]), 4)
            self.assertIn("p99", row["latency_ms"])
            self.assertIsNone(row["memory_bytes"])


if __name__ == "__main__":
    unittest.main()
