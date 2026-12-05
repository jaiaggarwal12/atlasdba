import asyncio
import math
import sys
import unittest
from pathlib import Path

import numpy as np
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import api_routes
from vector_engine import VectorSearchEngine
from api_routes import VectorSearchRequest


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.previous_engine = api_routes.vector_engine
        api_routes.vector_engine = VectorSearchEngine(num_shards=2, dim=8, seed=42, vectors_per_shard=12)

    def tearDown(self):
        api_routes.vector_engine = self.previous_engine

    def run_benchmark(self, count=5, seed=2027):
        return asyncio.run(api_routes.benchmark_search(count, seed))

    def test_exact_oracle_on_hand_built_corpus(self):
        api_routes.vector_engine = VectorSearchEngine(num_shards=1, dim=2, seed=7, vectors_per_shard=0)
        for angle in np.arange(12, dtype=np.float32) / 10.:
            api_routes.vector_engine.insert(
                [math.cos(float(angle)), math.sin(float(angle))], shard_id=0
            )
        self.assertEqual(
            api_routes._exact_top_k_ids(np.array([1., 0.]), 10),
            {(0, node) for node in range(10)},
        )

    def test_repeat_runs_match_workload_and_recall(self):
        a = self.run_benchmark(6, 123)
        b = self.run_benchmark(6, 123)
        self.assertEqual(a["workload"], b["workload"])
        self.assertEqual(a["recall_at_10"], b["recall_at_10"])
        self.assertEqual(a["workload"]["corpus_seed"], 42)
        self.assertEqual(a["workload"]["query_seed"], 123)
        self.assertEqual(a["workload"]["corpus_size"], 24)
        self.assertEqual(a["workload"]["dimensions"], 8)
        self.assertEqual(a["workload"]["num_queries"], 6)
        self.assertEqual(a["workload"]["top_k"], 10)
        self.assertEqual(a["workload"]["ef"], 50)
        self.assertEqual(a["workload"]["num_shards"], 2)
        self.assertEqual(a["workload"]["M"], 16)
        self.assertEqual(a["workload"]["ef_construction"], 100)
        self.assertTrue(a["workload"]["python_version"])
        self.assertTrue(a["workload"]["numpy_version"])
        self.assertIn("nearest rank", a["workload"]["percentile_method"].lower())
        self.assertGreaterEqual(a["recall_at_10"], 0.)
        self.assertLessEqual(a["recall_at_10"], 1.)

    def test_benchmark_recall_is_one_when_search_returns_exact_cosine_top_k(self):
        engine = api_routes.vector_engine

        def exact_search(query, top_k, ef):
            ids = api_routes._exact_top_k_ids(np.asarray(query), top_k)
            return {"results": [{"shard_id": shard, "node_id": node} for shard, node in ids]}

        engine.search = exact_search
        result = self.run_benchmark(3, 88)
        self.assertEqual(result["recall_at_10"], 1.0)

    def test_query_count_bounds_are_reported(self):
        one = self.run_benchmark(0)
        many = self.run_benchmark(501)
        self.assertEqual((one["num_queries"], one["workload"]["num_queries"]), (1, 1))
        self.assertEqual(one["workload"]["requested_num_queries"], 0)
        self.assertEqual((many["num_queries"], many["workload"]["num_queries"]), (500, 500))

    def test_api_rejects_invalid_limits_and_dimensions(self):
        with self.assertRaises(ValidationError):
            VectorSearchRequest(top_k=0)
        with self.assertRaises(ValidationError):
            VectorSearchRequest(ef=0)
        with self.assertRaises(api_routes.HTTPException) as caught:
            asyncio.run(api_routes.search_vectors(VectorSearchRequest(query=[1.0])))
        self.assertEqual(caught.exception.status_code, 422)

    def test_empty_corpus_has_undefined_recall(self):
        api_routes.vector_engine = VectorSearchEngine(num_shards=1, dim=8, seed=42, vectors_per_shard=0)
        result = self.run_benchmark(2)
        self.assertIsNone(result["recall_at_10"])
        self.assertEqual(result["workload"]["corpus_size"], 0)

    def test_nearest_rank_percentiles(self):
        self.assertEqual(api_routes._nearest_rank_percentile([1., 2., 3., 4.], .50), 2.)
        self.assertEqual(api_routes._nearest_rank_percentile([1., 2., 3., 4.], .95), 4.)


if __name__ == "__main__":
    unittest.main()
