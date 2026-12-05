import unittest

import numpy as np

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from evaluate_search import evaluate, exact_top_k, generate_dataset, main


class ExactOracleTests(unittest.TestCase):
    def test_empty_and_singleton_and_k_larger_than_corpus(self):
        self.assertEqual(exact_top_k(np.empty((0, 2), dtype=np.float32), np.ones(2), 5), [])
        corpus = np.array([[0.0, 1.0]], dtype=np.float32)
        self.assertEqual(exact_top_k(corpus, np.array([1.0, 0.0]), 10), [0])

    def test_duplicates_and_zero_vectors_use_stable_tie_breaking(self):
        corpus = np.array([[1., 0.], [1., 0.], [0., 0.], [0., 0.]], dtype=np.float32)
        self.assertEqual(exact_top_k(corpus, np.array([1., 0.]), 4), [0, 1, 2, 3])
        self.assertEqual(exact_top_k(corpus, np.zeros(2), 3), [0, 1, 2])

    def test_metadata_filter_empty_and_underfilled_truth(self):
        corpus = np.array([[1., 0.], [0., 1.], [-1., 0.]], dtype=np.float32)
        self.assertEqual(exact_top_k(corpus, np.array([1., 0.]), 5, eligible_ids=[]), [])
        self.assertEqual(exact_top_k(corpus, np.array([1., 0.]), 5, eligible_ids=[2]), [2])

    def test_generator_repeats_identically_and_normalizes(self):
        first = generate_dataset(20, 8, 4, 123)
        second = generate_dataset(20, 8, 4, 123)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertEqual(first[2], second[2])
        np.testing.assert_allclose(np.linalg.norm(first[0], axis=1), 1.0, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(first[1], axis=1), 1.0, rtol=1e-6, atol=1e-6)


class EvaluationTests(unittest.TestCase):
    def test_cli_writes_traceable_machine_readable_json(self):
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "result.json"
            code = main([
                "--sizes", "12", "--dimensions", "4", "--k-values", "3",
                "--ef-values", "12", "--m-values", "4",
                "--ef-construction-values", "12", "--queries", "3",
                "--warmup-queries", "0", "--seed", "9", "--filters", "none",
                "--output", str(output),
            ])
            result = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(len(result["runs"]), 1)
        self.assertIn("source_sha256", result["source"])
        self.assertIn("git_head", result["source"])
        self.assertEqual(result["invocation"]["arguments"][0], "--sizes")

    def test_negative_seed_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "seed must be non-negative"):
            evaluate([4], [2], [1], [1], [2], [2], 1, -1, 0, [None])

    def test_small_sweep_emits_real_index_metrics_and_filter_cases(self):
        result = evaluate(
            sizes=[16],
            dimensions=[4],
            k_values=[3],
            ef_values=[16],
            m_values=[4],
            ef_construction_values=[16],
            query_count=4,
            seed=7,
            warmup_queries=1,
            filters=[None, "even", "missing"],
        )
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["environment"]["numpy_version"], np.__version__)
        self.assertEqual(len(result["runs"]), 3)
        unfiltered, filtered, no_match = result["runs"]
        self.assertEqual(unfiltered["recall_at_k"], 1.0)
        self.assertEqual(filtered["filter"]["mode"], "metadata post-filter")
        self.assertIsNone(no_match["recall_at_k"])
        self.assertEqual(no_match["recall_query_count"], 0)
        for row in result["runs"]:
            self.assertEqual(len(row["query_latencies_ms"]), 4)
            self.assertGreater(row["throughput_qps"], 0.0)
            self.assertGreater(row["throughput_batch_seconds"], 0.0)
            self.assertIn("p99", row["latency_ms"])
            self.assertEqual(row["corpus_seed"], 7)


if __name__ == "__main__":
    unittest.main()
