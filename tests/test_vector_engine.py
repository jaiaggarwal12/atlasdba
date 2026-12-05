import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from vector_engine import HNSWIndex, VectorSearchEngine


class VectorEngineTests(unittest.TestCase):
    def test_cosine_distance_and_zero_vector(self):
        index = HNSWIndex(dim=2, seed=1)
        self.assertAlmostEqual(index._distance(np.array([1., 0.]), np.array([1., 0.])), 0.)
        self.assertAlmostEqual(index._distance(np.array([1., 0.]), np.array([-1., 0.])), 2.)
        self.assertEqual(index._distance(np.zeros(2), np.array([1., 0.])), 1.)

    def test_seeded_corpora_and_graphs_match(self):
        a = VectorSearchEngine(num_shards=2, dim=8, seed=19, vectors_per_shard=12)
        b = VectorSearchEngine(num_shards=2, dim=8, seed=19, vectors_per_shard=12)
        for shard in a.shards:
            self.assertEqual(a.shards[shard].graphs, b.shards[shard].graphs)
            for node in a.shards[shard].vectors:
                np.testing.assert_array_equal(a.shards[shard].vectors[node], b.shards[shard].vectors[node])

    def test_search_results_are_unique_and_sorted(self):
        engine = VectorSearchEngine(num_shards=2, dim=8, seed=4, vectors_per_shard=15)
        result = engine.search(np.arange(1, 9, dtype=np.float32).tolist(), top_k=7, ef=30)["results"]
        ids = [(r["shard_id"], r["node_id"]) for r in result]
        distances = [r["distance"] for r in result]
        self.assertEqual(len(result), 7)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(distances, sorted(distances))

    def test_duplicate_vectors_return_stable_tied_neighbors(self):
        index = HNSWIndex(dim=2, M=4, ef_construction=12, seed=3)
        for vector in [[1., 0.]] * 5 + [[0., 1.], [-1., 0.]]:
            index.insert(np.array(vector, dtype=np.float32))
        results = index.search(np.array([1., 0.], dtype=np.float32), k=5, ef=10)
        self.assertEqual([node for _, node in results], [0, 1, 2, 3, 4])
        self.assertEqual([float(distance) for distance, _ in results], [0.] * 5)

    def test_layer_search_results_are_sorted_for_insertion_entry_points(self):
        index = HNSWIndex(dim=2, seed=8)
        rng = np.random.default_rng(5)
        for vector in rng.standard_normal((20, 2)).astype(np.float32):
            index.insert(vector)
        candidates = index._search_layer(np.array([1.0, 0.0]), index.entry_point, 8, 0)
        distances = [distance for distance, _ in candidates]
        self.assertEqual(distances, sorted(distances))

    def test_constructor_search_and_capacity_invariants(self):
        for kwargs in ({"M": 1}, {"ef_construction": 0}, {"max_elements": 0}, {"dim": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HNSWIndex(**kwargs)

        index = HNSWIndex(dim=2, max_elements=1, seed=1)
        source = np.array([1., 0.], dtype=np.float32)
        index.insert(source)
        source[0] = 0.0
        np.testing.assert_array_equal(index.vectors[0], np.array([1., 0.], dtype=np.float32))
        with self.assertRaises(OverflowError):
            index.insert(np.array([0., 1.], dtype=np.float32))
        with self.assertRaises(ValueError):
            index.search(np.array([1., 0.]), k=0)
        with self.assertRaises(ValueError):
            index.search(np.array([1., 0.]), ef=0)

    def test_cached_cosine_distance_matches_reference_and_stored_vectors_are_read_only(self):
        index = HNSWIndex(dim=3, seed=6)
        vectors = [
            np.array([2.0, -1.0, 0.5], dtype=np.float32),
            np.zeros(3, dtype=np.float32),
            np.array([-0.5, 3.0, 1.0], dtype=np.float32),
        ]
        for vector in vectors:
            index.insert(vector)

        query = np.array([0.25, -2.0, 1.5], dtype=np.float32)
        query_norm = float(np.linalg.norm(query))
        for node_id, vector in enumerate(vectors):
            self.assertAlmostEqual(
                index._distance_to_node(query, query_norm, node_id),
                index._distance(query, vector),
                places=7,
            )
        self.assertAlmostEqual(
            index._distance_between_nodes(0, 2),
            index._distance(vectors[0], vectors[2]),
            places=7,
        )
        self.assertFalse(index.vectors[0].flags.writeable)
        with self.assertRaises(ValueError):
            index.vectors[0].setflags(write=True)

    def test_empty_index_and_dimension_validation(self):
        index = HNSWIndex(dim=3, seed=2)
        self.assertEqual(index.search(np.ones(3, dtype=np.float32)), [])
        with self.assertRaises(ValueError):
            index.insert(np.ones(2, dtype=np.float32))
        with self.assertRaises(ValueError):
            index.search(np.ones(2, dtype=np.float32))

    def test_insert_shard_assignment_is_process_stable(self):
        a = VectorSearchEngine(num_shards=5, dim=4, seed=3, vectors_per_shard=0)
        b = VectorSearchEngine(num_shards=5, dim=4, seed=8, vectors_per_shard=0)
        vector = [0.25, -0.5, 0.75, 1.]
        self.assertEqual(a.insert(vector)["shard_id"], b.insert(vector)["shard_id"])


if __name__ == "__main__":
    unittest.main()
