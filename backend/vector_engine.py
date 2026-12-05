"""
VectorSearchEngine - in-process approximate nearest neighbor search
Uses a custom HNSW-style index for demo vectors
"""
import numpy as np
import heapq
import time
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math
import hashlib


@dataclass
class VectorRecord:
    id: str
    vector: np.ndarray
    metadata: dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class HNSWIndex:
    """
    Hierarchical Navigable Small World graph for ANN search.
    Implementation based on the original HNSW paper by Malkov & Yashunin.
    """

    def __init__(
        self,
        dim: int = 128,
        M: int = 16,
        ef_construction: int = 200,
        max_elements: int = 100000,
        seed: Optional[int] = None,
    ):
        if dim < 1:
            raise ValueError("dim must be positive")
        if M < 2:
            raise ValueError("M must be at least 2")
        if ef_construction < 1:
            raise ValueError("ef_construction must be positive")
        if max_elements < 1:
            raise ValueError("max_elements must be positive")
        self.dim = dim
        self.M = M  # Max connections per layer
        self.M_max0 = 2 * M  # Max connections at layer 0
        self.ef_construction = ef_construction
        self.max_elements = max_elements
        self.ml = 1.0 / math.log(M)  # Level generation factor

        # Graph storage
        self.graphs: List[Dict[int, List[int]]] = [{}]  # Layer -> {node_id -> [neighbors]}
        self.vectors: Dict[int, np.ndarray] = {}
        self._vector_norms: Dict[int, float] = {}
        self.metadata: Dict[int, dict] = {}
        self.entry_point: Optional[int] = None
        self.max_layer: int = 0
        self.current_count: int = 0
        self._rng = random.Random(seed)

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine distance"""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 1.0
        return 1.0 - (dot / (norm_a * norm_b))

    def _distance_to_node(self, query: np.ndarray, query_norm: float, node_id: int) -> float:
        """Cosine distance using a stored vector's cached norm."""
        node_norm = self._vector_norms[node_id]
        if query_norm == 0.0 or node_norm == 0.0:
            return 1.0
        return 1.0 - (np.dot(query, self.vectors[node_id]) / (query_norm * node_norm))

    def _distance_between_nodes(self, left_id: int, right_id: int) -> float:
        """Cosine distance between stored vectors, reusing their cached norms."""
        left_norm = self._vector_norms[left_id]
        right_norm = self._vector_norms[right_id]
        if left_norm == 0.0 or right_norm == 0.0:
            return 1.0
        return 1.0 - (np.dot(self.vectors[left_id], self.vectors[right_id]) / (left_norm * right_norm))

    def _random_level(self) -> int:
        """Generate random level for new node"""
        return int(-math.log(self._rng.random()) * self.ml)

    def insert(self, vector: np.ndarray, metadata: dict = None) -> int:
        """Insert a vector into the HNSW-style index."""
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (self.dim,):
            raise ValueError(f"Expected a vector with {self.dim} dimensions")
        if self.current_count >= self.max_elements:
            raise OverflowError("Index capacity reached")
        # An immutable bytes-backed array prevents callers from re-enabling
        # writes and invalidating the cached norm through the stored ndarray.
        vector = np.frombuffer(vector.copy().tobytes(), dtype=np.float32)
        node_id = self.current_count
        self.vectors[node_id] = vector
        vector_norm = float(np.linalg.norm(vector))
        self._vector_norms[node_id] = vector_norm
        self.metadata[node_id] = metadata or {}
        self.current_count += 1

        level = min(self._random_level(), 10)  # Cap max level

        # Ensure we have enough layers
        while len(self.graphs) <= level:
            self.graphs.append({})

        # Add node to all its layers
        for l in range(level + 1):
            self.graphs[l][node_id] = []

        if self.entry_point is None:
            self.entry_point = node_id
            self.max_layer = level
            return node_id

        # Search for entry point at top layer
        curr = self.entry_point

        # Greedy search from top to insertion level + 1
        for l in range(self.max_layer, level, -1):
            curr = self._greedy_search(vector, curr, l, query_norm=vector_norm)

        # Insert at each layer from level down to 0
        for l in range(min(level, self.max_layer), -1, -1):
            candidates = self._search_layer(
                vector, curr, self.ef_construction, l, query_norm=vector_norm
            )
            neighbors = self._select_neighbors(vector, candidates, self.M if l > 0 else self.M_max0)

            # Connect node to neighbors
            self.graphs[l][node_id] = [n[1] for n in neighbors]

            # Connect neighbors back to node
            max_conn = self.M if l > 0 else self.M_max0
            for _, neighbor_id in neighbors:
                if neighbor_id in self.graphs[l]:
                    self.graphs[l][neighbor_id].append(node_id)
                    if len(self.graphs[l][neighbor_id]) > max_conn:
                        # Prune connections
                        conn_dists = [
                            (self._distance_between_nodes(neighbor_id, c), c)
                            for c in self.graphs[l][neighbor_id]
                        ]
                        conn_dists.sort()
                        self.graphs[l][neighbor_id] = [c for _, c in conn_dists[:max_conn]]

            if candidates:
                curr = candidates[0][1]

        if level > self.max_layer:
            self.max_layer = level
            self.entry_point = node_id

        return node_id

    def search(self, query: np.ndarray, k: int = 10, ef: int = 50) -> List[Tuple[float, int]]:
        """Search the in-memory graph for k approximate nearest neighbors."""
        if k < 1:
            raise ValueError("k must be positive")
        if ef < 1:
            raise ValueError("ef must be positive")
        query = np.asarray(query, dtype=np.float32)
        if query.shape != (self.dim,):
            raise ValueError(f"Expected a query with {self.dim} dimensions")
        if self.entry_point is None:
            return []

        curr = self.entry_point
        query_norm = float(np.linalg.norm(query))

        # Traverse from top layer to layer 1
        for l in range(self.max_layer, 0, -1):
            curr = self._greedy_search(query, curr, l, query_norm=query_norm)

        # Search at layer 0 with ef candidates
        candidates = self._search_layer(query, curr, max(ef, k), 0, query_norm=query_norm)

        # Return top k
        return sorted(candidates)[:k]

    def _greedy_search(
        self, query: np.ndarray, entry: int, layer: int, query_norm: Optional[float] = None
    ) -> int:
        """Greedy search to find closest node at given layer"""
        if query_norm is None:
            query_norm = float(np.linalg.norm(query))
        curr = entry
        curr_dist = self._distance_to_node(query, query_norm, curr)

        while True:
            changed = False
            neighbors = self.graphs[layer].get(curr, [])
            for neighbor in neighbors:
                if neighbor in self.vectors:
                    d = self._distance_to_node(query, query_norm, neighbor)
                    if d < curr_dist:
                        curr_dist = d
                        curr = neighbor
                        changed = True
            if not changed:
                break

        return curr

    def _search_layer(
        self,
        query: np.ndarray,
        entry: int,
        ef: int,
        layer: int,
        query_norm: Optional[float] = None,
    ) -> List[Tuple[float, int]]:
        """Search within a single layer"""
        if query_norm is None:
            query_norm = float(np.linalg.norm(query))
        visited = {entry}
        entry_dist = self._distance_to_node(query, query_norm, entry)
        candidates = [(entry_dist, entry)]  # min-heap
        results = [(-entry_dist, entry)]  # max-heap (negative for max behavior)

        while candidates:
            dist, curr = heapq.heappop(candidates)

            # Check if we should stop
            if results and dist > -results[0][0]:
                break

            neighbors = self.graphs[layer].get(curr, [])
            for neighbor in neighbors:
                if neighbor not in visited and neighbor in self.vectors:
                    visited.add(neighbor)
                    d = self._distance_to_node(query, query_norm, neighbor)

                    if len(results) < ef or d < -results[0][0]:
                        heapq.heappush(candidates, (d, neighbor))
                        heapq.heappush(results, (-d, neighbor))
                        if len(results) > ef:
                            heapq.heappop(results)

        return sorted((abs(d), idx) for d, idx in results)

    def _select_neighbors(self, query: np.ndarray, candidates: List[Tuple[float, int]], M: int) -> List[Tuple[float, int]]:
        """Select M best neighbors using simple heuristic"""
        return sorted(candidates)[:M]

    def get_stats(self) -> dict:
        return {
            "total_vectors": self.current_count,
            "dimensions": self.dim,
            "max_layer": self.max_layer,
            "M": self.M,
            "ef_construction": self.ef_construction,
            "layers": len(self.graphs),
            "layer_sizes": [len(g) for g in self.graphs],
        }


class VectorSearchEngine:
    """In-process vector search demo with sequential logical shard indexes."""

    def __init__(
        self,
        num_shards: int = 12,
        dim: int = 128,
        seed: Optional[int] = 2026,
        vectors_per_shard: int = 75,
    ):
        if num_shards < 1:
            raise ValueError("num_shards must be positive")
        if dim < 1:
            raise ValueError("dim must be positive")
        if vectors_per_shard < 0:
            raise ValueError("vectors_per_shard cannot be negative")
        self.num_shards = num_shards
        self.dim = dim
        self.seed = seed
        self.vectors_per_shard = vectors_per_shard
        self._numpy_rng = np.random.default_rng(seed)
        self._metadata_rng = random.Random(seed)
        self.shards: Dict[int, HNSWIndex] = {}
        self.search_history: List[dict] = []
        self.total_searches: int = 0
        self.total_inserts: int = 0

        # Initialize shards with pre-built indices
        for i in range(num_shards):
            self.shards[i] = HNSWIndex(
                dim=dim, M=16, ef_construction=100, max_elements=10000,
                seed=None if seed is None else seed + i + 1,
            )

        # Pre-populate with sample vectors
        self._populate_sample_data()

    def _populate_sample_data(self):
        """Pre-populate shards with sample vectors for demo"""
        for shard_id, index in self.shards.items():
            num_vectors = self.vectors_per_shard
            for _ in range(num_vectors):
                vec = self._numpy_rng.standard_normal(self.dim).astype(np.float32)
                vec = vec / np.linalg.norm(vec)  # Normalize
                metadata = {
                    "category": self._metadata_rng.choice(["text", "image", "audio", "code"]),
                    "source": self._metadata_rng.choice(["wikipedia", "arxiv", "github", "news"]),
                }
                index.insert(vec, metadata)
            self.total_inserts += num_vectors

    def insert(self, vector: List[float], metadata: dict = None, shard_id: int = None) -> dict:
        """Insert a vector into one in-process shard index."""
        vec = np.asarray(vector, dtype=np.float32)
        if vec.shape != (self.dim,):
            raise ValueError(f"Expected a vector with {self.dim} dimensions")
        if shard_id is None:
            digest = hashlib.blake2b(vec.tobytes(), digest_size=8).digest()
            shard_id = int.from_bytes(digest, "big") % self.num_shards
        if shard_id not in self.shards:
            raise ValueError(f"Unknown shard id: {shard_id}")

        node_id = self.shards[shard_id].insert(vec, metadata)
        self.total_inserts += 1

        return {
            "shard_id": shard_id,
            "node_id": node_id,
            "status": "inserted",
        }

    def search(self, query: List[float], top_k: int = 10, ef: int = 50) -> dict:
        """Search logical shard indexes sequentially in this process."""
        start_time = time.perf_counter()
        query_vec = np.asarray(query, dtype=np.float32)
        if query_vec.shape != (self.dim,):
            raise ValueError(f"Expected a query with {self.dim} dimensions")

        # Shard indexes are searched sequentially in this process.
        all_results = []
        shard_latencies = {}

        for shard_id, index in self.shards.items():
            shard_start = time.perf_counter()
            results = index.search(query_vec, k=top_k, ef=ef)
            shard_latencies[shard_id] = (time.perf_counter() - shard_start) * 1000

            for dist, node_id in results:
                all_results.append({
                    "shard_id": shard_id,
                    "node_id": node_id,
                    "distance": float(dist),
                    "metadata": index.metadata.get(node_id, {}),
                })

        # Merge and sort
        all_results.sort(key=lambda x: x["distance"])
        top_results = all_results[:top_k]

        total_time = (time.perf_counter() - start_time) * 1000
        self.total_searches += 1

        search_record = {
            "query_dim": len(query),
            "top_k": top_k,
            "total_latency_ms": round(total_time, 2),
            "shards_searched": len(self.shards),
            "results_found": len(top_results),
            "shard_latencies": {str(k): round(v, 2) for k, v in shard_latencies.items()},
            "timestamp": time.time(),
        }
        self.search_history.append(search_record)
        if len(self.search_history) > 100:
            self.search_history = self.search_history[-100:]

        return {
            "results": top_results,
            "metadata": search_record,
        }

    def get_stats(self) -> dict:
        return {
            "num_shards": self.num_shards,
            "dimensions": self.dim,
            "total_vectors": sum(s.current_count for s in self.shards.values()),
            "total_searches": self.total_searches,
            "total_inserts": self.total_inserts,
            "shard_stats": {str(k): v.get_stats() for k, v in self.shards.items()},
            "recent_searches": self.search_history[-10:],
        }
