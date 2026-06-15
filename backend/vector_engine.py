"""
VectorSearchEngine - HNSW-based approximate nearest neighbor search
Implements a real HNSW index for semantic vector search
"""
import numpy as np
import heapq
import time
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math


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

    def __init__(self, dim: int = 128, M: int = 16, ef_construction: int = 200, max_elements: int = 100000):
        self.dim = dim
        self.M = M  # Max connections per layer
        self.M_max0 = 2 * M  # Max connections at layer 0
        self.ef_construction = ef_construction
        self.max_elements = max_elements
        self.ml = 1.0 / math.log(M)  # Level generation factor

        # Graph storage
        self.graphs: List[Dict[int, List[int]]] = [{}]  # Layer -> {node_id -> [neighbors]}
        self.vectors: Dict[int, np.ndarray] = {}
        self.metadata: Dict[int, dict] = {}
        self.entry_point: Optional[int] = None
        self.max_layer: int = 0
        self.current_count: int = 0

    def _distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """Cosine distance"""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 1.0
        return 1.0 - (dot / (norm_a * norm_b))

    def _random_level(self) -> int:
        """Generate random level for new node"""
        return int(-math.log(random.random()) * self.ml)

    def insert(self, vector: np.ndarray, metadata: dict = None) -> int:
        """Insert a vector into the HNSW index"""
        node_id = self.current_count
        self.vectors[node_id] = vector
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
            curr = self._greedy_search(vector, curr, l)

        # Insert at each layer from level down to 0
        for l in range(min(level, self.max_layer), -1, -1):
            candidates = self._search_layer(vector, curr, self.ef_construction, l)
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
                        neighbor_vec = self.vectors[neighbor_id]
                        conn_dists = [(self._distance(neighbor_vec, self.vectors[c]), c)
                                      for c in self.graphs[l][neighbor_id]]
                        conn_dists.sort()
                        self.graphs[l][neighbor_id] = [c for _, c in conn_dists[:max_conn]]

            if candidates:
                curr = candidates[0][1]

        if level > self.max_layer:
            self.max_layer = level
            self.entry_point = node_id

        return node_id

    def search(self, query: np.ndarray, k: int = 10, ef: int = 50) -> List[Tuple[float, int]]:
        """Search for k nearest neighbors"""
        if self.entry_point is None:
            return []

        curr = self.entry_point

        # Traverse from top layer to layer 1
        for l in range(self.max_layer, 0, -1):
            curr = self._greedy_search(query, curr, l)

        # Search at layer 0 with ef candidates
        candidates = self._search_layer(query, curr, max(ef, k), 0)

        # Return top k
        return sorted(candidates)[:k]

    def _greedy_search(self, query: np.ndarray, entry: int, layer: int) -> int:
        """Greedy search to find closest node at given layer"""
        curr = entry
        curr_dist = self._distance(query, self.vectors[curr])

        while True:
            changed = False
            neighbors = self.graphs[layer].get(curr, [])
            for neighbor in neighbors:
                if neighbor in self.vectors:
                    d = self._distance(query, self.vectors[neighbor])
                    if d < curr_dist:
                        curr_dist = d
                        curr = neighbor
                        changed = True
            if not changed:
                break

        return curr

    def _search_layer(self, query: np.ndarray, entry: int, ef: int, layer: int) -> List[Tuple[float, int]]:
        """Search within a single layer"""
        visited = {entry}
        entry_dist = self._distance(query, self.vectors[entry])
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
                    d = self._distance(query, self.vectors[neighbor])

                    if len(results) < ef or d < -results[0][0]:
                        heapq.heappush(candidates, (d, neighbor))
                        heapq.heappush(results, (-d, neighbor))
                        if len(results) > ef:
                            heapq.heappop(results)

        return [(abs(d), idx) for d, idx in results]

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
    """
    Distributed vector search engine with sharding support.
    Manages multiple HNSW indices across shards.
    """

    def __init__(self, num_shards: int = 12, dim: int = 128):
        self.num_shards = num_shards
        self.dim = dim
        self.shards: Dict[int, HNSWIndex] = {}
        self.search_history: List[dict] = []
        self.total_searches: int = 0
        self.total_inserts: int = 0

        # Initialize shards with pre-built indices
        for i in range(num_shards):
            self.shards[i] = HNSWIndex(dim=dim, M=16, ef_construction=100, max_elements=10000)

        # Pre-populate with sample vectors
        self._populate_sample_data()

    def _populate_sample_data(self):
        """Pre-populate shards with sample vectors for demo"""
        for shard_id, index in self.shards.items():
            num_vectors = random.randint(50, 100)
            for _ in range(num_vectors):
                vec = np.random.randn(self.dim).astype(np.float32)
                vec = vec / np.linalg.norm(vec)  # Normalize
                metadata = {
                    "category": random.choice(["text", "image", "audio", "code"]),
                    "source": random.choice(["wikipedia", "arxiv", "github", "news"]),
                }
                index.insert(vec, metadata)
            self.total_inserts += num_vectors

    def insert(self, vector: List[float], metadata: dict = None, shard_id: int = None) -> dict:
        """Insert a vector into the appropriate shard"""
        vec = np.array(vector, dtype=np.float32)
        if shard_id is None:
            shard_id = hash(vec.tobytes()) % self.num_shards

        node_id = self.shards[shard_id].insert(vec, metadata)
        self.total_inserts += 1

        return {
            "shard_id": shard_id,
            "node_id": node_id,
            "status": "inserted",
        }

    def search(self, query: List[float], top_k: int = 10, ef: int = 50) -> dict:
        """Distributed search across all shards"""
        start_time = time.time()
        query_vec = np.array(query, dtype=np.float32)

        # Search all shards in parallel (simulated)
        all_results = []
        shard_latencies = {}

        for shard_id, index in self.shards.items():
            shard_start = time.time()
            results = index.search(query_vec, k=top_k, ef=ef)
            shard_latencies[shard_id] = (time.time() - shard_start) * 1000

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

        total_time = (time.time() - start_time) * 1000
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
