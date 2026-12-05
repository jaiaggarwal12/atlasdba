"""
API Routes - REST endpoints for AtlasDBA
Handles vector operations, cluster management, and chaos testing
"""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import math
import platform
import numpy as np
import random
import time

from vector_engine import VectorSearchEngine
from raft_consensus import RaftCluster

router = APIRouter()

# Initialize engines
vector_engine = VectorSearchEngine(num_shards=12, dim=128, seed=2026)
raft_cluster = RaftCluster(["node-1", "node-2", "node-3", "node-4", "node-5", "node-6", "node-7", "node-8", "node-9"])


# === Request Models ===

class VectorInsertRequest(BaseModel):
    vector: Optional[List[float]] = None
    metadata: Optional[dict] = None
    dimension: int = Field(default=128, ge=1)


class VectorSearchRequest(BaseModel):
    query: Optional[List[float]] = None
    top_k: int = Field(default=10, ge=1)
    ef: int = Field(default=50, ge=1)
    dimension: int = Field(default=128, ge=1)


class ChaosRequest(BaseModel):
    node_id: str
    action: str  # "kill", "recover", "partition", "heal"


# === Vector Operations ===

@router.post("/vectors/insert")
async def insert_vector(request: VectorInsertRequest):
    """Insert a vector into the in-process demo index."""
    if request.vector:
        vector = request.vector
    else:
        # Generate random vector for demo
        vec = np.random.randn(request.dimension).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        vector = vec.tolist()

    try:
        result = vector_engine.insert(vector, request.metadata)
    except (ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Record identifiers in the Raft-inspired simulator; vector data is not replicated.
    raft_cluster.append_entries("INSERT", {"shard": result["shard_id"], "node": result["node_id"]})

    return result


@router.post("/vectors/search")
async def search_vectors(request: VectorSearchRequest):
    """Search the in-process logical shard indexes."""
    if request.query:
        query = request.query
    else:
        # Generate random query for demo
        vec = np.random.randn(request.dimension).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        query = vec.tolist()

    try:
        return vector_engine.search(query, top_k=request.top_k, ef=request.ef)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/vectors/batch-insert")
async def batch_insert(count: int = 100):
    """Batch insert random vectors for load testing"""
    results = []
    for _ in range(min(count, 1000)):
        vec = np.random.randn(128).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        metadata = {
            "category": random.choice(["text", "image", "audio", "code", "video"]),
            "source": random.choice(["wikipedia", "arxiv", "github", "news", "social"]),
            "timestamp": time.time(),
        }
        result = vector_engine.insert(vec.tolist(), metadata)
        results.append(result)

    raft_cluster.append_entries("BATCH_INSERT", {"count": len(results)})

    return {
        "inserted": len(results),
        "shards_affected": list(set(r["shard_id"] for r in results)),
    }


@router.get("/vectors/stats")
async def vector_stats():
    """Get vector engine statistics"""
    return vector_engine.get_stats()


# === Cluster Operations ===

@router.get("/cluster/state")
async def cluster_state():
    """Get full cluster state"""
    from main import cluster_manager
    return cluster_manager.get_cluster_state()


@router.get("/cluster/summary")
async def cluster_summary():
    """Get cluster summary"""
    from main import cluster_manager
    return cluster_manager.get_summary()


# === Raft Consensus ===

@router.get("/raft/state")
async def raft_state():
    """Get Raft consensus state"""
    return raft_cluster.get_state()


@router.post("/raft/election")
async def trigger_election(candidate_id: str = "node-2"):
    """Trigger a leader election"""
    result = raft_cluster.request_vote(candidate_id)
    return result


@router.post("/raft/append")
async def append_log(command: str = "SET", data: Optional[dict] = None):
    """Append entry to Raft log"""
    result = raft_cluster.append_entries(command, data or {"key": "test", "value": "data"})
    return result


# === Chaos Testing ===

@router.post("/chaos/kill")
async def chaos_kill(request: ChaosRequest):
    """Kill a node (chaos testing)"""
    from main import cluster_manager

    if request.action == "kill":
        result = cluster_manager.kill_node(request.node_id)
    elif request.action == "recover":
        result = cluster_manager.recover_node(request.node_id)
    elif request.action == "partition":
        result = raft_cluster.partition_node(request.node_id)
    elif request.action == "heal":
        result = raft_cluster.heal_partition(request.node_id)
    else:
        raise HTTPException(status_code=400, detail="Invalid action")

    return result


@router.post("/chaos/kill-leader")
async def chaos_kill_leader():
    """Kill the current leader in a random region"""
    from main import cluster_manager

    # Find a leader
    leaders = [n for n in cluster_manager.nodes.values() if n.is_leader]
    if not leaders:
        return {"error": "No leaders found"}

    leader = random.choice(leaders)
    result = cluster_manager.kill_node(leader.id)
    return result


@router.post("/chaos/network-partition")
async def chaos_network_partition():
    """Simulate network partition"""
    node_id = random.choice(list(raft_cluster.nodes.keys()))
    result = raft_cluster.partition_node(node_id)
    return result


@router.post("/chaos/heal-all")
async def chaos_heal_all():
    """Heal all partitions and recover all nodes"""
    from main import cluster_manager

    healed = []
    for node_id in list(raft_cluster.partition_set):
        raft_cluster.heal_partition(node_id)
        healed.append(node_id)

    recovered = []
    for node in cluster_manager.nodes.values():
        if node.state.value == "dead":
            cluster_manager.recover_node(node.id)
            recovered.append(node.id)

    return {"healed": healed, "recovered": recovered}


# === Metrics ===

@router.get("/metrics/prometheus")
async def prometheus_metrics():
    """Export metrics in Prometheus format"""
    from main import metrics_collector
    return metrics_collector.get_prometheus_metrics()


@router.get("/metrics/current")
async def current_metrics():
    """Get current metrics snapshot"""
    from main import metrics_collector
    return metrics_collector.get_current_metrics()


# === Benchmarks ===

def _nearest_rank_percentile(values: List[float], percentile: float) -> float:
    """Return a nearest-rank percentile from non-empty measurements."""
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[min(rank - 1, len(ordered) - 1)]


def _exact_top_k_ids(query: np.ndarray, top_k: int) -> set:
    """Return exact cosine top-k IDs across the current in-memory corpus."""
    query = np.asarray(query, dtype=np.float32)
    query_norm = float(np.linalg.norm(query))
    candidates = []
    for shard_id, index in vector_engine.shards.items():
        for node_id, stored_vector in index.vectors.items():
            vector_norm = float(np.linalg.norm(stored_vector))
            if query_norm == 0.0 or vector_norm == 0.0:
                distance = 1.0
            else:
                distance = 1.0 - float(np.dot(query, stored_vector)) / (query_norm * vector_norm)
            candidates.append((distance, int(shard_id), int(node_id)))
    candidates.sort()
    return {(shard_id, node_id) for _, shard_id, node_id in candidates[:top_k]}


@router.post("/benchmark/search")
async def benchmark_search(
    num_queries: int = 100,
    query_seed: int = Query(default=2027, ge=0),
):
    """Measure local ANN latency and recall against exact cosine search."""
    effective_query_count = max(1, min(num_queries, 500))
    query_rng = np.random.default_rng(query_seed)
    latencies = []
    recalls = []
    top_k, ef = 10, 50
    corpus_size = sum(index.current_count for index in vector_engine.shards.values())
    first_index = next(iter(vector_engine.shards.values()), None)

    for _ in range(effective_query_count):
        query = query_rng.standard_normal(vector_engine.dim).astype(np.float32)
        query_norm = np.linalg.norm(query)
        if query_norm:
            query /= query_norm

        start = time.perf_counter()
        result = vector_engine.search(query.tolist(), top_k=top_k, ef=ef)
        latencies.append((time.perf_counter() - start) * 1000)

        if corpus_size:
            approximate_ids = {
                (int(item["shard_id"]), int(item["node_id"]))
                for item in result["results"]
            }
            exact_ids = _exact_top_k_ids(query, top_k)
            recalls.append(len(approximate_ids & exact_ids) / len(exact_ids))

    total_latency_seconds = sum(latencies) / 1000
    return {
        "num_queries": len(latencies),
        "latency_p50_ms": round(_nearest_rank_percentile(latencies, 0.50), 2),
        "latency_p95_ms": round(_nearest_rank_percentile(latencies, 0.95), 2),
        "latency_p99_ms": round(_nearest_rank_percentile(latencies, 0.99), 2),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
        "recall_at_10": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "qps": round(len(latencies) / total_latency_seconds, 1) if total_latency_seconds else 0.0,
        "recall_method": "Exact cosine top-10 over the same in-memory demo vectors",
        "workload": {
            "corpus_seed": vector_engine.seed,
            "query_seed": query_seed,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "corpus_size": corpus_size,
            "dimensions": vector_engine.dim,
            "num_shards": vector_engine.num_shards,
            "requested_num_queries": num_queries,
            "num_queries": effective_query_count,
            "top_k": top_k,
            "ef": ef,
            "M": first_index.M if first_index else None,
            "ef_construction": first_index.ef_construction if first_index else None,
            "latency_scope": "ANN search only; exact cosine work is excluded",
            "percentile_method": "nearest rank: sorted[ceil(p * n) - 1]",
        },
    }
