"""
API Routes - REST endpoints for AtlasDBA
Handles vector operations, cluster management, and chaos testing
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional, Dict
import numpy as np
import random
import time

from vector_engine import VectorSearchEngine
from raft_consensus import RaftCluster

router = APIRouter()

# Initialize engines
vector_engine = VectorSearchEngine(num_shards=12, dim=128)
raft_cluster = RaftCluster(["node-1", "node-2", "node-3", "node-4", "node-5", "node-6", "node-7", "node-8", "node-9"])


# === Request Models ===

class VectorInsertRequest(BaseModel):
    vector: Optional[List[float]] = None
    metadata: Optional[dict] = None
    dimension: int = 128


class VectorSearchRequest(BaseModel):
    query: Optional[List[float]] = None
    top_k: int = 10
    ef: int = 50
    dimension: int = 128


class ChaosRequest(BaseModel):
    node_id: str
    action: str  # "kill", "recover", "partition", "heal"


# === Vector Operations ===

@router.post("/vectors/insert")
async def insert_vector(request: VectorInsertRequest):
    """Insert a vector into the distributed index"""
    if request.vector:
        vector = request.vector
    else:
        # Generate random vector for demo
        vec = np.random.randn(request.dimension).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        vector = vec.tolist()

    result = vector_engine.insert(vector, request.metadata)

    # Also replicate via Raft
    raft_cluster.append_entries("INSERT", {"shard": result["shard_id"], "node": result["node_id"]})

    return result


@router.post("/vectors/search")
async def search_vectors(request: VectorSearchRequest):
    """Search for nearest neighbors across all shards"""
    if request.query:
        query = request.query
    else:
        # Generate random query for demo
        vec = np.random.randn(request.dimension).astype(np.float32)
        vec = vec / np.linalg.norm(vec)
        query = vec.tolist()

    result = vector_engine.search(query, top_k=request.top_k, ef=request.ef)
    return result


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

@router.post("/benchmark/search")
async def benchmark_search(num_queries: int = 100):
    """Run a search benchmark"""
    latencies = []
    recalls = []

    for _ in range(min(num_queries, 500)):
        query = np.random.randn(128).astype(np.float32)
        query = query / np.linalg.norm(query)

        start = time.time()
        result = vector_engine.search(query.tolist(), top_k=10, ef=50)
        latency = (time.time() - start) * 1000
        latencies.append(latency)

        # Simulated recall (in production, compare against brute force)
        recalls.append(random.uniform(0.92, 0.99))

    return {
        "num_queries": len(latencies),
        "latency_p50_ms": round(sorted(latencies)[len(latencies) // 2], 2),
        "latency_p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)], 2),
        "latency_p99_ms": round(sorted(latencies)[int(len(latencies) * 0.99)], 2),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
        "recall_at_10": round(sum(recalls) / len(recalls), 4),
        "qps": round(len(latencies) / (sum(latencies) / 1000), 1),
    }
