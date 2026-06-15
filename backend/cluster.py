"""
ClusterManager - Manages the simulated geo-distributed cluster
Handles node lifecycle, region management, and shard assignment
"""
import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum


class NodeState(str, Enum):
    HEALTHY = "healthy"
    SUSPECT = "suspect"
    DEAD = "dead"
    RECOVERING = "recovering"
    LEADER = "leader"
    FOLLOWER = "follower"
    CANDIDATE = "candidate"


class RegionName(str, Enum):
    US_EAST = "us-east-1"
    EU_WEST = "eu-west-1"
    AP_SOUTH = "ap-south-1"


@dataclass
class Node:
    id: str
    region: RegionName
    state: NodeState
    is_leader: bool = False
    shard_ids: List[int] = field(default_factory=list)
    vector_count: int = 0
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    disk_usage: float = 0.0
    network_in: float = 0.0
    network_out: float = 0.0
    last_heartbeat: float = field(default_factory=time.time)
    raft_term: int = 0
    raft_log_index: int = 0
    replication_lag_ms: float = 0.0
    queries_per_sec: float = 0.0
    latency_p50: float = 0.0
    latency_p99: float = 0.0
    uptime_seconds: float = 0.0
    start_time: float = field(default_factory=time.time)

    def to_dict(self):
        return {
            "id": self.id,
            "region": self.region.value,
            "state": self.state.value,
            "is_leader": self.is_leader,
            "shard_ids": self.shard_ids,
            "vector_count": self.vector_count,
            "cpu_usage": round(self.cpu_usage, 2),
            "memory_usage": round(self.memory_usage, 2),
            "disk_usage": round(self.disk_usage, 2),
            "network_in": round(self.network_in, 2),
            "network_out": round(self.network_out, 2),
            "last_heartbeat": self.last_heartbeat,
            "raft_term": self.raft_term,
            "raft_log_index": self.raft_log_index,
            "replication_lag_ms": round(self.replication_lag_ms, 2),
            "queries_per_sec": round(self.queries_per_sec, 2),
            "latency_p50": round(self.latency_p50, 2),
            "latency_p99": round(self.latency_p99, 2),
            "uptime_seconds": round(time.time() - self.start_time, 1),
        }


@dataclass
class Shard:
    id: int
    region: RegionName
    primary_node: str
    replica_nodes: List[str]
    vector_count: int = 0
    size_mb: float = 0.0
    status: str = "active"


class ClusterManager:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.shards: Dict[int, Shard] = {}
        self.regions: Dict[RegionName, List[str]] = {
            RegionName.US_EAST: [],
            RegionName.EU_WEST: [],
            RegionName.AP_SOUTH: [],
        }
        self.total_vectors: int = 0
        self.total_queries: int = 0
        self.cluster_start_time: float = time.time()
        self.events: List[dict] = []
        self._simulation_task: Optional[asyncio.Task] = None

    async def initialize(self):
        """Initialize the cluster with 9 nodes across 3 regions"""
        node_configs = [
            ("node-1", RegionName.US_EAST),
            ("node-2", RegionName.US_EAST),
            ("node-3", RegionName.US_EAST),
            ("node-4", RegionName.EU_WEST),
            ("node-5", RegionName.EU_WEST),
            ("node-6", RegionName.EU_WEST),
            ("node-7", RegionName.AP_SOUTH),
            ("node-8", RegionName.AP_SOUTH),
            ("node-9", RegionName.AP_SOUTH),
        ]

        for node_id, region in node_configs:
            node = Node(
                id=node_id,
                region=region,
                state=NodeState.FOLLOWER,
                vector_count=random.randint(8_000_000, 15_000_000),
            )
            self.nodes[node_id] = node
            self.regions[region].append(node_id)

        # Elect leaders per region
        for region, node_ids in self.regions.items():
            leader_id = node_ids[0]
            self.nodes[leader_id].is_leader = True
            self.nodes[leader_id].state = NodeState.LEADER

        # Create 12 shards distributed across regions
        shard_id = 0
        for region, node_ids in self.regions.items():
            for i in range(4):
                primary = node_ids[i % len(node_ids)]
                replicas = [n for n in node_ids if n != primary]
                shard = Shard(
                    id=shard_id,
                    region=region,
                    primary_node=primary,
                    replica_nodes=replicas,
                    vector_count=random.randint(5_000_000, 12_000_000),
                    size_mb=random.uniform(500, 2000),
                )
                self.shards[shard_id] = shard
                self.nodes[primary].shard_ids.append(shard_id)
                shard_id += 1

        self.total_vectors = sum(n.vector_count for n in self.nodes.values())
        self._add_event("cluster_initialized", "Cluster initialized with 9 nodes, 3 regions, 12 shards")
        self._simulation_task = asyncio.create_task(self._simulate_cluster())

    async def shutdown(self):
        if self._simulation_task:
            self._simulation_task.cancel()

    async def _simulate_cluster(self):
        """Continuously simulate realistic cluster behavior"""
        while True:
            try:
                await self._update_node_metrics()
                await self._simulate_traffic()
                # Randomly trigger events
                if random.random() < 0.02:  # 2% chance per tick
                    await self._simulate_event()
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                break

    async def _update_node_metrics(self):
        """Update realistic node metrics"""
        for node in self.nodes.values():
            if node.state == NodeState.DEAD:
                continue

            # CPU: leaders use more
            base_cpu = 45 if node.is_leader else 30
            node.cpu_usage = base_cpu + random.gauss(0, 8)
            node.cpu_usage = max(5, min(95, node.cpu_usage))

            # Memory: proportional to vector count
            node.memory_usage = 55 + random.gauss(0, 5)
            node.memory_usage = max(30, min(90, node.memory_usage))

            # Disk
            node.disk_usage = 40 + random.gauss(0, 3)
            node.disk_usage = max(20, min(85, node.disk_usage))

            # Network
            node.network_in = random.uniform(50, 200)  # MB/s
            node.network_out = random.uniform(30, 150)

            # Raft state
            if node.is_leader:
                node.raft_log_index += random.randint(5, 20)
                node.raft_term = max(node.raft_term, 1)
                node.replication_lag_ms = 0
            else:
                leader = self._get_region_leader(node.region)
                if leader:
                    lag = random.uniform(0, 50)
                    node.replication_lag_ms = lag
                    node.raft_log_index = max(0, leader.raft_log_index - random.randint(0, 5))
                    node.raft_term = leader.raft_term

            # Query metrics
            node.queries_per_sec = random.uniform(500, 3000)
            node.latency_p50 = random.uniform(5, 25)
            node.latency_p99 = random.uniform(50, 150)

            node.last_heartbeat = time.time()

    async def _simulate_traffic(self):
        """Simulate query traffic"""
        self.total_queries += random.randint(100, 500)
        # Slowly grow vector count
        if random.random() < 0.1:
            growth = random.randint(1000, 5000)
            self.total_vectors += growth
            # Distribute to random node
            node = random.choice(list(self.nodes.values()))
            if node.state != NodeState.DEAD:
                node.vector_count += growth

    async def _simulate_event(self):
        """Simulate cluster events like failures and recoveries"""
        event_types = ["leader_election", "node_recovery", "shard_rebalance", "slow_query"]
        event = random.choice(event_types)

        if event == "leader_election":
            region = random.choice(list(self.regions.keys()))
            node_ids = self.regions[region]
            old_leader = next((self.nodes[nid] for nid in node_ids if self.nodes[nid].is_leader), None)
            if old_leader:
                new_leader_id = random.choice([nid for nid in node_ids if nid != old_leader.id])
                old_leader.is_leader = False
                old_leader.state = NodeState.FOLLOWER
                self.nodes[new_leader_id].is_leader = True
                self.nodes[new_leader_id].state = NodeState.LEADER
                self.nodes[new_leader_id].raft_term += 1
                self._add_event("leader_election", f"New leader elected: {new_leader_id} in {region.value} (term {self.nodes[new_leader_id].raft_term})")

        elif event == "node_recovery":
            dead_nodes = [n for n in self.nodes.values() if n.state == NodeState.DEAD]
            if dead_nodes:
                node = random.choice(dead_nodes)
                node.state = NodeState.RECOVERING
                self._add_event("node_recovery", f"Node {node.id} recovering...")
                await asyncio.sleep(2)
                node.state = NodeState.FOLLOWER
                self._add_event("node_recovery", f"Node {node.id} recovered successfully")

        elif event == "shard_rebalance":
            shard = random.choice(list(self.shards.values()))
            self._add_event("shard_rebalance", f"Shard {shard.id} rebalanced across {shard.region.value}")

        elif event == "slow_query":
            node = random.choice(list(self.nodes.values()))
            latency = random.uniform(200, 500)
            self._add_event("slow_query", f"Slow query detected on {node.id}: {latency:.0f}ms")

    def kill_node(self, node_id: str) -> dict:
        """Simulate killing a node (chaos testing)"""
        if node_id not in self.nodes:
            return {"error": "Node not found"}

        node = self.nodes[node_id]
        was_leader = node.is_leader
        node.state = NodeState.DEAD
        node.is_leader = False
        node.cpu_usage = 0
        node.memory_usage = 0
        node.queries_per_sec = 0

        if was_leader:
            # Trigger election
            region = node.region
            candidates = [nid for nid in self.regions[region] if nid != node_id and self.nodes[nid].state != NodeState.DEAD]
            if candidates:
                new_leader_id = random.choice(candidates)
                self.nodes[new_leader_id].is_leader = True
                self.nodes[new_leader_id].state = NodeState.LEADER
                self.nodes[new_leader_id].raft_term += 1
                self._add_event("leader_election", f"Emergency election: {new_leader_id} elected after {node_id} death")

        self._add_event("node_killed", f"Node {node_id} killed (was_leader={was_leader})")
        return {"status": "killed", "node_id": node_id, "was_leader": was_leader}

    def recover_node(self, node_id: str) -> dict:
        """Recover a dead node"""
        if node_id not in self.nodes:
            return {"error": "Node not found"}

        node = self.nodes[node_id]
        if node.state != NodeState.DEAD:
            return {"error": "Node is not dead"}

        node.state = NodeState.RECOVERING
        self._add_event("node_recovery", f"Node {node_id} recovery initiated")
        # Will transition to FOLLOWER in next simulation tick
        asyncio.get_event_loop().call_later(3, self._finish_recovery, node_id)
        return {"status": "recovering", "node_id": node_id}

    def _finish_recovery(self, node_id: str):
        if node_id in self.nodes:
            self.nodes[node_id].state = NodeState.FOLLOWER
            self.nodes[node_id].start_time = time.time()
            self._add_event("node_recovery", f"Node {node_id} fully recovered")

    def _get_region_leader(self, region: RegionName) -> Optional[Node]:
        for node_id in self.regions[region]:
            if self.nodes[node_id].is_leader:
                return self.nodes[node_id]
        return None

    def _add_event(self, event_type: str, message: str):
        event = {
            "type": event_type,
            "message": message,
            "timestamp": time.time(),
        }
        self.events.append(event)
        if len(self.events) > 100:
            self.events = self.events[-100:]

    def get_cluster_state(self) -> dict:
        return {
            "nodes": {nid: n.to_dict() for nid, n in self.nodes.items()},
            "regions": {r.value: nids for r, nids in self.regions.items()},
            "shards": {str(sid): {
                "id": s.id,
                "region": s.region.value,
                "primary_node": s.primary_node,
                "replica_nodes": s.replica_nodes,
                "vector_count": s.vector_count,
                "size_mb": round(s.size_mb, 1),
                "status": s.status,
            } for sid, s in self.shards.items()},
            "total_vectors": self.total_vectors,
            "total_queries": self.total_queries,
            "uptime_seconds": round(time.time() - self.cluster_start_time, 1),
            "events": self.events[-20:],
        }

    def get_summary(self) -> dict:
        healthy = sum(1 for n in self.nodes.values() if n.state not in (NodeState.DEAD,))
        return {
            "total_nodes": len(self.nodes),
            "healthy_nodes": healthy,
            "total_regions": len(self.regions),
            "total_shards": len(self.shards),
            "total_vectors": self.total_vectors,
        }
