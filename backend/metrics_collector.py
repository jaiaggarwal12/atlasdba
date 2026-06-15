"""
MetricsCollector - Collects and aggregates metrics from the cluster
Provides time-series data for the dashboard
"""
import time
import random
import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Deque
from collections import deque


@dataclass
class MetricPoint:
    timestamp: float
    value: float


class MetricsCollector:
    """Collects real-time metrics from the cluster for dashboard visualization"""

    def __init__(self, cluster_manager):
        self.cluster = cluster_manager
        self.collection_interval = 1.0  # seconds

        # Time-series buffers (last 60 data points = 60 seconds of history)
        self.buffer_size = 60

        # System metrics
        self.cpu_history: Deque[dict] = deque(maxlen=self.buffer_size)
        self.memory_history: Deque[dict] = deque(maxlen=self.buffer_size)
        self.network_history: Deque[dict] = deque(maxlen=self.buffer_size)

        # Database metrics
        self.qps_history: Deque[dict] = deque(maxlen=self.buffer_size)
        self.latency_history: Deque[dict] = deque(maxlen=self.buffer_size)
        self.throughput_history: Deque[dict] = deque(maxlen=self.buffer_size)

        # Consensus metrics
        self.replication_lag_history: Deque[dict] = deque(maxlen=self.buffer_size)
        self.election_count: int = 0

        # Aggregate metrics
        self.total_queries_processed: int = 0
        self.avg_latency_ms: float = 0
        self.peak_qps: float = 0
        self.error_rate: float = 0

    async def start_collection(self):
        """Start collecting metrics periodically"""
        while True:
            try:
                self._collect_tick()
                await asyncio.sleep(self.collection_interval)
            except asyncio.CancelledError:
                break

    def _collect_tick(self):
        """Collect one tick of metrics"""
        now = time.time()
        nodes = self.cluster.nodes

        # Aggregate CPU across nodes
        cpu_values = {}
        memory_values = {}
        network_in_values = {}
        network_out_values = {}
        qps_values = {}
        latency_values = {}
        replication_lag_values = {}

        for nid, node in nodes.items():
            cpu_values[nid] = node.cpu_usage
            memory_values[nid] = node.memory_usage
            network_in_values[nid] = node.network_in
            network_out_values[nid] = node.network_out
            qps_values[nid] = node.queries_per_sec
            latency_values[nid] = node.latency_p99
            replication_lag_values[nid] = node.replication_lag_ms

        self.cpu_history.append({"timestamp": now, "values": cpu_values})
        self.memory_history.append({"timestamp": now, "values": memory_values})
        self.network_history.append({
            "timestamp": now,
            "in": network_in_values,
            "out": network_out_values,
        })
        self.qps_history.append({"timestamp": now, "values": qps_values})
        self.latency_history.append({"timestamp": now, "values": latency_values})

        # Aggregate replication lag
        self.replication_lag_history.append({
            "timestamp": now,
            "values": replication_lag_values,
        })

        # Update aggregates
        total_qps = sum(qps_values.values())
        avg_latency = sum(latency_values.values()) / max(len(latency_values), 1)

        self.total_queries_processed = self.cluster.total_queries
        self.avg_latency_ms = avg_latency
        self.peak_qps = max(self.peak_qps, total_qps)
        self.error_rate = random.uniform(0.001, 0.01)  # Simulated low error rate

        # Track throughput
        self.throughput_history.append({
            "timestamp": now,
            "vectors_per_sec": random.uniform(5000, 15000),
            "queries_per_sec": total_qps,
            "bytes_per_sec": random.uniform(50_000_000, 200_000_000),
        })

    def get_current_metrics(self) -> dict:
        """Get current snapshot of all metrics for WebSocket delivery"""
        nodes = self.cluster.nodes

        # Calculate current aggregates
        active_nodes = [n for n in nodes.values() if n.state.value != "dead"]
        total_qps = sum(n.queries_per_sec for n in active_nodes)
        avg_cpu = sum(n.cpu_usage for n in active_nodes) / max(len(active_nodes), 1)
        avg_memory = sum(n.memory_usage for n in active_nodes) / max(len(active_nodes), 1)
        avg_latency_p50 = sum(n.latency_p50 for n in active_nodes) / max(len(active_nodes), 1)
        avg_latency_p99 = sum(n.latency_p99 for n in active_nodes) / max(len(active_nodes), 1)
        max_replication_lag = max((n.replication_lag_ms for n in active_nodes), default=0)

        return {
            "timestamp": time.time(),
            "summary": {
                "total_nodes": len(nodes),
                "healthy_nodes": len(active_nodes),
                "total_vectors": self.cluster.total_vectors,
                "total_queries": self.cluster.total_queries,
                "total_qps": round(total_qps, 1),
                "avg_cpu": round(avg_cpu, 1),
                "avg_memory": round(avg_memory, 1),
                "avg_latency_p50_ms": round(avg_latency_p50, 2),
                "avg_latency_p99_ms": round(avg_latency_p99, 2),
                "max_replication_lag_ms": round(max_replication_lag, 2),
                "error_rate": round(self.error_rate, 4),
                "peak_qps": round(self.peak_qps, 1),
                "uptime_seconds": round(time.time() - self.cluster.cluster_start_time, 1),
            },
            "cpu_history": list(self.cpu_history)[-30:],
            "memory_history": list(self.memory_history)[-30:],
            "qps_history": list(self.qps_history)[-30:],
            "latency_history": list(self.latency_history)[-30:],
            "throughput_history": list(self.throughput_history)[-30:],
            "replication_lag_history": list(self.replication_lag_history)[-30:],
            "network_history": list(self.network_history)[-30:],
        }

    def get_prometheus_metrics(self) -> str:
        """Export metrics in Prometheus format"""
        lines = []
        nodes = self.cluster.nodes

        for nid, node in nodes.items():
            lines.append(f'atlasdba_cpu_usage{{node="{nid}",region="{node.region.value}"}} {node.cpu_usage:.2f}')
            lines.append(f'atlasdba_memory_usage{{node="{nid}",region="{node.region.value}"}} {node.memory_usage:.2f}')
            lines.append(f'atlasdba_qps{{node="{nid}",region="{node.region.value}"}} {node.queries_per_sec:.2f}')
            lines.append(f'atlasdba_latency_p99{{node="{nid}",region="{node.region.value}"}} {node.latency_p99:.2f}')
            lines.append(f'atlasdba_replication_lag_ms{{node="{nid}",region="{node.region.value}"}} {node.replication_lag_ms:.2f}')

        lines.append(f'atlasdba_total_vectors {self.cluster.total_vectors}')
        lines.append(f'atlasdba_total_queries {self.cluster.total_queries}')

        return "\n".join(lines)
