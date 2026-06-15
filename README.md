# AtlasDBA

**Geo-Distributed Vector Database for Planet-Scale Semantic Search**

A production-grade distributed vector database demonstration featuring real-time cluster management, HNSW-based nearest neighbor search, Raft consensus simulation, chaos engineering, and full observability — all in a single deployable application.

![Architecture](https://img.shields.io/badge/Architecture-Distributed-blue)
![Nodes](https://img.shields.io/badge/Nodes-9-green)
![Regions](https://img.shields.io/badge/Regions-3-purple)
![Shards](https://img.shields.io/badge/Shards-12-orange)

## What This Demonstrates

| Component | Implementation |
|-----------|---------------|
| **Vector Search** | Real HNSW (Hierarchical Navigable Small World) index with cosine distance |
| **Distributed Consensus** | Raft protocol simulation (leader election, log replication, partitioning) |
| **Sharding** | 12-shard consistent hashing across 3 geo-regions |
| **Replication** | RF=3 with automatic failover |
| **Chaos Engineering** | Kill nodes, partition networks, trigger elections |
| **Observability** | Real-time metrics, per-node monitoring, event log |
| **Dashboard** | React + Recharts with WebSocket live updates |

## Quick Start (Local)

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# Dashboard (dev mode)
cd dashboard
npm install
npm run dev
```

Or with the built dashboard served by the backend:

```bash
cd dashboard && npm run build && cd ../backend
uvicorn main:app --port 8000
# Visit http://localhost:8000
```

## Deploy Free on Render

1. Push this repo to GitHub
2. Connect to [Render](https://render.com)
3. Create a new **Web Service** pointing to this repo
4. Use these settings:
   - **Build Command**: `pip install -r backend/requirements.txt && cd dashboard && npm install && npm run build`
   - **Start Command**: `cd backend && uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Plan**: Free

Or deploy with the included `render.yaml` (Blueprint).

## Dashboard Features

### Cluster Overview
- Real-time node health across 3 geo-regions
- Shard distribution visualization
- Key performance indicators (QPS, latency, vector count)

### Node Health Monitor
- Per-node CPU, memory, disk usage
- Raft term and log index
- Replication lag monitoring
- QPS and latency per node

### Real-Time Metrics
- CPU usage time-series (per-node)
- Queries per second
- P99 latency tracking
- Throughput (vectors/s, queries/s)
- Replication lag history

### Raft Consensus
- Visual node state (leader/follower/candidate)
- Trigger manual elections
- Append log entries
- Election history
- Committed log viewer

### Vector Search
- Execute nearest-neighbor queries
- Batch insert operations
- Run benchmarks (P50/P95/P99 latency, Recall@10, QPS)
- Per-shard latency breakdown

### Chaos Engineering
- Kill individual nodes
- Kill cluster leaders (automatic failover)
- Network partitions
- Heal all nodes
- Real-time result logging

## Architecture

```
Client (Browser)
      │
      ├── WebSocket (/ws/metrics) ── Real-time metrics stream
      ├── WebSocket (/ws/cluster) ── Cluster state stream
      └── REST API (/api/*)       ── Operations
             │
    ┌────────┴────────┐
    │   FastAPI App    │
    ├──────────────────┤
    │  ClusterManager  │ ── 9 nodes, 3 regions, 12 shards
    │  VectorEngine    │ ── HNSW indices per shard
    │  RaftCluster     │ ── Consensus simulation
    │  MetricsCollector│ ── Time-series aggregation
    └──────────────────┘
```

## Tech Stack

- **Backend**: Python, FastAPI, NumPy, WebSockets
- **Frontend**: React 19, Vite, Tailwind CSS 4, Recharts, Lucide Icons
- **Search Algorithm**: HNSW (custom implementation)
- **Deployment**: Docker, Render (free tier)

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Cluster health check |
| POST | `/api/vectors/search` | Nearest neighbor search |
| POST | `/api/vectors/insert` | Insert a vector |
| POST | `/api/vectors/batch-insert` | Batch insert |
| GET | `/api/vectors/stats` | Index statistics |
| GET | `/api/cluster/state` | Full cluster state |
| GET | `/api/raft/state` | Raft consensus state |
| POST | `/api/raft/election` | Trigger election |
| POST | `/api/chaos/kill-leader` | Kill a leader node |
| POST | `/api/chaos/network-partition` | Create partition |
| POST | `/api/chaos/heal-all` | Recover all nodes |
| POST | `/api/benchmark/search` | Run search benchmark |
| WS | `/ws/metrics` | Real-time metrics stream |
| WS | `/ws/cluster` | Real-time cluster state |

## License

MIT
