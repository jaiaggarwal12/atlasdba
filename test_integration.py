"""Integration test for AtlasDBA - validates all endpoints"""
import httpx
import sys

BASE = "http://localhost:8000"
passed = 0
failed = 0

def test(name, func):
    global passed, failed
    try:
        func()
        print(f"  ✓ {name}")
        passed += 1
    except Exception as e:
        print(f"  ✗ {name}: {e}")
        failed += 1

def t_health():
    r = httpx.get(f"{BASE}/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "healthy"
    assert d["cluster"]["total_nodes"] == 9
    assert d["cluster"]["total_regions"] == 3

def t_cluster_state():
    r = httpx.get(f"{BASE}/api/cluster/state")
    assert r.status_code == 200
    d = r.json()
    assert len(d["nodes"]) == 9
    assert len(d["regions"]) == 3
    assert len(d["shards"]) == 12

def t_metrics():
    r = httpx.get(f"{BASE}/api/metrics/current")
    assert r.status_code == 200
    d = r.json()
    assert "summary" in d
    assert d["summary"]["total_nodes"] == 9

def t_vector_search():
    r = httpx.post(f"{BASE}/api/vectors/search", json={"top_k": 5, "dimension": 128})
    assert r.status_code == 200
    d = r.json()
    assert len(d["results"]) == 5
    assert d["metadata"]["shards_searched"] == 12

def t_vector_insert():
    r = httpx.post(f"{BASE}/api/vectors/insert", json={"dimension": 128})
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "inserted"

def t_batch_insert():
    r = httpx.post(f"{BASE}/api/vectors/batch-insert?count=50")
    assert r.status_code == 200
    d = r.json()
    assert d["inserted"] == 50

def t_vector_stats():
    r = httpx.get(f"{BASE}/api/vectors/stats")
    assert r.status_code == 200
    d = r.json()
    assert d["num_shards"] == 12
    assert d["total_vectors"] > 0

def t_raft_state():
    r = httpx.get(f"{BASE}/api/raft/state")
    assert r.status_code == 200
    d = r.json()
    assert d["leader_id"] is not None
    assert len(d["nodes"]) == 9

def t_raft_election():
    r = httpx.post(f"{BASE}/api/raft/election?candidate_id=node-3")
    assert r.status_code == 200
    d = r.json()
    assert d["success"] == True
    assert d["new_leader"] == "node-3"

def t_raft_append():
    r = httpx.post(f"{BASE}/api/raft/append?command=TEST_WRITE")
    assert r.status_code == 200
    d = r.json()
    assert d["committed"] == True

def t_chaos_kill_leader():
    r = httpx.post(f"{BASE}/api/chaos/kill-leader")
    assert r.status_code == 200
    d = r.json()
    assert "node_id" in d or "node-" in str(d)

def t_chaos_heal():
    r = httpx.post(f"{BASE}/api/chaos/heal-all")
    assert r.status_code == 200

def t_benchmark():
    r = httpx.post(f"{BASE}/api/benchmark/search?num_queries=20")
    assert r.status_code == 200
    d = r.json()
    assert d["num_queries"] == 20
    assert 0.0 <= d["recall_at_10"] <= 1.0
    assert "Exact cosine" in d["recall_method"]
    assert d["latency_p50_ms"] > 0

def t_prometheus():
    r = httpx.get(f"{BASE}/api/metrics/prometheus")
    assert r.status_code == 200
    assert "atlasdba_cpu_usage" in r.text

def t_spa_serving():
    r = httpx.get(f"{BASE}/")
    assert r.status_code == 200
    assert "AtlasDBA" in r.text

print("\n=== AtlasDBA Integration Tests ===\n")

test("Health check", t_health)
test("Cluster state", t_cluster_state)
test("Metrics current", t_metrics)
test("Vector search", t_vector_search)
test("Vector insert", t_vector_insert)
test("Batch insert", t_batch_insert)
test("Vector stats", t_vector_stats)
test("Raft state", t_raft_state)
test("Raft election", t_raft_election)
test("Raft log append", t_raft_append)
test("Chaos: kill leader", t_chaos_kill_leader)
test("Chaos: heal all", t_chaos_heal)
test("Benchmark search", t_benchmark)
test("Prometheus metrics", t_prometheus)
test("SPA serving (dashboard)", t_spa_serving)

print(f"\n{'='*40}")
print(f"Results: {passed} passed, {failed} failed")
print(f"{'='*40}\n")

sys.exit(0 if failed == 0 else 1)
