# AtlasDBA

An educational vector-search simulator with an optional local multi-process sharded-search prototype.

> **Scope:** The default dashboard and nine-logical-node/three-region cluster view remain an in-process simulator. A separate local mode runs a coordinator and independent shard worker processes on one machine, uses HTTP RPC and per-node SQLite files, and rebuilds each in-memory graph after worker restart. It stores one copy per vector and does not implement replication, consensus, or multi-machine deployment.

## What is implemented

- A custom in-memory HNSW-style index, with twelve in-process shard indexes in the default demo.
- Random demo vectors and metadata, so searches can be tried without an external dataset.
- A Raft-inspired state simulator for elections, log entries, and partitions. It is not a production Raft implementation.
- A FastAPI service and React dashboard for search, cluster state, failure controls, and metrics.
- A benchmark endpoint for the default in-process demo. The separate local mode provides actual multi-process shard RPC and durable local writes; its results are host- and workload-specific.

The dashboard's node telemetry, region sizes, traffic, and several cluster statistics are generated for visualization. They are not measurements from real servers and are not tied to the vector index's actual in-memory vector count.

## Run locally

Use Python 3.11.11, matching `.python-version`, Render, Docker, and CI.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --reload --port 8000
```

macOS/Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m uvicorn main:app --app-dir backend --reload --port 8000
```

In a second terminal, build the dashboard dependencies from the lockfile and start Vite:

```bash
cd dashboard
npm ci
npm run dev
```

The API is available at `http://localhost:8000`; the interactive API docs are at `/docs`.

For benchmark commands below, activate the same virtual environment in that terminal first (`.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux).

## Local multiprocess shards

The default `backend/main.py` app and React dashboard still use the in-process simulator. To run the separate real local shard prototype from the repository root, start its coordinator; it starts three independent Python worker processes by default and stores each worker's vectors in its own SQLite database:

```powershell
.venv\Scripts\python.exe backend\local_cluster.py --nodes 3 --dimensions 128 --data-dir .local-cluster --port 8001
```

```bash
.venv/bin/python backend/local_cluster.py --nodes 3 --dimensions 128 --data-dir .local-cluster --port 8001
```

The coordinator and workers bind only to `127.0.0.1`. Open `http://127.0.0.1:8001/docs` for the local API. `POST /vectors/insert` accepts a caller-supplied `request_id`, a vector, and optional metadata; reuse the same request ID and payload when retrying an insert after a timeout. The coordinator deterministically maps that ID to one worker, persists it to that worker's `vectors.sqlite3`, then updates the in-memory graph. Insert responses include `shard_id`, shard-local integer `local_id`, and globally distinguishable `vector_id` in the form `shard_id:local_id` (for example, `node-0:1`). The ID is stable across restart while the shard topology is unchanged. `POST /vectors/search` fans a query out concurrently to every worker and merges local top-k results. If any worker is unavailable or returns an invalid response, the coordinator returns HTTP 503 with failed node IDs and withholds partial search results.

Each worker is a separate OS process and has a separate SQLite file under `.local-cluster/node-N/`. SQLite is the durable source; the HNSW-style graph is rebuilt from committed rows at worker startup. Stopping and restarting a worker on the same host recovers acknowledged writes. One coordinator at a time may own a data directory; an OS file lock prevents concurrent coordinators from opening the same shard files. A `cluster.json` manifest pins the node IDs/order, dimensions, seed, capacity, and routing version. Reopening with a different topology or configuration fails fast because it can hide persisted shards or change request-ID routing; no migration/rebalancing command is provided. Keep the same request ID and payload when retrying an insert after an uncertain response. The test suite exercises these contracts through actual worker processes and HTTP requests. A single worker failure affects writes routed to it and makes global search unavailable. There is no replication, quorum, consensus, automatic rebalancing, or guarantee across disk loss; the existing Raft-inspired simulator does not coordinate these worker processes.

Run a deterministic end-to-end smoke that writes, searches, kills one worker, verifies fail-closed behavior, restarts it, and verifies the same vector ID is recovered. It uses a temporary data directory and prints the expected checkpoints:

```powershell
.venv\Scripts\python.exe backend\demo_local_cluster.py
```

```text
READY workers=2
WRITE vector_id=node-0:1
SEARCH found=true
FAILURE http=503 partial_results=false
RECOVERY same_vector_id=true
CLEANUP workers_running=0
```

The smoke supervises worker processes directly; it does not add failure-control endpoints to the API.
Run only the process integration tests with:

```bash
python -m unittest discover -s tests -p test_local_cluster.py -v
```

Workers have bounded readiness and shutdown waits. The coordinator stops workers during normal shutdown and force-kills any worker that does not exit within the deadline. Test data is isolated in temporary directories and removed only after child processes exit.
## Benchmark

`POST /api/benchmark/search?num_queries=100&query_seed=2027` reports Recall@10 against exact cosine search. The startup corpus uses `corpus_seed=2026` and 75 vectors per logical shard; query vectors use the requested query seed. The `workload` response reports corpus size, dimensions, shard count, query count, index settings, latency scope, and the nearest-rank percentile rule. Search visits shard indexes sequentially in one process; timings vary by host, and inserted vectors change the measured corpus.

### Exact-vs-approximate evaluation

Run a quick one-cell smoke benchmark from the repository root:

```bash
python backend/evaluate_search.py --sizes 128 --dimensions 32 --k-values 5 --ef-values 20 --m-values 8 --ef-construction-values 50 --queries 20 --warmup-queries 3 --seed 2026 --filters none --output benchmark-results/quick-py31111.json
```

For the wider laptop sweep:

```bash
python backend/evaluate_search.py --sizes 256,1024 --dimensions 64,128 --k-values 5,10 --ef-values 20,50 --m-values 8,16 --ef-construction-values 100 --queries 100 --warmup-queries 5 --seed 2026 --output benchmark-results/local-final.json
```

For a bounded 10k-vector recall/latency sweep, the evaluator builds one index and reuses it across the requested `ef` settings:

```bash
python backend/evaluate_search.py --sizes 10000 --dimensions 64 --k-values 10 --ef-values 50,100,200 --m-values 8 --ef-construction-values 100 --queries 100 --warmup-queries 5 --seed 2026 --filters none --output benchmark-results/scale-10k-ef-final.json
```

Measured on this Windows laptop with the available Python 3.13.15 / NumPy 2.5.3 runtime (one 10k × 64 graph build, 100 queries per setting):

| Search `ef` | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | Serial QPS |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.589 | 2.808 | 3.581 | 3.992 | 354.4 |
| 100 | 0.783 | 5.047 | 6.331 | 7.134 | 207.2 |
| 200 | 0.930 | 8.855 | 10.745 | 12.299 | 110.1 |

Higher `ef` improved recall at higher local latency in this synthetic Gaussian workload. These are one host-specific run, not a cross-machine claim. The broader laptop sweep above stops at 1,024 vectors; the 10k JSON is an additional measured scale experiment. The documented project runtime is Python 3.11.11 with NumPy below 2, so rerun there before treating these values as the pinned-runtime baseline.

The JSON contains one row for each corpus, dimension, `k`, `ef`, `M`, construction setting, and search mode. The corpus and query vectors are independent seeded Gaussian vectors normalized for cosine distance; this evaluates index behavior, not semantic relevance. Exact ground truth scans the same corpus and breaks equal distances by ascending vector ID. Recall is strict ID overlap, so a different vector tied at the top-k boundary can count as a miss.

`none` rows search the graph directly. `even` and `odd` rows use metadata post-filtering with four-times candidate oversampling; this is not native filtered HNSW and can return fewer than `k` results. Latency and serial throughput exclude exact-oracle work, warmup, and graph construction. Throughput is not concurrent or distributed QPS. Results are host- and runtime-specific; compare only runs with matching metadata.

### Optional external ANN comparison

The comparison runner measures the custom AtlasDBA graph beside its exact cosine oracle and [USearch](https://github.com/unum-cloud/USearch), an Apache-2.0 native ANN library. This dependency is optional and is not installed by the app's normal requirements. The pinned release metadata says Python >=3.11 and publishes a CPython 3.11 Windows wheel, which was tested with this project's Python 3.11.11 runtime here. The upstream Python guide currently says CPython 3.12 or newer, so recheck this compatibility on upgrades; install it only for this comparison:

```bash
python -m pip install -r backend/requirements-benchmark.txt
python backend/compare_ann.py --size 1024 --dimensions 64 --queries 100 --k 10 --m 8 --ef-construction 100 --ef-values 50,100,200 --warmup-queries 5 --seed 2026 --output benchmark-results/ann-comparison-1k.json
```

Both ANN indexes use the same generated float32 corpus, 100 queries, cosine metric, `M`/connectivity 8, construction expansion 100, and single-threaded serial queries. Each graph is built once and reused across search-`ef` values. The runner records library versions, machine/runtime metadata, configuration, source hash, build time, strict Recall@10, per-query nearest-rank p50/p95/p99, and serial QPS. Build APIs differ (AtlasDBA inserts one vector at a time; USearch uses its bulk add API), so build time reflects each library's normal insertion path. Memory is reported as not measured because Python tracing excludes native allocations; no memory comparison is implied. The random Gaussian workload is synthetic and does not establish semantic quality or production performance. The two-method tuning sweep is a starting point, not exhaustive tuning. Filters are omitted because AtlasDBA's filter path uses post-filter oversampling.

### 1k measured comparison

One local run on Windows 10 (AMD64), Python 3.11.11, NumPy 1.26.4, and USearch 2.26.6; 1,024 vectors x 64 dimensions, 100 queries, k=10, seed=2026, M/connectivity=8, construction expansion=100. Graphs were built once per method and queried serially with 5 warmups. Values are specific to this host and single run. `ef` is the shared requested search expansion; equal settings are not algorithmically equivalent.

| Method | Search ef | Build (s) | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | Serial QPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact cosine | - | 0.000269 | 1.000 | 0.0789 | 0.0949 | 0.1036 | 12,242.7 |
| AtlasDBA | 50 | 1.350797 | 0.941 | 0.9105 | 1.1059 | 1.1905 | 1,058.0 |
| USearch | 50 | 0.034952 | 0.893 | 0.0283 | 0.0346 | 0.0385 | 32,461.2 |
| AtlasDBA | 100 | 1.350797 | 0.992 | 1.3761 | 1.5747 | 1.6016 | 699.8 |
| USearch | 100 | 0.034952 | 0.970 | 0.0467 | 0.0520 | 0.0552 | 21,389.5 |
| AtlasDBA | 200 | 1.350797 | 1.000 | 1.8322 | 2.0513 | 2.1351 | 531.6 |
| USearch | 200 | 0.034952 | 0.998 | 0.0771 | 0.1305 | 0.2393 | 12,576.9 |

### 10k measured comparison

Same host, runtime, seed, query count, k, and index settings; 10,000 vectors x 64 dimensions. This run took about 156 seconds overall, dominated by the AtlasDBA graph build (155.890 s). The USearch 2.26.6 Python constructor exposes no graph random-seed parameter, so the data, query set, insertion order, and AtlasDBA graph seed are fixed, while USearch's internal graph randomness is not explicitly seeded. The JSON records `usearch_graph_seed: null`.

| Method | Search ef | Build (s) | Recall@10 | p50 (ms) | p95 (ms) | p99 (ms) | Serial QPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact cosine | - | 0.002889 | 1.000 | 2.3002 | 2.6701 | 2.8307 | 273.9 |
| AtlasDBA | 50 | 155.889808 | 0.589 | 8.1739 | 9.5171 | 9.8563 | 117.2 |
| USearch | 50 | 1.933500 | 0.513 | 0.1123 | 0.2282 | 0.8087 | 6,894.6 |
| AtlasDBA | 100 | 155.889808 | 0.783 | 14.3894 | 17.2035 | 22.7575 | 77.9 |
| USearch | 100 | 1.933500 | 0.708 | 0.2250 | 0.2706 | 0.3016 | 4,661.2 |
| AtlasDBA | 200 | 155.889808 | 0.930 | 25.2847 | 29.4350 | 32.3516 | 38.8 |
| USearch | 200 | 1.933500 | 0.883 | 0.4505 | 0.5920 | 0.6323 | 2,168.7 |

These measurements show a real current limitation: at 10k vectors, AtlasDBA reaches 0.930 Recall@10 at ef=200 and takes about 156 seconds to build on this host. Treat the custom index as an educational in-process implementation, not a competitive production ANN index. Memory was not measured. Full per-query measurements, environment details, and source hashes are in `benchmark-results/ann-comparison-1k.json` and `benchmark-results/ann-comparison-10k.json`.
The optional dependency is installed and exercised by a small CI smoke on Linux and Windows, separately from the core unit-test job. To run the harness tests locally without installing USearch, run `python -m unittest discover -s tests -v`; the test double covers adapter wiring, while the documented comparison command requires the optional package.
## Next engineering steps

The local mode is still a single-host prototype. A true distributed database would need multi-machine operation, replication and recovery protocols, tested consensus for metadata/write ordering, shard rebalancing, and network-partition safety tests.

## Resume-safe description

> Built a local multi-process sharded-search prototype with independent loopback worker processes, HTTP RPC, per-node SQLite persistence, and restart recovery. The dashboard, cluster-failure controls, and Raft-inspired election/log behavior remain simulators; the local prototype has no replication or consensus.

Use specific benchmark values only after running the corrected benchmark and recording the corpus size, machine, query count, and index settings.

## License

MIT
