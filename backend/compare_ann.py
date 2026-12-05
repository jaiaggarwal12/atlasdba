"""Compare AtlasDBA, exact cosine, and optional USearch on identical local data.

The comparison is single-process, serial, CPU-only, and synthetic. It does not
measure distributed storage, concurrent serving, or semantic relevance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Callable, Optional, Sequence

# Set common math-library thread limits before importing NumPy.
for _thread_var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import numpy as np

from evaluate_search import exact_top_k, generate_dataset, nearest_rank_percentile
from vector_engine import HNSWIndex


SCHEMA_VERSION = 1


class ExactCosineIndex:
    """Exact float64 cosine scan with one-time corpus conversion and norm prep."""

    def __init__(self, corpus: np.ndarray):
        started = time.perf_counter()
        self.vectors = np.asarray(corpus, dtype=np.float64)
        self.norms = np.linalg.norm(self.vectors, axis=1)
        self.build_seconds = time.perf_counter() - started

    def search(self, query: np.ndarray, k: int) -> list[int]:
        q = np.asarray(query, dtype=np.float64)
        q_norm = float(np.linalg.norm(q))
        distances = np.ones(len(self.vectors), dtype=np.float64)
        valid_rows = self.norms != 0.0
        if q_norm != 0.0 and np.any(valid_rows):
            dots = self.vectors[valid_rows] @ q
            distances[valid_rows] = 1.0 - dots / (self.norms[valid_rows] * q_norm)
        # lexsort uses the last key as primary: distance first, stable vector ID second.
        ordered_ids = np.lexsort((np.arange(len(self.vectors)), distances))
        return ordered_ids[:k].astype(np.int64, copy=False).tolist()


def _build_custom(
    corpus: np.ndarray, dimensions: int, M: int, ef_construction: int, graph_seed: int
) -> tuple[HNSWIndex, float]:
    index = HNSWIndex(
        dim=dimensions,
        M=M,
        ef_construction=ef_construction,
        max_elements=len(corpus),
        seed=graph_seed,
    )
    started = time.perf_counter()
    for vector in corpus:
        index.insert(vector)
    return index, time.perf_counter() - started


def _resolve_usearch_factory():
    try:
        from usearch.index import Index
    except ImportError as exc:
        raise RuntimeError(
            "USearch comparison is optional. Install it with "
            "python -m pip install -r backend/requirements-benchmark.txt."
        ) from exc
    return Index


def _build_usearch(
    corpus: np.ndarray,
    dimensions: int,
    M: int,
    ef_construction: int,
    initial_ef: int,
    index_factory,
) -> tuple[object, float]:
    index = index_factory(
        ndim=dimensions,
        metric="cos",
        dtype="f32",
        connectivity=M,
        expansion_add=ef_construction,
        expansion_search=initial_ef,
    )
    keys = np.arange(len(corpus), dtype=np.int64)
    started = time.perf_counter()
    # USearch's normal bulk-ingest API, constrained to one worker.
    index.add(keys, corpus, threads=1)
    return index, time.perf_counter() - started


def _usearch_search(index, query: np.ndarray, k: int) -> list[int]:
    matches = index.search(query, count=k, threads=1)
    return [int(key) for key in np.asarray(matches.keys).reshape(-1)[:k]]


def _measure(
    method: str,
    search: Callable[[np.ndarray], list[int]],
    queries: np.ndarray,
    truth: Sequence[Sequence[int]],
    k: int,
    warmup_queries: int,
    build_seconds: float,
    build_method: str,
    M: Optional[int],
    ef_construction: Optional[int],
    ef: Optional[int],
) -> dict:
    warmup_count = min(warmup_queries, len(queries))
    for query in queries[:warmup_count]:
        search(query)

    latencies_ms = []
    recalls = []
    for query, expected in zip(queries, truth):
        started = time.perf_counter()
        actual = search(query)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        recalls.append(len(set(actual) & set(expected)) / len(expected) if expected else 1.0)

    # Independent batch pass avoids per-query timer overhead in serial QPS.
    batch_started = time.perf_counter()
    for query in queries:
        search(query)
    batch_seconds = time.perf_counter() - batch_started

    return {
        "method": method,
        "search_ef": ef,
        "M": M,
        "ef_construction": ef_construction,
        "build_seconds": round(build_seconds, 6),
        "build_method": build_method,
        "recall_at_k": round(float(np.mean(recalls)), 6) if recalls else None,
        "query_count": len(queries),
        "warmup_query_count": warmup_count,
        "latency_ms": {
            "p50": round(nearest_rank_percentile(latencies_ms, 0.50), 4),
            "p95": round(nearest_rank_percentile(latencies_ms, 0.95), 4),
            "p99": round(nearest_rank_percentile(latencies_ms, 0.99), 4),
            "percentile_method": "nearest-rank: sorted[ceil(p * n) - 1]",
        },
        "throughput_qps": round(len(queries) / batch_seconds, 4) if batch_seconds else 0.0,
        "throughput_batch_seconds": round(batch_seconds, 6),
        "throughput_scope": "serial single-query calls; one worker per method; build and exact truth excluded",
        "query_latencies_ms": [round(value, 4) for value in latencies_ms],
        "memory_bytes": None,
        "memory_note": (
            "Not measured: reliable per-index memory requires isolated-process RSS accounting; "
            "tracemalloc misses NumPy and USearch native allocations."
        ),
    }


def _source_metadata() -> dict:
    repository = Path(__file__).resolve().parents[1]
    source_files = (
        "backend/compare_ann.py",
        "backend/evaluate_search.py",
        "backend/vector_engine.py",
        "backend/requirements-benchmark.txt",
    )
    digest = hashlib.sha256()
    for relative in source_files:
        digest.update(relative.encode("utf-8"))
        digest.update(bytes((0,)))
        digest.update((repository / relative).read_bytes())
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository, check=True,
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=repository, check=True,
            capture_output=True, text=True, timeout=3,
        ).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        head, dirty = None, None
    return {
        "git_head": head,
        "working_tree_dirty": dirty,
        "source_sha256": digest.hexdigest(),
        "source_files": list(source_files),
    }


def run_comparison(
    *,
    size: int = 1024,
    dimensions: int = 64,
    query_count: int = 100,
    k: int = 10,
    M: int = 8,
    ef_construction: int = 100,
    ef_values: Sequence[int] = (50, 100),
    seed: int = 2026,
    warmup_queries: int = 5,
    usearch_index_factory=None,
    usearch_version: Optional[str] = None,
) -> dict:
    if min(size, dimensions, query_count, k, M, ef_construction) < 1:
        raise ValueError("size, dimensions, query_count, k, M, and ef_construction must be positive")
    if M < 2:
        raise ValueError("M must be at least 2")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not ef_values or any(value < 1 for value in ef_values):
        raise ValueError("ef_values must contain positive integers")
    if warmup_queries < 0:
        raise ValueError("warmup_queries cannot be negative")

    if usearch_index_factory is None:
        usearch_index_factory = _resolve_usearch_factory()
        try:
            import usearch
            usearch_version = usearch.__version__
        except (ImportError, AttributeError):
            usearch_version = "unknown"

    corpus, queries, _groups = generate_dataset(size, dimensions, query_count, seed)
    truth = [exact_top_k(corpus, query, k) for query in queries]

    exact_index = ExactCosineIndex(corpus)
    rows = [
        _measure(
            "exact-cosine", lambda query: exact_index.search(query, k), queries, truth, k, warmup_queries,
            exact_index.build_seconds, "float64 corpus conversion and cached row norms",
            None, None, None,
        )
    ]
    if rows[0]["recall_at_k"] != 1.0:
        raise RuntimeError("exact timing path did not match the exact oracle")

    custom_index, custom_build_seconds = _build_custom(
        corpus, dimensions, M, ef_construction, seed + 2
    )
    usearch_index, usearch_build_seconds = _build_usearch(
        corpus, dimensions, M, ef_construction, ef_values[0], usearch_index_factory
    )

    for ef in ef_values:
        rows.append(
            _measure(
                "atlasdba-hnsw-style",
                lambda query, index=custom_index, setting=ef: [
                    node_id for _, node_id in index.search(query, k=k, ef=setting)
                ],
                queries, truth, k, warmup_queries, custom_build_seconds,
                "per-vector HNSW-style insert", M, ef_construction, ef,
            )
        )
        # Change only search expansion; the same USearch graph is reused.
        usearch_index.expansion_search = ef
        rows.append(
            _measure(
                "usearch",
                lambda query, index=usearch_index: _usearch_search(index, query, k),
                queries, truth, k, warmup_queries, usearch_build_seconds,
                "bulk Index.add(..., threads=1)", M, ef_construction, ef,
            )
        )

    try:
        import usearch as usearch_package
        actual_usearch_version = usearch_package.__version__
    except (ImportError, AttributeError):
        actual_usearch_version = usearch_version or "test-double"

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "AtlasDBA local exact-vs-ANN comparison",
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "usearch_version": actual_usearch_version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or None,
            "logical_cpu_count": os.cpu_count(),
            "thread_policy": {
                "numpy_thread_env": {
                    name: os.environ.get(name)
                    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS")
                },
                "usearch_threads": 1,
                "query_schedule": "serial",
            },
        },
        "workload": {
            "corpus_size": size,
            "dimensions": dimensions,
            "query_count": query_count,
            "k": k,
            "seed": seed,
            "corpus_seed": seed,
            "query_seed": seed + 1,
            "atlas_graph_seed": seed + 2,
            "usearch_graph_seed": None,
            "distribution": "independent standard-normal float32 vectors, row-normalized for cosine",
            "metric": "cosine distance",
            "filtered_search": False,
            "filter_note": "omitted because the custom benchmark uses post-filter oversampling",
        },
        "configuration": {
            "M_or_connectivity": M,
            "ef_construction_or_expansion_add": ef_construction,
            "search_ef_or_expansion_search_values": list(ef_values),
            "atlasdba_storage": "float32",
            "usearch_storage": "f32",
            "usearch_metric": "cos",
            "build_method_note": (
                "Build time includes each method's normal construction API: AtlasDBA per-vector "
                "insert, USearch bulk add, and exact float64 matrix/norm preparation."
            ),
        },
        "metric_definitions": {
            "recall_at_k": "strict stable-ID overlap with exact_top_k over the same float32 corpus",
            "exact_latency": "full float64 cosine scan with precomputed corpus norms, including stable top-k ordering",
            "latency": "per-query wall-clock call; warmups excluded",
            "percentiles": "nearest-rank: sorted[ceil(p * n) - 1]",
            "throughput": "separate serial batch wall time divided by query count; exact truth and build excluded",
            "memory": "not measured; native allocations require isolated-process RSS accounting",
        },
        "runs": rows,
        "source": _source_metadata(),
    }


def _ints(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("provide at least one integer")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--dimensions", type=int, default=64)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--m", type=int, default=8)
    parser.add_argument("--ef-construction", type=int, default=100)
    parser.add_argument("--ef-values", type=_ints, default=[50, 100])
    parser.add_argument("--warmup-queries", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, help="write JSON here; defaults to stdout")
    args = parser.parse_args(argv)
    try:
        result = run_comparison(
            size=args.size,
            dimensions=args.dimensions,
            query_count=args.queries,
            k=args.k,
            M=args.m,
            ef_construction=args.ef_construction,
            ef_values=args.ef_values,
            seed=args.seed,
            warmup_queries=args.warmup_queries,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    result["invocation"] = {
        "python_executable": sys.executable,
        "arguments": list(argv) if argv is not None else sys.argv[1:],
    }
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
