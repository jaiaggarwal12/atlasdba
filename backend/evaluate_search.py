"""Local exact-vs-approximate evaluation for AtlasDBA's HNSW-style index.

This evaluates only the custom in-process graph index. It does not measure
distributed storage, parallel shard search, or semantic relevance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Iterable, Optional, Sequence

import numpy as np

from vector_engine import HNSWIndex


SCHEMA_VERSION = 1
DEFAULT_FILTERS = ("none", "even", "odd")
FILTER_OVERSAMPLE = 4


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32).copy()
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms != 0)
    return vectors


def generate_dataset(
    corpus_size: int,
    dimensions: int,
    query_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create fixed normalized random vectors, queries, and deterministic tags."""
    if corpus_size < 1 or dimensions < 1 or query_count < 1:
        raise ValueError("corpus_size, dimensions, and query_count must be positive")
    corpus_rng = np.random.default_rng(seed)
    query_rng = np.random.default_rng(seed + 1)
    corpus = normalize_rows(corpus_rng.standard_normal((corpus_size, dimensions)))
    queries = normalize_rows(query_rng.standard_normal((query_count, dimensions)))
    groups = ["even" if vector_id % 2 == 0 else "odd" for vector_id in range(corpus_size)]
    return corpus, queries, groups


def exact_top_k(
    corpus: np.ndarray,
    query: np.ndarray,
    k: int,
    eligible_ids: Optional[Iterable[int]] = None,
) -> list[int]:
    """Exact cosine top-k, with zero-vector distance 1 and ties by stable ID."""
    # Keep the stored corpus values, but score them in float64 for a stronger
    # exact reference around close distances and tie boundaries.
    corpus = np.asarray(corpus, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    if corpus.ndim != 2:
        raise ValueError("corpus must be a 2D matrix")
    if query.shape != (corpus.shape[1],):
        raise ValueError(f"Expected query with {corpus.shape[1]} dimensions")
    if k <= 0 or corpus.shape[0] == 0:
        return []

    ids = list(range(corpus.shape[0])) if eligible_ids is None else sorted(set(eligible_ids))
    query_norm = float(np.linalg.norm(query))
    scored = []
    for vector_id in ids:
        if vector_id < 0 or vector_id >= corpus.shape[0]:
            raise ValueError(f"eligible vector id out of range: {vector_id}")
        vector = corpus[vector_id]
        vector_norm = float(np.linalg.norm(vector))
        if query_norm == 0.0 or vector_norm == 0.0:
            distance = 1.0
        else:
            distance = 1.0 - float(np.dot(query, vector)) / (query_norm * vector_norm)
        scored.append((distance, vector_id))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [vector_id for _, vector_id in scored[:k]]


def nearest_rank_percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be between 0 and 1")
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[min(rank - 1, len(ordered) - 1)]


def _build_index(
    corpus: np.ndarray,
    groups: Sequence[str],
    M: int,
    ef_construction: int,
    graph_seed: int,
) -> tuple[HNSWIndex, float]:
    index = HNSWIndex(
        dim=corpus.shape[1],
        M=M,
        ef_construction=ef_construction,
        max_elements=len(corpus),
        seed=graph_seed,
    )
    started = time.perf_counter()
    for vector_id, vector in enumerate(corpus):
        index.insert(vector, {"group": groups[vector_id]})
    return index, time.perf_counter() - started


def _ann_ids(
    index: HNSWIndex,
    query: np.ndarray,
    k: int,
    ef: int,
    filter_value: Optional[str],
) -> tuple[list[int], int, int]:
    candidate_k = min(index.current_count, k if filter_value is None else k * FILTER_OVERSAMPLE)
    effective_ef = max(ef, candidate_k, k)
    candidates = index.search(query, k=candidate_k, ef=effective_ef)
    if filter_value is None:
        return [node_id for _, node_id in candidates[:k]], candidate_k, effective_ef
    filtered = [
        node_id for _, node_id in candidates
        if index.metadata.get(node_id, {}).get("group") == filter_value
    ]
    return filtered[:k], candidate_k, effective_ef


def _evaluate_cell(
    index: HNSWIndex,
    corpus: np.ndarray,
    queries: np.ndarray,
    groups: Sequence[str],
    k: int,
    ef: int,
    filter_value: Optional[str],
    warmup_queries: int,
) -> dict:
    if filter_value is None:
        eligible_ids = list(range(len(corpus)))
        filter_description = {"mode": "none", "value": None}
    else:
        eligible_ids = [i for i, group in enumerate(groups) if group == filter_value]
        filter_description = {
            "mode": "metadata post-filter",
            "field": "group",
            "value": filter_value,
            "candidate_oversample": FILTER_OVERSAMPLE,
        }

    truth = [
        exact_top_k(corpus, query, k, eligible_ids=eligible_ids)
        for query in queries
    ]

    warmup_count = min(warmup_queries, len(queries))
    for query in queries[:warmup_count]:
        _ann_ids(index, query, k, ef, filter_value)

    latencies_ms = []
    recalls = []
    returned_counts = []
    underfilled_queries = 0

    for query, exact_ids in zip(queries, truth):
        started = time.perf_counter()
        approximate_ids, candidate_k, effective_ef = _ann_ids(index, query, k, ef, filter_value)
        latencies_ms.append((time.perf_counter() - started) * 1000)
        returned_counts.append(len(approximate_ids))
        if len(approximate_ids) < len(exact_ids):
            underfilled_queries += 1
        if exact_ids:
            recalls.append(len(set(approximate_ids) & set(exact_ids)) / len(exact_ids))

    # Measure throughput in a separate batch pass. This interval includes the
    # Python iteration and post-filter work, but excludes exact truth and graph build.
    batch_started = time.perf_counter()
    for query in queries:
        _ann_ids(index, query, k, ef, filter_value)
    batch_seconds = time.perf_counter() - batch_started

    return {
        "k": k,
        "M": index.M,
        "ef_construction": index.ef_construction,
        "requested_ef": ef,
        "effective_ef": effective_ef,
        "filter": filter_description,
        "candidate_k": candidate_k,
        "candidate_oversample": FILTER_OVERSAMPLE if filter_value is not None else 1,
        "recall_at_k": round(float(np.mean(recalls)), 6) if recalls else None,
        "recall_query_count": len(recalls),
        "mean_returned": round(float(np.mean(returned_counts)), 4),
        "underfilled_query_count": underfilled_queries,
        "latency_ms": {
            "p50": round(nearest_rank_percentile(latencies_ms, 0.50), 4),
            "p95": round(nearest_rank_percentile(latencies_ms, 0.95), 4),
            "p99": round(nearest_rank_percentile(latencies_ms, 0.99), 4),
            "percentile_method": "nearest rank: sorted[ceil(p * n) - 1]",
        },
        "throughput_qps": round(len(queries) / batch_seconds, 4) if batch_seconds else 0.0,
        "throughput_batch_seconds": round(batch_seconds, 6),
        "throughput_scope": (
            "serial ANN call batch; includes post-filter when configured; "
            "excludes exact oracle, warmup, and graph build"
        ),
        "query_count": len(queries),
        "warmup_query_count": warmup_count,
        "query_latencies_ms": [round(value, 4) for value in latencies_ms],
    }


def evaluate(
    sizes: Sequence[int],
    dimensions: Sequence[int],
    k_values: Sequence[int],
    ef_values: Sequence[int],
    m_values: Sequence[int],
    ef_construction_values: Sequence[int],
    query_count: int,
    seed: int,
    warmup_queries: int = 5,
    filters: Sequence[Optional[str]] = (None, "even", "odd"),
) -> dict:
    values = [*sizes, *dimensions, *k_values, *ef_values, *m_values, *ef_construction_values]
    if not values or any(value < 1 for value in values):
        raise ValueError("all sizes and index settings must be positive")
    if any(value < 2 for value in m_values):
        raise ValueError("M must be at least 2")
    if query_count < 1 or warmup_queries < 0:
        raise ValueError("query_count must be positive and warmup_queries non-negative")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not filters:
        raise ValueError("at least one filter mode is required")

    runs = []
    datasets = []
    for corpus_size in sizes:
        for dim in dimensions:
            corpus, queries, groups = generate_dataset(corpus_size, dim, query_count, seed)
            dataset_meta = {
                "corpus_size": corpus_size,
                "dimensions": dim,
                "query_count": query_count,
                "corpus_seed": seed,
                "query_seed": seed + 1,
                "graph_seed": seed + 2,
                "distribution": "independent standard-normal vectors, row-normalized for cosine",
                "metadata_filter": "group alternates by stable vector ID: even / odd",
            }
            datasets.append(dataset_meta)
            for M in m_values:
                for ef_construction in ef_construction_values:
                    index, build_seconds = _build_index(
                        corpus, groups, M, ef_construction, seed + 2
                    )
                    for k in k_values:
                        for ef in ef_values:
                            for filter_value in filters:
                                row = _evaluate_cell(
                                    index, corpus, queries, groups, k, ef,
                                    filter_value, warmup_queries,
                                )
                                row.update(dataset_meta)
                                row["index_build_seconds"] = round(build_seconds, 6)
                                runs.append(row)

    environment = {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "logical_cpu_count": os.cpu_count(),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": "AtlasDBA custom in-process HNSW-style index",
        "environment": environment,
        "metric_definitions": {
            "ground_truth": "float64 exact cosine distance over the same float32 corpus; stable ID breaks ties",
            "recall_at_k": "mean strict-ID overlap / min(k, eligible corpus size); no eligible items => null",
            "tie_policy": "strict IDs; exact ties sort by ascending stable vector ID",
            "filter_policy": "metadata post-filter with fixed 4x candidate oversampling; not native filtered HNSW",
            "latency": "per-query ANN call plus post-filter if enabled; excludes exact oracle and graph build",
            "throughput": "measured serial ANN batch wall time / query count; excludes exact oracle, warmup, and graph build",
            "percentiles": "nearest-rank, sorted[ceil(p * n) - 1]",
        },
        "sweep": {
            "sizes": list(sizes),
            "dimensions": list(dimensions),
            "k_values": list(k_values),
            "ef_values": list(ef_values),
            "M_values": list(m_values),
            "ef_construction_values": list(ef_construction_values),
            "query_count": query_count,
            "warmup_queries": warmup_queries,
            "seed": seed,
        },
        "datasets": datasets,
        "runs": runs,
    }


def _ints(value: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values:
        raise argparse.ArgumentTypeError("provide at least one integer")
    return values


def _source_metadata() -> dict:
    """Identify the exact evaluator/index source without requiring Git."""
    repository = Path(__file__).resolve().parents[1]
    source_files = ("backend/evaluate_search.py", "backend/vector_engine.py")
    digest = hashlib.sha256()
    for relative in source_files:
        digest.update(relative.encode("utf-8"))
        digest.update(bytes((0,)))
        digest.update((repository / relative).read_bytes())
    git_head = None
    git_dirty = None
    try:
        git_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repository, check=True,
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        git_dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=repository, check=True,
            capture_output=True, text=True, timeout=3,
        ).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "git_head": git_head,
        "working_tree_dirty": git_dirty,
        "source_sha256": digest.hexdigest(),
        "source_files": list(source_files),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=_ints, default=[256, 1024])
    parser.add_argument("--dimensions", type=_ints, default=[64, 128])
    parser.add_argument("--k-values", type=_ints, default=[5, 10])
    parser.add_argument("--ef-values", type=_ints, default=[20, 50])
    parser.add_argument("--m-values", type=_ints, default=[8, 16])
    parser.add_argument("--ef-construction-values", type=_ints, default=[100])
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--warmup-queries", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--filters", default=",".join(DEFAULT_FILTERS))
    parser.add_argument("--output", type=Path, help="write JSON here; defaults to stdout")
    args = parser.parse_args(argv)

    filter_values = []
    for value in args.filters.split(","):
        value = value.strip().lower()
        if value == "none":
            filter_values.append(None)
        elif value in ("even", "odd"):
            filter_values.append(value)
        else:
            parser.error(f"unsupported filter {value!r}; choose none,even,odd")

    try:
        result = evaluate(
            sizes=args.sizes,
            dimensions=args.dimensions,
            k_values=args.k_values,
            ef_values=args.ef_values,
            m_values=args.m_values,
            ef_construction_values=args.ef_construction_values,
            query_count=args.queries,
            seed=args.seed,
            warmup_queries=args.warmup_queries,
            filters=filter_values,
        )
    except ValueError as exc:
        parser.error(str(exc))
    result["source"] = _source_metadata()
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
