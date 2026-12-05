"""Local coordinator for a small real multiprocess, single-host shard prototype.

This is a local storage/RPC demonstration, not a replicated or consensus-backed DB.
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from typing import Callable, Optional
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
import httpx
import uvicorn


class CoordinatorInsertRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    request_id: str = Field(min_length=1, max_length=128)
    vector: list[float]
    metadata: dict = Field(default_factory=dict)


class CoordinatorSearchRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    query: list[float]
    top_k: int = Field(default=10, ge=1, le=1000)
    ef: int = Field(default=50, ge=1, le=10000)


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


class LocalNodeProcess:
    def __init__(
        self,
        *,
        node_id: str,
        port: int,
        directory: Path,
        database_path: Path,
        seed: int,
        dimensions: int,
        max_elements: int,
        startup_timeout: float,
        port_allocator: Callable[[], int],
    ) -> None:
        self.node_id = node_id
        self.port = port
        self.directory = directory
        self.database_path = database_path
        self.seed = seed
        self.dimensions = dimensions
        self.max_elements = max_elements
        self.startup_timeout = startup_timeout
        self.port_allocator = port_allocator
        self.shutdown_token = uuid.uuid4().hex
        self.process: Optional[subprocess.Popen] = None
        self.generation = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def log_path(self) -> Path:
        return self.directory / "worker.log"

    def _log_tail(self, start_offset: int = 0) -> str:
        try:
            content = self.log_path.read_bytes()[start_offset:].decode("utf-8", errors="replace")
            return "\n".join(content.splitlines()[-20:])
        except OSError:
            return "(worker log unavailable)"

    def start(self) -> dict:
        if self.process is not None and self.process.poll() is None:
            return self.wait_ready()
        self.directory.mkdir(parents=True, exist_ok=True)
        script = Path(__file__).with_name("shard_node.py").resolve()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        child_environment = os.environ.copy()
        child_environment["ATLASDBA_NODE_SHUTDOWN_TOKEN"] = self.shutdown_token
        for attempt in range(3):
            log_start = self.log_path.stat().st_size if self.log_path.exists() else 0
            command = [
                sys.executable,
                str(script),
                "--node-id", self.node_id,
                "--host", "127.0.0.1",
                "--port", str(self.port),
                "--dimensions", str(self.dimensions),
                "--database", str(self.database_path.resolve()),
                "--seed", str(self.seed),
                "--max-elements", str(self.max_elements),
            ]
            with self.log_path.open("ab") as log:
                self.process = subprocess.Popen(
                    command,
                    cwd=str(Path(__file__).resolve().parents[1]),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=log,
                    env=child_environment,
                    close_fds=True,
                    creationflags=creationflags,
                )
            self.generation += 1
            try:
                return self.wait_ready()
            except Exception:
                exited_early = self.process is not None and self.process.poll() is not None
                recent_log = self._log_tail(log_start).lower()
                port_collision = any(token in recent_log for token in (
                    "address already in use",
                    "winerror 10048",
                    "only one usage of each socket address",
                ))
                self.stop(graceful=False)
                if not (exited_early and port_collision and attempt < 2):
                    raise
                self.port = self.port_allocator()
        raise RuntimeError(f"could not start {self.node_id} after bounded port retries")

    def wait_ready(self) -> dict:
        deadline = time.monotonic() + self.startup_timeout
        last_error = "no health response"
        while time.monotonic() < deadline:
            if self.process is None:
                raise RuntimeError(f"{self.node_id} has not been started")
            exit_code = self.process.poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"{self.node_id} exited during startup (code {exit_code}); log tail:\n{self._log_tail()}"
                )
            try:
                response = httpx.get(f"{self.url}/health", timeout=0.3)
                if response.status_code == 200:
                    health = response.json()
                    if health.get("node_id") == self.node_id:
                        return health
                last_error = f"health returned HTTP {response.status_code}"
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.05)
        raise TimeoutError(
            f"timed out waiting {self.startup_timeout:.1f}s for {self.node_id}: {last_error}; "
            f"process_exit={self.process.poll() if self.process else None}; log tail:\n{self._log_tail()}"
        )

    def stop(self, graceful: bool = True, timeout: float = 2.0) -> None:
        process = self.process
        if process is None or process.poll() is not None:
            return
        if graceful:
            try:
                httpx.post(
                    f"{self.url}/admin/shutdown",
                    headers={"X-Shutdown-Token": self.shutdown_token},
                    timeout=0.5,
                )
            except httpx.HTTPError:
                pass
        else:
            process.kill()
        try:
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=timeout)


class LocalProcessCluster:
    """Owns independent local shard processes and their durable SQLite files."""

    def __init__(
        self,
        *,
        node_count: int = 3,
        dimensions: int = 128,
        data_dir: Path,
        seed: int = 2026,
        max_elements: int = 10000,
        startup_timeout: float = 10.0,
        rpc_timeout: float = 2.0,
    ) -> None:
        if node_count < 1 or dimensions < 1 or max_elements < 1:
            raise ValueError("node_count, dimensions, and max_elements must be positive")
        if startup_timeout <= 0 or rpc_timeout <= 0:
            raise ValueError("timeouts must be positive")
        self.node_count = node_count
        self.dimensions = dimensions
        self.data_dir = Path(data_dir).resolve()
        self.seed = seed
        self.max_elements = max_elements
        self.startup_timeout = startup_timeout
        self.rpc_timeout = rpc_timeout
        self.nodes = {}
        self._lifecycle_lock = threading.RLock()
        self._started = False
        self._closing = False
        self._data_lock_file = None
        allocated_ports = set()
        for index in range(node_count):
            node_id = f"node-{index}"
            port = self._allocate_unique_port(allocated_ports)
            allocated_ports.add(port)
            self.nodes[node_id] = LocalNodeProcess(
                node_id=node_id,
                port=port,
                directory=self.data_dir / node_id,
                database_path=self.data_dir / node_id / "vectors.sqlite3",
                seed=seed + index,
                dimensions=dimensions,
                max_elements=max_elements,
                startup_timeout=startup_timeout,
                port_allocator=lambda used=allocated_ports: self._allocate_unique_port(used),
            )

    @staticmethod
    def _allocate_unique_port(used_ports: set[int]) -> int:
        port = _free_loopback_port()
        while port in used_ports:
            port = _free_loopback_port()
        used_ports.add(port)
        return port

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._closing:
                raise RuntimeError("cluster is closing and cannot be restarted")
            if self._started:
                return
            self._acquire_data_dir_lock()
            try:
                self._validate_or_create_manifest()
                for node in self.nodes.values():
                    node.start()
                self._started = True
            except Exception:
                self._stop_all_workers()
                if not any(node.process is not None and node.process.poll() is None for node in self.nodes.values()):
                    self._release_data_dir_lock()
                raise

    def close(self) -> None:
        with self._lifecycle_lock:
            workers_running = any(
                node.process is not None and node.process.poll() is None
                for node in self.nodes.values()
            )
            if self._closing and not workers_running and self._data_lock_file is None:
                return
            self._closing = True
            errors = self._stop_all_workers()
            self._started = False
            # Keep the data-directory lock if any child remains alive; that prevents
            # a second coordinator from opening the same SQLite files concurrently.
            if not any(node.process is not None and node.process.poll() is None for node in self.nodes.values()):
                self._release_data_dir_lock()
            if errors:
                failed_nodes = ", ".join(node_id for node_id, _ in errors)
                raise RuntimeError(f"failed to stop shard workers: {failed_nodes}") from errors[0][1]

    def _stop_all_workers(self) -> list[tuple[str, Exception]]:
        errors = []
        for node in reversed(list(self.nodes.values())):
            try:
                node.stop(graceful=True)
            except Exception as exc:
                errors.append((node.node_id, exc))
        return errors

    def _acquire_data_dir_lock(self) -> None:
        if self._data_lock_file is not None:
            return
        self.data_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.data_dir / "coordinator.lock"
        handle = lock_path.open("a+b")
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            handle.close()
            raise RuntimeError(f"data directory is already in use by another coordinator: {self.data_dir}") from exc
        self._data_lock_file = handle

    def _release_data_dir_lock(self) -> None:
        handle = self._data_lock_file
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()
            self._data_lock_file = None

    def _expected_manifest(self) -> dict:
        return {
            "schema_version": 1,
            "node_ids": list(self.nodes),
            "dimensions": self.dimensions,
            "seed": self.seed,
            "max_elements_per_node": self.max_elements,
            "routing": "blake2b-request-id-modulo-ordered-node-ids",
            "routing_version": 1,
        }

    def _validate_or_create_manifest(self) -> None:
        manifest_path = self.data_dir / "cluster.json"
        expected = self._expected_manifest()
        if manifest_path.exists():
            try:
                current = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"cannot read cluster manifest at {manifest_path}") from exc
            if current != expected:
                raise ValueError(
                    "data directory cluster configuration differs from its manifest; "
                    "refusing to hide shards or break request_id retries"
                )
            return

        expected_nodes = set(expected["node_ids"])
        existing_nodes = {
            path.name
            for path in self.data_dir.glob("node-*")
            if path.is_dir() and (path / "vectors.sqlite3").exists()
        }
        if not existing_nodes.issubset(expected_nodes):
            raise ValueError(
                "data directory contains shard databases outside the configured node set; "
                "restore the matching topology before serving"
            )
        temporary_path = self.data_dir / f".cluster-{os.getpid()}.tmp"
        temporary_path.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary_path, manifest_path)

    def stop_node(self, node_id: str, *, graceful: bool = True) -> None:
        with self._lifecycle_lock:
            if self._closing or not self._started:
                raise RuntimeError("cluster is not active")
            self._node(node_id).stop(graceful=graceful)

    def restart_node(self, node_id: str) -> dict:
        with self._lifecycle_lock:
            if self._closing or not self._started:
                raise RuntimeError("cluster is not active")
            node = self._node(node_id)
            node.stop(graceful=True)
            return node.start()

    def _node(self, node_id: str) -> LocalNodeProcess:
        try:
            return self.nodes[node_id]
        except KeyError as exc:
            raise ValueError(f"unknown node: {node_id}") from exc

    def node_states(self) -> list[dict]:
        states = []
        for node in self.nodes.values():
            process = node.process
            states.append({
                "node_id": node.node_id,
                "url": node.url,
                "pid": process.pid if process else None,
                "running": process is not None and process.poll() is None,
                "generation": node.generation,
                "database_path": str(node.database_path),
            })
        return states


def _route_request(request_id: str, nodes: list[str]) -> str:
    digest = hashlib.blake2b(request_id.encode("utf-8"), digest_size=8).digest()
    return nodes[int.from_bytes(digest, "big") % len(nodes)]


def create_coordinator_app(cluster: LocalProcessCluster) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cluster.start()
        try:
            yield
        finally:
            cluster.close()

    app = FastAPI(
        title="AtlasDBA Local Multiprocess Shards",
        description="Single-host shard processes using HTTP RPC and per-node SQLite persistence; no replication or consensus.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.local_process_cluster = cluster

    @app.get("/health")
    async def health():
        states = []
        failed = []
        async with httpx.AsyncClient(timeout=cluster.rpc_timeout) as client:
            responses = await asyncio.gather(*[
                client.get(f"{node.url}/health") for node in cluster.nodes.values()
            ], return_exceptions=True)
        for node, response in zip(cluster.nodes.values(), responses):
            if isinstance(response, Exception) or response.status_code != 200:
                failed.append(node.node_id)
                states.append({"node_id": node.node_id, "status": "unavailable"})
            else:
                try:
                    payload = response.json()
                    if payload.get("node_id") != node.node_id or payload.get("status") != "ready":
                        raise ValueError("invalid node health payload")
                    states.append(payload)
                except (AttributeError, ValueError):
                    failed.append(node.node_id)
                    states.append({"node_id": node.node_id, "status": "unavailable"})
        result = {
            "status": "ready" if not failed else "degraded",
            "coordinator_pid": os.getpid(),
            "nodes": states,
            "failed_node_ids": failed,
        }
        if failed:
            raise HTTPException(status_code=503, detail=result)
        return result

    @app.post("/vectors/insert")
    async def insert(request: CoordinatorInsertRequest):
        import numpy as np

        vector = np.asarray(request.vector, dtype=np.float32)
        if vector.shape != (cluster.dimensions,) or not np.all(np.isfinite(vector)):
            raise HTTPException(status_code=422, detail=f"vector must contain {cluster.dimensions} finite values")
        node_id = _route_request(request.request_id, list(cluster.nodes))
        node = cluster.nodes[node_id]
        try:
            async with httpx.AsyncClient(timeout=cluster.rpc_timeout) as client:
                response = await client.post(
                    f"{node.url}/insert",
                    json={
                        "request_id": request.request_id,
                        "vector": vector.tolist(),
                        "metadata": request.metadata,
                    },
                )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=503,
                detail={"error": "shard RPC failed", "failed_node_ids": [node_id], "retry_with_same_request_id": True},
            ) from exc
        if response.status_code == 507:
            raise HTTPException(
                status_code=507,
                detail={"error": "shard capacity reached", "failed_node_ids": [node_id]},
            )
        if response.status_code >= 500:
            status_code = 503 if response.status_code == 503 else 502
            raise HTTPException(
                status_code=status_code,
                detail={"failed_node_ids": [node_id], "node_detail": response.text,
                        "retry_with_same_request_id": True},
            )
        if response.status_code >= 400:
            raise HTTPException(status_code=response.status_code, detail=response.text)
        try:
            result = response.json()
            local_id = int(result.pop("local_id"))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise HTTPException(
                status_code=503,
                detail={"error": "invalid shard response", "failed_node_ids": [node_id],
                        "retry_with_same_request_id": True},
            ) from exc
        result.update({
            "shard_id": node_id,
            "local_id": local_id,
            "vector_id": f"{node_id}:{local_id}",
            "routing_version": 1,
            "replicas": 1,
        })
        return result

    @app.post("/vectors/search")
    async def search(request: CoordinatorSearchRequest):
        import asyncio
        import numpy as np

        query = np.asarray(request.query, dtype=np.float32)
        if query.shape != (cluster.dimensions,) or not np.all(np.isfinite(query)):
            raise HTTPException(status_code=422, detail=f"query must contain {cluster.dimensions} finite values")
        started = time.monotonic()
        nodes = list(cluster.nodes.values())
        try:
            async with httpx.AsyncClient(timeout=cluster.rpc_timeout) as client:
                responses = await asyncio.gather(*[
                    client.post(
                        f"{node.url}/search",
                        json={"query": query.tolist(), "top_k": request.top_k, "ef": request.ef},
                    ) for node in nodes
                ], return_exceptions=True)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=503, detail="coordinator RPC failed") from exc
        failed = []
        merged = []
        total_vectors = 0
        for node, response in zip(nodes, responses):
            if isinstance(response, Exception) or response.status_code != 200:
                failed.append(node.node_id)
                continue
            try:
                payload = response.json()
                if payload.get("node_id") != node.node_id or not isinstance(payload.get("results"), list):
                    raise ValueError("invalid shard search payload")
                vector_count = int(payload["vector_count"])
                shard_results = []
                for result in payload["results"]:
                    local_id = int(result["local_id"])
                    distance = float(result["distance"])
                    if not math.isfinite(distance):
                        raise ValueError("non-finite shard distance")
                    shard_results.append({
                        "shard_id": node.node_id,
                        "local_id": local_id,
                        "vector_id": f"{node.node_id}:{local_id}",
                        "distance": distance,
                        "metadata": result["metadata"],
                    })
            except (AttributeError, TypeError, ValueError, KeyError):
                failed.append(node.node_id)
                continue
            total_vectors += vector_count
            merged.extend(shard_results)
        if failed:
            raise HTTPException(
                status_code=503,
                detail={"error": "incomplete shard search; partial results withheld", "failed_node_ids": failed},
            )
        merged.sort(key=lambda item: (item["distance"], item["shard_id"], item["local_id"]))
        return {
            "results": merged[:request.top_k],
            "metadata": {
                "nodes_searched": len(nodes),
                "total_vectors": total_vectors,
                "latency_ms": round((time.monotonic() - started) * 1000, 3),
                "schedule": "parallel HTTP RPC to every local shard; no partial response",
            },
        }

    return app


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", type=int, default=3)
    parser.add_argument("--dimensions", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-elements", type=int, default=10000)
    parser.add_argument("--data-dir", type=Path, default=Path(".local-cluster"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--startup-timeout", type=float, default=10.0)
    parser.add_argument("--rpc-timeout", type=float, default=2.0)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("local coordinator must bind to loopback")
    try:
        cluster = LocalProcessCluster(
            node_count=args.nodes,
            dimensions=args.dimensions,
            data_dir=args.data_dir,
            seed=args.seed,
            max_elements=args.max_elements,
            startup_timeout=args.startup_timeout,
            rpc_timeout=args.rpc_timeout,
        )
    except ValueError as exc:
        parser.error(str(exc))
    uvicorn.run(create_coordinator_app(cluster), host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
