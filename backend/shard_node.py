"""One durable, single-shard worker process for AtlasDBA's local prototype."""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager, contextmanager
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field
import numpy as np
import uvicorn

from vector_engine import HNSWIndex


class InsertRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    request_id: str = Field(min_length=1, max_length=128)
    vector: list[float]
    metadata: dict = Field(default_factory=dict)


class SearchRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    query: list[float]
    top_k: int = Field(default=10, ge=1, le=1000)
    ef: int = Field(default=50, ge=1, le=10000)


class PersistentShard:
    """SQLite is the source of truth; the HNSW-style graph is rebuilt on start."""

    def __init__(
        self,
        *,
        node_id: str,
        dimensions: int,
        database_path: Path,
        seed: int,
        max_elements: int,
    ) -> None:
        if dimensions < 1 or max_elements < 1:
            raise ValueError("dimensions and max_elements must be positive")
        self.node_id = node_id
        self.dimensions = dimensions
        self.database_path = Path(database_path).resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._failed: Optional[str] = None
        self._internal_to_durable: dict[int, int] = {}
        self.index = HNSWIndex(
            dim=dimensions,
            M=8,
            ef_construction=100,
            max_elements=max_elements,
            seed=seed,
        )
        self._initialize_database()
        self._load_index(max_elements)

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database_path, timeout=3.0)
        try:
            connection.execute("PRAGMA busy_timeout=3000")
            connection.execute("PRAGMA synchronous=FULL")
            yield connection
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS shard_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS vectors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL UNIQUE,
                    vector BLOB NOT NULL,
                    metadata_json TEXT NOT NULL
                )"""
            )
            for key, expected in (
                ("node_id", self.node_id),
                ("dimensions", str(self.dimensions)),
                ("schema_version", "1"),
            ):
                row = connection.execute(
                    "SELECT value FROM shard_settings WHERE key=?", (key,)
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO shard_settings(key, value) VALUES(?, ?)",
                        (key, expected),
                    )
                elif row[0] != expected:
                    raise ValueError(
                        f"database {key} is {row[0]}, configured value is {expected}"
                    )
            connection.commit()

    def _load_index(self, max_elements: int) -> None:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id, vector, metadata_json FROM vectors ORDER BY id"
            ).fetchall()
        if len(rows) > max_elements:
            raise ValueError("persisted vector count exceeds configured max_elements")
        for durable_id, vector_blob, metadata_json in rows:
            vector = np.frombuffer(vector_blob, dtype=np.float32).copy()
            if vector.shape != (self.dimensions,) or not np.all(np.isfinite(vector)):
                raise ValueError(f"invalid persisted vector at id {durable_id}")
            metadata = json.loads(metadata_json)
            internal_id = self.index.insert(vector, metadata)
            self._internal_to_durable[internal_id] = int(durable_id)

    def health(self) -> dict:
        return {
            "status": "unready" if self._failed else "ready",
            "node_id": self.node_id,
            "pid": os.getpid(),
            "dimensions": self.dimensions,
            "vectors": self.index.current_count,
            "database_path": str(self.database_path),
            "error": self._failed,
        }

    def insert(self, request_id: str, vector_values: list[float], metadata: dict) -> dict:
        vector = np.asarray(vector_values, dtype=np.float32)
        if vector.shape != (self.dimensions,):
            raise ValueError(f"expected vector with {self.dimensions} dimensions")
        if not np.all(np.isfinite(vector)):
            raise ValueError("vector values must be finite")
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be an object")
        vector_blob = vector.tobytes()
        metadata_json = json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)

        with self._lock:
            if self._failed:
                raise RuntimeError(f"node is unready: {self._failed}")
            with self._connect() as connection:
                previous = connection.execute(
                    "SELECT id, vector, metadata_json FROM vectors WHERE request_id=?",
                    (request_id,),
                ).fetchone()
                if previous is not None:
                    if previous[1] != vector_blob or previous[2] != metadata_json:
                        raise ValueError("request_id was already used with a different payload")
                    return {
                        "local_id": int(previous[0]),
                        "request_id": request_id,
                        "status": "already_inserted",
                    }
                if self.index.current_count >= self.index.max_elements:
                    raise OverflowError("node capacity reached")
                try:
                    cursor = connection.execute(
                        "INSERT INTO vectors(request_id, vector, metadata_json) VALUES(?, ?, ?)",
                        (request_id, vector_blob, metadata_json),
                    )
                    durable_id = int(cursor.lastrowid)
                    connection.commit()
                except sqlite3.Error as exc:
                    self._failed = f"SQLite write failed: {exc}"
                    raise RuntimeError(self._failed) from exc

            # Commit first. If in-memory graph insertion fails, fail closed; a restart
            # will reconstruct the graph from the committed source-of-truth row.
            try:
                internal_id = self.index.insert(vector, metadata)
                self._internal_to_durable[internal_id] = durable_id
            except Exception as exc:
                self._failed = f"graph update failed after durable commit: {exc}"
                raise RuntimeError(self._failed) from exc
            return {"local_id": durable_id, "request_id": request_id, "status": "inserted"}

    def search(self, query_values: list[float], top_k: int, ef: int) -> tuple[int, list[dict]]:
        query = np.asarray(query_values, dtype=np.float32)
        if query.shape != (self.dimensions,):
            raise ValueError(f"expected query with {self.dimensions} dimensions")
        if not np.all(np.isfinite(query)):
            raise ValueError("query values must be finite")
        with self._lock:
            if self._failed:
                raise RuntimeError(f"node is unready: {self._failed}")
            results = self.index.search(query, k=top_k, ef=ef)
            payload = [
                {
                    "local_id": self._internal_to_durable[internal_id],
                    "distance": float(distance),
                    "metadata": self.index.metadata.get(internal_id, {}),
                }
                for distance, internal_id in results
            ]
            return self.index.current_count, payload


def create_node_app(store: PersistentShard, shutdown_token: str) -> FastAPI:
    server_ref: dict[str, uvicorn.Server] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield

    app = FastAPI(title=f"AtlasDBA shard {store.node_id}", lifespan=lifespan)
    app.state.shard_store = store
    app.state.server_ref = server_ref

    @app.get("/health")
    async def health():
        status = store.health()
        if status["status"] != "ready":
            raise HTTPException(status_code=503, detail=status)
        return status

    @app.post("/insert")
    async def insert(request: InsertRequest):
        try:
            return store.insert(request.request_id, request.vector, request.metadata)
        except OverflowError as exc:
            raise HTTPException(status_code=507, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/search")
    async def search(request: SearchRequest):
        try:
            vector_count, results = store.search(request.query, request.top_k, request.ef)
            return {
                "node_id": store.node_id,
                "vector_count": vector_count,
                "results": results,
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/admin/shutdown")
    async def shutdown(x_shutdown_token: Optional[str] = Header(default=None)):
        if x_shutdown_token != shutdown_token:
            raise HTTPException(status_code=403, detail="invalid shutdown token")
        server = server_ref.get("server")
        if server is None:
            raise HTTPException(status_code=503, detail="worker server is not ready")
        server.should_exit = True
        return {"status": "shutting_down", "node_id": store.node_id}

    return app


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node-id", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--dimensions", type=int, required=True)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-elements", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("shard nodes must bind to loopback")

    try:
        store = PersistentShard(
            node_id=args.node_id,
            dimensions=args.dimensions,
            database_path=args.database,
            seed=args.seed,
            max_elements=args.max_elements,
        )
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.error(f"could not initialize shard: {exc}")
    shutdown_token = os.environ.get("ATLASDBA_NODE_SHUTDOWN_TOKEN")
    if not shutdown_token:
        parser.error("ATLASDBA_NODE_SHUTDOWN_TOKEN is required")
    app = create_node_app(store, shutdown_token)
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    app.state.server_ref["server"] = server
    server.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
