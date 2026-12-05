"""
AtlasDBA - in-process vector-search and cluster simulator
FastAPI application with WebSocket demo metrics
"""
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
import asyncio
import json
import os
from pathlib import Path

from cluster import ClusterManager
from vector_engine import VectorSearchEngine
from raft_consensus import RaftCluster
from metrics_collector import MetricsCollector
from api_routes import router as api_router


cluster_manager: ClusterManager = None
metrics_collector: MetricsCollector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global cluster_manager, metrics_collector
    cluster_manager = ClusterManager()
    metrics_collector = MetricsCollector(cluster_manager)
    await cluster_manager.initialize()
    metrics_task = asyncio.create_task(metrics_collector.start_collection())
    yield
    metrics_task.cancel()
    await cluster_manager.shutdown()


app = FastAPI(
    title="AtlasDBA",
    description="In-process vector-search and cluster-failure simulator with a custom HNSW-style demo index.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api")


@app.websocket("/ws/metrics")
async def websocket_metrics(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            metrics = metrics_collector.get_current_metrics()
            await websocket.send_json(metrics)
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/cluster")
async def websocket_cluster(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            state = cluster_manager.get_cluster_state()
            await websocket.send_json(state)
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


@app.get("/health")
async def health():
    return {"status": "healthy", "cluster": cluster_manager.get_summary()}


# Serve the React dashboard (built static files)
STATIC_DIR = Path(__file__).parent.parent / "dashboard" / "dist"

if STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="static-assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        """Serve the React SPA for any non-API route"""
        file_path = STATIC_DIR / full_path
        if file_path.exists() and file_path.is_file():
            return FileResponse(str(file_path))
        return FileResponse(str(STATIC_DIR / "index.html"))
