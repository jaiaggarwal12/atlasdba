"""Deterministic local demo: durable write, search, worker crash, recovery."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_cluster import LocalProcessCluster, _route_request, create_coordinator_app


async def run_demo() -> None:
    with tempfile.TemporaryDirectory(prefix="atlasdba-demo-") as temporary:
        cluster = LocalProcessCluster(
            node_count=2,
            dimensions=4,
            data_dir=Path(temporary) / "data",
            seed=2026,
            max_elements=32,
            startup_timeout=8.0,
            rpc_timeout=1.0,
        )
        try:
            cluster.start()
            app = create_coordinator_app(cluster)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://coordinator") as client:
                print("READY workers=2")
                request_id = next(
                    f"demo-request-{counter}"
                    for counter in range(1000)
                    if _route_request(f"demo-request-{counter}", list(cluster.nodes)) == "node-0"
                )
                vector = [1.0, 0.0, 0.0, 0.0]
                write = await client.post(
                    "/vectors/insert",
                    json={"request_id": request_id, "vector": vector, "metadata": {"demo": True}},
                )
                write.raise_for_status()
                identity = write.json()["vector_id"]
                if identity != "node-0:1":
                    raise AssertionError(f"unexpected vector identity: {identity}")
                print(f"WRITE vector_id={identity}")

                search = await client.post("/vectors/search", json={"query": vector, "top_k": 5, "ef": 32})
                search.raise_for_status()
                if not any(result["vector_id"] == identity for result in search.json()["results"]):
                    raise AssertionError("the inserted vector was not returned by search")
                print("SEARCH found=true")

                cluster.stop_node("node-0", graceful=False)
                failed = await client.post("/vectors/search", json={"query": vector, "top_k": 5, "ef": 32})
                if failed.status_code != 503 or "results" in failed.json().get("detail", {}):
                    raise AssertionError(f"expected fail-closed HTTP 503, got {failed.status_code}: {failed.text}")
                print("FAILURE http=503 partial_results=false")

                recovered = cluster.restart_node("node-0")
                if recovered["vectors"] != 1:
                    raise AssertionError(f"expected one recovered vector, got {recovered['vectors']}")
                after_restart = await client.post(
                    "/vectors/search", json={"query": vector, "top_k": 5, "ef": 32}
                )
                after_restart.raise_for_status()
                same_identity = any(
                    result["vector_id"] == identity for result in after_restart.json()["results"]
                )
                if not same_identity:
                    raise AssertionError("restart did not recover the same durable vector ID")
                print(f"RECOVERY same_vector_id={str(same_identity).lower()}")
        finally:
            cluster.close()
            running = [
                node.node_id for node in cluster.nodes.values()
                if node.process is not None and node.process.poll() is None
            ]
            if running:
                raise RuntimeError(f"worker processes remain after cleanup: {running}")
        print("CLEANUP workers_running=0")


def main() -> None:
    asyncio.run(run_demo())


if __name__ == "__main__":
    main()
