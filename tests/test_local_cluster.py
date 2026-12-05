import asyncio
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest import mock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from local_cluster import LocalProcessCluster, create_coordinator_app, _route_request


class LocalProcessClusterTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="atlasdba-local-cluster-")
        self.addCleanup(self.temporary.cleanup)
        self.cluster = LocalProcessCluster(
            node_count=2,
            dimensions=4,
            data_dir=Path(self.temporary.name) / "data",
            seed=27,
            max_elements=64,
            startup_timeout=8.0,
            rpc_timeout=1.0,
        )
        self.addCleanup(self.cluster.close)
        self.app = create_coordinator_app(self.cluster)

    def request(self, method, path, *, app=None, **kwargs):
        async def send():
            transport = httpx.ASGITransport(app=app or self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://coordinator") as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(send())

    def tearDown(self):
        self.cluster.close()
        self.assertTrue(
            all(node.process is None or node.process.poll() is not None for node in self.cluster.nodes.values()),
            "test leaked a shard worker process",
        )

    def test_rpc_sharding_search_idempotence_and_process_restart_recovery(self):
        self.cluster.start()
        health = self.request("GET", "/health")
        self.assertEqual(health.status_code, 200, health.text)
        states = health.json()["nodes"]
        self.assertEqual(len(states), 2)
        self.assertEqual(len({state["pid"] for state in states}), 2)
        self.assertNotIn(os.getpid(), {state["pid"] for state in states})

        request_ids = {}
        for node_id in self.cluster.nodes:
            request_id = next(
                f"vector-{counter}"
                for counter in range(10000)
                if _route_request(f"vector-{counter}", list(self.cluster.nodes)) == node_id
                and f"vector-{counter}" not in request_ids
            )
            request_ids[node_id] = request_id
        vectors = {
            list(self.cluster.nodes)[0]: [1.0, 0.0, 0.0, 0.0],
            list(self.cluster.nodes)[1]: [0.0, 1.0, 0.0, 0.0],
        }
        inserts = {}
        for node_id, request_id in request_ids.items():
            response = self.request(
                "POST",
                "/vectors/insert",
                json={
                    "request_id": request_id,
                    "vector": vectors[node_id],
                    "metadata": {"origin": "process-integration-test", "node": node_id},
                },
            )
            self.assertEqual(response.status_code, 200, response.text)
            inserts[node_id] = response.json()
            self.assertEqual(inserts[node_id]["shard_id"], node_id)
            self.assertEqual(inserts[node_id]["local_id"], 1)
            self.assertEqual(inserts[node_id]["vector_id"], f"{node_id}:1")
            self.assertEqual(inserts[node_id]["replicas"], 1)
        self.assertEqual(len({result["vector_id"] for result in inserts.values()}), 2)

        duplicate = self.request(
            "POST",
            "/vectors/insert",
            json={
                "request_id": request_ids[list(self.cluster.nodes)[0]],
                "vector": vectors[list(self.cluster.nodes)[0]],
                "metadata": {"origin": "process-integration-test", "node": list(self.cluster.nodes)[0]},
            },
        )
        self.assertEqual(duplicate.status_code, 200, duplicate.text)
        self.assertEqual(duplicate.json()["status"], "already_inserted")
        self.assertEqual(duplicate.json()["local_id"], inserts[list(self.cluster.nodes)[0]]["local_id"])
        self.assertEqual(duplicate.json()["vector_id"], inserts[list(self.cluster.nodes)[0]]["vector_id"])
        conflict = self.request(
            "POST",
            "/vectors/insert",
            json={
                "request_id": request_ids[list(self.cluster.nodes)[0]],
                "vector": vectors[list(self.cluster.nodes)[1]],
                "metadata": {"origin": "different-payload"},
            },
        )
        self.assertEqual(conflict.status_code, 422)

        search = self.request(
            "POST", "/vectors/search", json={"query": vectors[list(self.cluster.nodes)[0]], "top_k": 10, "ef": 32}
        )
        self.assertEqual(search.status_code, 200, search.text)
        results = search.json()["results"]
        self.assertEqual({result["shard_id"] for result in results}, set(self.cluster.nodes))
        self.assertEqual(search.json()["metadata"]["nodes_searched"], 2)
        self.assertEqual(search.json()["metadata"]["total_vectors"], 2)

        recovered_node = list(self.cluster.nodes)[0]
        old_generation = self.cluster.nodes[recovered_node].generation
        restarted = self.cluster.restart_node(recovered_node)
        self.assertEqual(restarted["vectors"], 1)
        self.assertEqual(self.cluster.nodes[recovered_node].generation, old_generation + 1)
        restart_search = self.request(
            "POST", "/vectors/search", json={"query": vectors[recovered_node], "top_k": 5, "ef": 32}
        )
        self.assertEqual(restart_search.status_code, 200, restart_search.text)
        durable_match = next(
            result for result in restart_search.json()["results"]
            if result["shard_id"] == recovered_node
            and result["local_id"] == inserts[recovered_node]["local_id"]
        )
        self.assertEqual(durable_match["vector_id"], inserts[recovered_node]["vector_id"])
        self.assertEqual(durable_match["metadata"]["node"], recovered_node)
        retried = self.request(
            "POST",
            "/vectors/insert",
            json={
                "request_id": request_ids[recovered_node],
                "vector": vectors[recovered_node],
                "metadata": {"origin": "process-integration-test", "node": recovered_node},
            },
        )
        self.assertEqual(retried.status_code, 200, retried.text)
        self.assertEqual(retried.json()["status"], "already_inserted")
        self.assertEqual(retried.json()["vector_id"], inserts[recovered_node]["vector_id"])

        failed_node = list(self.cluster.nodes)[1]
        self.cluster.stop_node(failed_node, graceful=False)
        degraded = self.request("GET", "/health")
        self.assertEqual(degraded.status_code, 503)
        self.assertEqual(degraded.json()["detail"]["failed_node_ids"], [failed_node])
        incomplete = self.request(
            "POST", "/vectors/search", json={"query": vectors[recovered_node], "top_k": 10, "ef": 32}
        )
        self.assertEqual(incomplete.status_code, 503)
        self.assertEqual(incomplete.json()["detail"]["failed_node_ids"], [failed_node])
        self.assertNotIn("results", incomplete.json()["detail"])

        recovered = self.cluster.restart_node(failed_node)
        self.assertEqual(recovered["vectors"], 1)
        healthy = self.request("GET", "/health")
        self.assertEqual(healthy.status_code, 200, healthy.text)
        crash_recovery_search = self.request(
            "POST", "/vectors/search", json={"query": vectors[failed_node], "top_k": 5, "ef": 32}
        )
        self.assertEqual(crash_recovery_search.status_code, 200, crash_recovery_search.text)
        self.assertTrue(any(
            result["shard_id"] == failed_node
            and result["local_id"] == inserts[failed_node]["local_id"]
            and result["vector_id"] == inserts[failed_node]["vector_id"]
            and result["metadata"]["node"] == failed_node
            for result in crash_recovery_search.json()["results"]
        ))

    def test_worker_retries_a_loopback_port_bind_race(self):
        node = next(iter(self.cluster.nodes.values()))
        claimed_port = node.port
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
            blocker.bind(("127.0.0.1", claimed_port))
            self.cluster.start()
        self.assertNotEqual(node.port, claimed_port)
        self.assertEqual(node.wait_ready()["node_id"], node.node_id)

    def test_readiness_timeout_reaps_worker(self):
        timed_cluster = LocalProcessCluster(
            node_count=1,
            dimensions=4,
            data_dir=Path(self.temporary.name) / "timeout-data",
            seed=9,
            max_elements=8,
            startup_timeout=8.0,
            rpc_timeout=0.2,
        )
        with self.assertRaises(TimeoutError):
            self.addCleanup(timed_cluster.close)
            with mock.patch.object(
                timed_cluster.nodes["node-0"],
                "wait_ready",
                side_effect=TimeoutError("injected readiness timeout"),
            ):
                timed_cluster.start()
        self.assertTrue(
            all(node.process is None or node.process.poll() is not None for node in timed_cluster.nodes.values())
        )

    def test_failed_worker_restart_reaps_new_process(self):
        self.cluster.start()
        node = next(iter(self.cluster.nodes.values()))
        node.stop(graceful=True)
        with self.assertRaises(TimeoutError):
            with mock.patch.object(node, "wait_ready", side_effect=TimeoutError("injected readiness timeout")):
                self.cluster.restart_node(node.node_id)
        self.assertIsNotNone(node.process.poll())

    def test_coordinator_lifespan_owns_worker_cleanup(self):
        async def exercise():
            async with self.app.router.lifespan_context(self.app):
                transport = httpx.ASGITransport(app=self.app)
                async with httpx.AsyncClient(transport=transport, base_url="http://coordinator") as client:
                    response = await client.get("/health")
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(len(response.json()["nodes"]), 2)

        asyncio.run(exercise())
        self.assertTrue(all(node.process.poll() is not None for node in self.cluster.nodes.values()))

    def test_persisted_topology_is_pinned_and_data_directory_is_exclusive(self):
        data_dir = Path(self.temporary.name) / "pinned-data"
        first = LocalProcessCluster(
            node_count=2, dimensions=4, data_dir=data_dir,
            startup_timeout=8.0, rpc_timeout=1.0,
        )
        self.addCleanup(first.close)
        first.start()

        concurrent = LocalProcessCluster(
            node_count=2, dimensions=4, data_dir=data_dir,
            startup_timeout=8.0, rpc_timeout=1.0,
        )
        with self.assertRaisesRegex(RuntimeError, "already in use"):
            concurrent.start()
        concurrent.close()

        first.close()
        changed_topology = LocalProcessCluster(
            node_count=1, dimensions=4, data_dir=data_dir,
            startup_timeout=8.0, rpc_timeout=1.0,
        )
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            changed_topology.start()
        changed_topology.close()

    def test_lifecycle_lock_serializes_restart_before_close(self):
        self.cluster.start()
        node = next(iter(self.cluster.nodes.values()))
        original_start = node.start
        restart_entered = threading.Event()
        allow_restart_to_finish = threading.Event()
        failures = []

        def blocked_start():
            restart_entered.set()
            if not allow_restart_to_finish.wait(timeout=8.0):
                raise TimeoutError("test did not release the restart gate")
            return original_start()

        node.start = blocked_start

        def restart():
            try:
                self.cluster.restart_node(node.node_id)
            except Exception as exc:
                failures.append(exc)

        def close():
            try:
                self.cluster.close()
            except Exception as exc:
                failures.append(exc)

        restart_thread = threading.Thread(target=restart)
        close_thread = threading.Thread(target=close)
        restart_thread.start()
        self.assertTrue(restart_entered.wait(timeout=5.0))
        close_thread.start()
        allow_restart_to_finish.set()
        restart_thread.join(timeout=10.0)
        close_thread.join(timeout=10.0)
        self.assertFalse(restart_thread.is_alive())
        self.assertFalse(close_thread.is_alive())
        self.assertEqual(failures, [])
        self.assertTrue(
            all(worker.process is None or worker.process.poll() is not None for worker in self.cluster.nodes.values())
        )

    def test_capacity_status_is_not_mapped_to_retryable_service_unavailable(self):
        small_cluster = LocalProcessCluster(
            node_count=1,
            dimensions=4,
            data_dir=Path(self.temporary.name) / "capacity-data",
            seed=7,
            max_elements=1,
            startup_timeout=8.0,
            rpc_timeout=1.0,
        )
        self.addCleanup(small_cluster.close)
        small_cluster.start()
        small_app = create_coordinator_app(small_cluster)
        first = self.request(
            "POST", "/vectors/insert", app=small_app,
            json={"request_id": "capacity-first", "vector": [1, 0, 0, 0]},
        )
        self.assertEqual(first.status_code, 200, first.text)
        second = self.request(
            "POST", "/vectors/insert", app=small_app,
            json={"request_id": "capacity-second", "vector": [0, 1, 0, 0]},
        )
        self.assertEqual(second.status_code, 507, second.text)


if __name__ == "__main__":
    unittest.main()
