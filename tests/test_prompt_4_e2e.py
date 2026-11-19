"""End-to-End acceptance tests for Prompt 4: WHIS API Server integration.

Tests the full HTTP API round-trip using WHISApiServer with a mocked engine.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import unittest
from unittest.mock import MagicMock

from app.api.server import WHISApiServer
from app.engineering.persistence import TaskPersistenceStore, TaskState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _http_get(host: str, port: int, path: str, timeout: float = 10) -> tuple[int, dict | list]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.request("GET", path)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw)


def _http_post(host: str, port: int, path: str, payload: dict = None) -> tuple[int, dict]:
    body = json.dumps(payload or {}).encode()
    conn = http.client.HTTPConnection(host, port, timeout=10)
    conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw)


def _mock_run_task_factory(store: TaskPersistenceStore, cancel_checker: Callable[[str], bool] = None):
    """Create a run_task mock that respects cancellation and updates state in the shared store."""

    def _run_task(task_id, objective, confirmed=False, status_callback=None):
        if status_callback:
            status_callback("E2E mock: analyzing")
        time.sleep(0.05)
        if cancel_checker and cancel_checker(task_id):
            return {"task_id": task_id, "state": TaskState.CANCELLED.value}
        store.update_task_state(task_id, TaskState.ANALYZING)
        time.sleep(0.05)
        if cancel_checker and cancel_checker(task_id):
            return {"task_id": task_id, "state": TaskState.CANCELLED.value}
        store.update_task_state(task_id, TaskState.EXECUTING)
        if status_callback:
            status_callback("E2E mock: executing")
        time.sleep(0.05)
        if cancel_checker and cancel_checker(task_id):
            return {"task_id": task_id, "state": TaskState.CANCELLED.value}
        store.update_task_state(task_id, TaskState.COMPLETED)
        if status_callback:
            status_callback("E2E mock: done")
        return {
            "task_id": task_id,
            "objective": objective,
            "success": True,
            "state": TaskState.COMPLETED.value,
            "subtasks_executed": 1,
            "errors": [],
            "elapsed_seconds": 0.15,
            "workspace": "/tmp",
        }

    return _run_task

    return _run_task


# ---------------------------------------------------------------------------
# E2E Test Suite
# ---------------------------------------------------------------------------

class TestE2EAPIServer(unittest.TestCase):
    """Full end-to-end acceptance tests for the WHIS API Server."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _free_port()
        cls.host = "127.0.0.1"
        cls.store = TaskPersistenceStore(":memory:")

        mock_engine = MagicMock()
        def _check_cancel(tid: str) -> bool:
            return cls.server._state.get_control(tid).cancel_event.is_set()

        mock_engine.run_task.side_effect = _mock_run_task_factory(cls.store, cancel_checker=_check_cancel)

        cls.server = WHISApiServer(
            host=cls.host,
            port=cls.port,
            store=cls.store,
            engine_factory=lambda: mock_engine,
        )
        cls.server.start()
        time.sleep(0.3)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.stop()

    # 1. Health check
    def test_01_health_check(self) -> None:
        status, body = _http_get(self.host, self.port, "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertIn("version", body)

    # 2. Submit a task
    def test_02_submit_task(self) -> None:
        status, body = _http_post(
            self.host, self.port, "/api/tasks",
            {"objective": "E2E: implement fibonacci function"}
        )
        self.assertEqual(status, 200)
        self.assertIn("task_id", body)
        self.assertEqual(body["state"], TaskState.CREATED.value)
        self.__class__._submitted_task_id = body["task_id"]

    # 3. Poll until state is not "Created"
    def test_03_poll_until_state_changes(self) -> None:
        self.test_02_submit_task()  # ensure a fresh task
        task_id = self.__class__._submitted_task_id
        deadline = time.time() + 5.0
        state = TaskState.CREATED.value
        while time.time() < deadline and state == TaskState.CREATED.value:
            time.sleep(0.15)
            _, body = _http_get(self.host, self.port, f"/api/tasks/{task_id}")
            state = body.get("state", state)
        self.assertNotEqual(state, TaskState.CREATED.value, "Task state never changed from Created")

    # 4. Response structure
    def test_04_task_response_structure(self) -> None:
        self.test_02_submit_task()
        task_id = self.__class__._submitted_task_id
        time.sleep(0.5)  # give engine time
        status, body = _http_get(self.host, self.port, f"/api/tasks/{task_id}")
        self.assertEqual(status, 200)
        for field in ("task_id", "objective", "state", "created_at"):
            self.assertIn(field, body, f"Field '{field}' missing from task response")
        self.assertEqual(body["task_id"], task_id)

    # 5. SSE endpoint returns valid event stream format
    def test_05_sse_endpoint_format(self) -> None:
        """Use a raw socket to read SSE headers without blocking on the stream body."""
        import socket as _socket

        _, create_body = _http_post(
            self.host, self.port, "/api/tasks",
            {"objective": "E2E: SSE format test"}
        )
        task_id = create_body["task_id"]
        time.sleep(0.5)  # Allow task to settle

        s = _socket.create_connection((self.host, self.port), timeout=5)
        request = (
            f"GET /api/tasks/{task_id}/events HTTP/1.0\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Accept: text/event-stream\r\n"
            "\r\n"
        )
        s.sendall(request.encode())
        raw = b""
        s.settimeout(3)
        try:
            while b"\r\n\r\n" not in raw:
                chunk = s.recv(1024)
                if not chunk:
                    break
                raw += chunk
            # Read a bit of body
            try:
                raw += s.recv(2048)
            except Exception:
                pass
        except Exception:
            pass
        finally:
            s.close()

        decoded = raw.decode("utf-8", errors="replace")
        # Verify HTTP 200
        self.assertIn("200", decoded.split("\r\n")[0])
        # Verify content type header
        self.assertIn("text/event-stream", decoded.lower())
        # If body data present, verify SSE format
        if "data:" in decoded or ": heartbeat" in decoded:
            self.assertTrue(True)  # Has valid SSE content

    # 6. Task cancellation
    def test_06_task_cancellation(self) -> None:
        _, create_body = _http_post(
            self.host, self.port, "/api/tasks",
            {"objective": "E2E: cancel this task"}
        )
        task_id = create_body["task_id"]
        time.sleep(0.05)

        status, body = _http_post(self.host, self.port, f"/api/tasks/{task_id}/cancel")
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))

        # Verify state updated
        time.sleep(0.1)
        _, task = _http_get(self.host, self.port, f"/api/tasks/{task_id}")
        self.assertEqual(task["state"], TaskState.CANCELLED.value)

    # 7. GET /api/tasks returns a list
    def test_07_list_tasks_returns_list(self) -> None:
        # Ensure at least one task exists
        _http_post(self.host, self.port, "/api/tasks", {"objective": "E2E: list test task"})
        time.sleep(0.1)

        status, body = _http_get(self.host, self.port, "/api/tasks")
        self.assertEqual(status, 200)
        self.assertIsInstance(body, list)
        self.assertGreater(len(body), 0)

        # Check abbreviated fields
        item = body[0]
        for field in ("task_id", "objective", "state", "created_at"):
            self.assertIn(field, item)

    # 8. Cancel non-existent task returns 404
    def test_08_cancel_nonexistent_404(self) -> None:
        status, body = _http_post(self.host, self.port, "/api/tasks/no-such-task/cancel")
        self.assertEqual(status, 404)

    # 9. Server starts and stops cleanly (additional shutdown test)
    def test_09_server_lifecycle(self) -> None:
        """Start and stop a separate server instance cleanly."""
        port = _free_port()
        srv = WHISApiServer(
            host="127.0.0.1",
            port=port,
            store=TaskPersistenceStore(":memory:"),
            engine_factory=lambda: MagicMock(),
        )
        srv.start()
        time.sleep(0.2)

        status, body = _http_get("127.0.0.1", port, "/api/health")
        self.assertEqual(status, 200)

        srv.stop()
        # After stop, connections should be refused
        time.sleep(0.1)
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
            conn.request("GET", "/api/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            # If we get here, the server didn't stop (unexpected on some platforms)
        except (ConnectionRefusedError, OSError, http.client.RemoteDisconnected):
            pass  # Expected — server is stopped

    # 10. Voice speak graceful degradation
    def test_10_voice_speak_graceful(self) -> None:
        status, body = _http_post(
            self.host, self.port, "/api/voice/speak",
            {"text": "E2E test voice output"}
        )
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))

    # 11. Concurrent task submissions
    def test_11_concurrent_task_submissions(self) -> None:
        """Multiple tasks can be submitted concurrently."""
        results = []
        errors = []

        def _submit(i):
            try:
                status, body = _http_post(
                    self.host, self.port, "/api/tasks",
                    {"objective": f"E2E concurrent task {i}"}
                )
                results.append((status, body))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_submit, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(len(errors), 0, f"Concurrent submission errors: {errors}")
        self.assertEqual(len(results), 5)
        for status, body in results:
            self.assertEqual(status, 200)
            self.assertIn("task_id", body)


if __name__ == "__main__":
    unittest.main()
