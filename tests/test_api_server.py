"""Unit tests for the WHIS API Server (app/api/server.py).

Uses stdlib only: unittest, threading, urllib, http.client.
Mocks AutonomousEngineeringEngine.run_task to avoid running real AI.
"""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from app.api.server import WHISApiServer, ServerState, TaskControl
from app.engineering.persistence import TaskPersistenceStore, TaskState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _free_port() -> int:
    """Return a free localhost port."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _request(method: str, host: str, port: int, path: str, body: bytes = b"") -> tuple[int, dict]:
    """Minimal HTTP request helper with retry for ephemeral connection aborts."""
    last_exc = None
    for attempt in range(3):
        try:
            conn = http.client.HTTPConnection(host, port, timeout=10)
            headers = {"Content-Type": "application/json"} if body else {}
            conn.request(method, path, body=body or None, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError:
                payload = {}
            return resp.status, payload
        except (ConnectionResetError, ConnectionAbortedError, ConnectionRefusedError) as exc:
            last_exc = exc
            time.sleep(0.1)
    raise last_exc


# ---------------------------------------------------------------------------
# Base: start a server on a random port for each test class
# ---------------------------------------------------------------------------

class _ServerTestCase(unittest.TestCase):
    """Start/stop a WHISApiServer with an in-memory store and mocked engine."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.port = _free_port()
        cls.host = "127.0.0.1"
        cls.store = TaskPersistenceStore(":memory:")

        # Mock engine factory — run_task immediately completes
        mock_engine = MagicMock()
        mock_engine.run_task.side_effect = cls._mock_run_task
        cls._mock_engine = mock_engine

        def _engine_factory():
            return mock_engine

        cls.server = WHISApiServer(
            host=cls.host,
            port=cls.port,
            store=cls.store,
            engine_factory=_engine_factory,
        )
        cls.server.start()
        # Give the server a moment to bind
        time.sleep(0.3)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.stop()

    @staticmethod
    def _mock_run_task(
        task_id,
        objective,
        confirmed=False,
        status_callback=None,
        cancel_event=None,
        approval_event=None,
        approved_plan_hash=None,
        selected_model_id=None,
    ):
        """Simulate a fast-completing task (called from the engine thread)."""
        if status_callback:
            status_callback("Mock engine: starting")
        # We can't easily call store from here without a reference, but the
        # engine would normally do it.  For the mock we return a result dict.
        time.sleep(0.05)
        if status_callback:
            status_callback("Mock engine: done")
        return {
            "task_id": task_id,
            "objective": objective,
            "success": True,
            "state": TaskState.COMPLETED.value,
            "subtasks_executed": 0,
            "errors": [],
            "elapsed_seconds": 0.05,
            "workspace": "/tmp",
        }

    def _get(self, path: str):
        return _request("GET", self.host, self.port, path)

    def _post(self, path: str, payload: dict = None):
        body = json.dumps(payload or {}).encode()
        return _request("POST", self.host, self.port, path, body)


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------

class TestServerInstantiation(unittest.TestCase):
    """WHISApiServer can be instantiated without starting."""

    def test_instantiate(self) -> None:
        srv = WHISApiServer(host="127.0.0.1", port=_free_port())
        self.assertIsInstance(srv, WHISApiServer)
        self.assertIsNone(srv._httpd)

    def test_base_url(self) -> None:
        srv = WHISApiServer(host="127.0.0.1", port=12345)
        self.assertEqual(srv.base_url, "http://127.0.0.1:12345")

    def test_start_and_stop(self) -> None:
        port = _free_port()
        srv = WHISApiServer(host="127.0.0.1", port=port, store=TaskPersistenceStore(":memory:"))
        srv.start()
        time.sleep(0.2)
        status, body = _request("GET", "127.0.0.1", port, "/api/health")
        self.assertEqual(status, 200)
        srv.stop()


class TestHealthEndpoint(_ServerTestCase):
    """GET /api/health returns expected JSON."""

    def test_health_ok(self) -> None:
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(body.get("status"), "ok")
        self.assertIn("version", body)

    def test_model_catalog_contains_actual_registry_models(self) -> None:
        status, body = self._get("/api/models")
        self.assertEqual(status, 200)
        models = body.get("models", [])
        ids = {model["id"] for model in models}
        self.assertIn("lfm2.5-230m", ids)
        self.assertIn("lfm2.5-350m", ids)
        self.assertIn("qwen3-0.6b", ids)
        self.assertTrue(all("input_modalities" in model for model in models))

    def test_manual_chat_rejects_unknown_model(self) -> None:
        status, body = self._post(
            "/api/chat",
            {"prompt": "Hello", "mode": "manual", "model_id": "unknown-model"},
        )
        self.assertEqual(status, 404)
        self.assertIn("Unknown model", body.get("error", ""))

    def test_manual_chat_requires_model_id(self) -> None:
        status, body = self._post("/api/chat", {"prompt": "Hello", "mode": "manual"})
        self.assertEqual(status, 400)

    def test_tool_catalog_endpoint_exposes_registry_metadata(self) -> None:
        status, body = self._get("/api/tools")
        self.assertEqual(status, 200)
        tools = body.get("tools", [])
        names = {tool["name"] for tool in tools}
        self.assertIn("read_file", names)
        self.assertIn("copy_file", names)
        self.assertTrue(all("input_schema" in tool for tool in tools))

    def test_screen_capture_requires_confirmation(self) -> None:
        status, body = self._post("/api/vision/screen", {})
        self.assertEqual(status, 200)
        self.assertTrue(body.get("requires_confirmation"))

    def test_ocr_endpoint_requires_image_path(self) -> None:
        status, body = self._post("/api/vision/ocr", {})
        self.assertEqual(status, 400)

    def test_confirmed_safe_tool_execution_through_api(self) -> None:
        status, body = self._post("/api/tools/get_current_time/execute", {})
        self.assertEqual(status, 200)
        self.assertTrue(body.get("success"))

    def test_confirmed_file_tool_is_blocked_through_api(self) -> None:
        status, body = self._post(
            "/api/tools/write_file/execute",
            {"path": "blocked.txt", "content": "blocked", "confirmed": True},
        )
        self.assertEqual(status, 200)
        self.assertFalse(body.get("success"))
        self.assertTrue(body.get("requires_confirmation"))

    def test_server_generated_tool_approval_is_argument_bound(self) -> None:
        status, body = self._post(
            "/api/tools/write_file/approve",
            {"arguments": {"path": "approved.txt", "content": "approved"}},
        )
        self.assertEqual(status, 200)
        self.assertIn("approval_token", body)

        wrong_args_status, wrong_args = self._post(
            "/api/tools/write_file/execute",
            {
                "approval_token": body["approval_token"],
                "path": "wrong.txt",
                "content": "wrong",
            },
        )
        self.assertEqual(wrong_args_status, 200)
        self.assertTrue(wrong_args.get("requires_confirmation"))


class TestTaskCreation(_ServerTestCase):
    """POST /api/tasks creates a task and returns task_id."""

    def test_submit_task_returns_task_id(self) -> None:
        status, body = self._post("/api/tasks", {"objective": "Write a hello world script"})
        self.assertEqual(status, 200)
        self.assertIn("task_id", body)
        self.assertEqual(body.get("state"), TaskState.CREATED.value)

    def test_missing_objective_returns_400(self) -> None:
        status, body = self._post("/api/tasks", {})
        self.assertEqual(status, 400)

    def test_empty_objective_returns_400(self) -> None:
        status, body = self._post("/api/tasks", {"objective": "   "})
        self.assertEqual(status, 400)

    def test_task_stored_in_db(self) -> None:
        status, body = self._post("/api/tasks", {"objective": "Test storage"})
        self.assertEqual(status, 200)
        task_id = body["task_id"]
        time.sleep(0.1)
        task = self.store.get_task(task_id)
        self.assertIsNotNone(task)
        self.assertEqual(task["objective"], "Test storage")


class TestGetTask(_ServerTestCase):
    """GET /api/tasks/{id} returns the task."""

    def setUp(self) -> None:
        _, body = self._post("/api/tasks", {"objective": "Get task test"})
        self.task_id = body["task_id"]
        time.sleep(0.1)

    def test_get_existing_task(self) -> None:
        status, body = self._get(f"/api/tasks/{self.task_id}")
        self.assertEqual(status, 200)
        self.assertEqual(body["task_id"], self.task_id)
        self.assertEqual(body["objective"], "Get task test")

    def test_get_nonexistent_task_returns_404(self) -> None:
        status, body = self._get("/api/tasks/nonexistent-task-id")
        self.assertEqual(status, 404)


class TestListTasks(_ServerTestCase):
    """GET /api/tasks returns a list."""

    def test_list_tasks_is_list(self) -> None:
        # Create at least one task first
        self._post("/api/tasks", {"objective": "List tasks test"})
        time.sleep(0.1)
        status, body = self._get("/api/tasks")
        self.assertEqual(status, 200)
        self.assertIsInstance(body, list)
        self.assertGreater(len(body), 0)

    def test_list_task_has_expected_fields(self) -> None:
        self._post("/api/tasks", {"objective": "Field check task"})
        time.sleep(0.1)
        status, body = self._get("/api/tasks")
        self.assertEqual(status, 200)
        item = body[0]
        for field in ("task_id", "objective", "state", "created_at"):
            self.assertIn(field, item)


class TestCancelNonExistentTask(_ServerTestCase):
    """POST /api/tasks/{id}/cancel on a non-existent task returns 404."""

    def test_cancel_unknown_task_404(self) -> None:
        status, body = self._post("/api/tasks/does-not-exist/cancel")
        self.assertEqual(status, 404)


class TestTaskActions(_ServerTestCase):
    """Control actions: approve, cancel, pause, resume."""

    def _make_task(self) -> str:
        _, body = self._post("/api/tasks", {"objective": "Action test task"})
        time.sleep(0.1)
        return body["task_id"]

    def test_cancel_existing_task(self) -> None:
        task_id = self._make_task()
        status, body = self._post(f"/api/tasks/{task_id}/cancel")
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))

    def test_pause_existing_task(self) -> None:
        task_id = self._make_task()
        status, body = self._post(f"/api/tasks/{task_id}/pause")
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))

    def test_resume_existing_task(self) -> None:
        task_id = self._make_task()
        status, body = self._post(f"/api/tasks/{task_id}/resume")
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))

    def test_approve_existing_task(self) -> None:
        task_id = self._make_task()
        status, body = self._post(f"/api/tasks/{task_id}/approve")
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))


class TestVoiceSpeak(_ServerTestCase):
    """POST /api/voice/speak returns {"ok": true} even when AudioManager is unavailable."""

    def test_speak_returns_ok(self) -> None:
        with patch("app.audio.AudioManager") as mock_audio:
            mock_audio.return_value.speak = MagicMock()
            status, body = self._post("/api/voice/speak", {"text": "Hello WHIS"})
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))

    def test_speak_missing_text_returns_400(self) -> None:
        status, body = self._post("/api/voice/speak", {})
        self.assertEqual(status, 400)

    def test_speak_graceful_when_audio_unavailable(self) -> None:
        """Should always return ok=True — audio runs in background thread."""
        with patch("app.audio.AudioManager") as mock_audio:
            mock_audio.side_effect = RuntimeError("Audio device not found")
            status, body = self._post("/api/voice/speak", {"text": "Test graceful degradation"})
        self.assertEqual(status, 200)
        self.assertTrue(body.get("ok"))


class TestSSEEndpoint(_ServerTestCase):
    """GET /api/tasks/{id}/events returns valid SSE response."""

    def _sse_headers(self, task_id: str) -> tuple:
        """Open an SSE connection, read the response headers, then close the socket.
        
        Returns (status_code, content_type, cors_header, raw_decoded).
        Uses HTTP/1.0 raw socket so the server closes after sending.
        """
        import socket as _socket
        s = _socket.create_connection((self.host, self.port), timeout=5)
        request = (
            f"GET /api/tasks/{task_id}/events HTTP/1.0\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Accept: text/event-stream\r\n"
            "\r\n"
        )
        s.sendall(request.encode())
        raw = b""
        s.settimeout(1)
        try:
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                raw += chunk
                if len(raw) > 32768:
                    break
        except Exception:
            pass
        finally:
            try:
                s.close()
            except Exception:
                pass

        decoded = raw.decode("utf-8", errors="replace")
        lines = decoded.split("\r\n")
        status_line = lines[0] if lines else ""
        status_code = int(status_line.split(" ")[1]) if " " in status_line else 0
        content_type = ""
        cors = ""
        for line in lines[1:]:
            lower = line.lower()
            if lower.startswith("content-type:"):
                content_type = line.split(":", 1)[1].strip()
            elif lower.startswith("access-control-allow-origin:"):
                cors = line.split(":", 1)[1].strip()
        return status_code, content_type, cors, decoded

    def test_events_content_type(self) -> None:
        _, create_body = self._post("/api/tasks", {"objective": "SSE test task"})
        task_id = create_body["task_id"]
        time.sleep(0.3)  # Let task settle

        status_code, content_type, cors, decoded = self._sse_headers(task_id)
        self.assertEqual(status_code, 200)
        self.assertIn("text/event-stream", content_type)

    def test_events_nonexistent_task_404(self) -> None:
        status, body = self._get("/api/tasks/fake-task-xyz/events")
        self.assertEqual(status, 404)

    def test_events_cors_header_present(self) -> None:
        _, create_body = self._post("/api/tasks", {"objective": "CORS SSE test"})
        task_id = create_body["task_id"]
        time.sleep(0.3)

        status_code, content_type, cors, decoded = self._sse_headers(task_id)
        self.assertEqual(cors, "*")


class TestCORSHeaders(_ServerTestCase):
    """CORS headers are present on all responses."""

    def test_get_has_cors(self) -> None:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=5)
        conn.request("GET", "/api/health")
        resp = conn.getresponse()
        cors = resp.getheader("Access-Control-Allow-Origin")
        resp.read()
        conn.close()
        self.assertEqual(cors, "*")

    def test_options_preflight(self) -> None:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=5)
        conn.request("OPTIONS", "/api/tasks")
        resp = conn.getresponse()
        cors = resp.getheader("Access-Control-Allow-Origin")
        resp.read()
        conn.close()
        self.assertEqual(cors, "*")


class TestTaskControl(unittest.TestCase):
    """Unit tests for TaskControl helper class."""

    def test_cancel_event_not_set_by_default(self) -> None:
        ctrl = TaskControl()
        self.assertFalse(ctrl.cancel_event.is_set())

    def test_pause_event_not_set_by_default(self) -> None:
        ctrl = TaskControl()
        self.assertFalse(ctrl.pause_event.is_set())

    def test_add_and_remove_subscriber(self) -> None:
        ctrl = TaskControl()
        q = ctrl.add_subscriber()
        self.assertIn(q, ctrl.event_queues)
        ctrl.remove_subscriber(q)
        self.assertNotIn(q, ctrl.event_queues)

    def test_push_event_to_subscribers(self) -> None:
        ctrl = TaskControl()
        q = ctrl.add_subscriber()
        ctrl.push_event({"type": "TEST", "value": 42})
        event = q.get(timeout=1)
        self.assertEqual(event["type"], "TEST")
        self.assertEqual(event["value"], 42)


class TestServerState(unittest.TestCase):
    """Unit tests for ServerState."""

    def test_get_control_creates_on_first_call(self) -> None:
        ss = ServerState(store=TaskPersistenceStore(":memory:"))
        ctrl = ss.get_control("task-abc")
        self.assertIsInstance(ctrl, TaskControl)

    def test_get_control_returns_same_instance(self) -> None:
        ss = ServerState(store=TaskPersistenceStore(":memory:"))
        c1 = ss.get_control("task-xyz")
        c2 = ss.get_control("task-xyz")
        self.assertIs(c1, c2)


if __name__ == "__main__":
    unittest.main()
