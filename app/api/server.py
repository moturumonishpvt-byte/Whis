"""WHIS HTTP API Server — Python stdlib only (http.server, threading, queue, json, uuid).

Listens on http://127.0.0.1:7878 by default (override via WHIS_API_PORT env var).

Endpoints:
  GET  /api/health
  POST /api/tasks
  GET  /api/tasks
  GET  /api/tasks/{task_id}
  GET  /api/tasks/{task_id}/events   (SSE)
  POST /api/tasks/{task_id}/approve
  POST /api/tasks/{task_id}/cancel
  POST /api/tasks/{task_id}/pause
  POST /api/tasks/{task_id}/resume
  POST /api/voice/transcribe
  POST /api/voice/speak
"""

from __future__ import annotations

import json
import logging
import os
import queue
import signal
import threading
import time
import uuid
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
from typing import Any, Callable, Dict, List, Optional

from app.engineering.persistence import TaskPersistenceStore, TaskState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Terminal states — SSE streams close when task enters one of these.
# ---------------------------------------------------------------------------
TERMINAL_STATES = {
    TaskState.COMPLETED.value,
    TaskState.FAILED.value,
    TaskState.CANCELLED.value,
}

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = int(os.environ.get("WHIS_API_PORT", "7878"))
MAX_REQUEST_BYTES = 2 * 1024 * 1024


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP server so long-lived SSE connections do not block other requests."""
    daemon_threads = True


# ---------------------------------------------------------------------------
# Per-task control state
# ---------------------------------------------------------------------------
class TaskControl:
    """Thread-safe flags and synchronisation primitives for one running task."""

    def __init__(self) -> None:
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()  # set means "pause requested"
        self.approval_event = threading.Event()  # set means "approval granted"
        self.approved_plan_hash: Optional[str] = None
        self.approved_tool_tokens: Dict[str, Dict[str, str]] = {}
        self.event_queues: List[queue.Queue] = []  # SSE subscriber queues
        self._lock = threading.Lock()

    def add_subscriber(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._lock:
            self.event_queues.append(q)
        return q

    def remove_subscriber(self, q: queue.Queue) -> None:
        with self._lock:
            try:
                self.event_queues.remove(q)
            except ValueError:
                pass

    def push_event(self, data: Dict[str, Any]) -> None:
        with self._lock:
            for q in self.event_queues:
                q.put(data)


# ---------------------------------------------------------------------------
# Central server state (shared across request handler instances)
# ---------------------------------------------------------------------------
class ServerState:
    """Singleton-ish holder for shared server resources."""

    def __init__(
        self,
        store: TaskPersistenceStore,
        engine_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.store = store
        self.engine_factory = engine_factory  # returns AutonomousEngineeringEngine
        self._engine: Optional[Any] = None
        self._engine_lock = threading.Lock()
        self.controls: Dict[str, TaskControl] = {}
        self._controls_lock = threading.Lock()
        self.worker_threads: set[threading.Thread] = set()
        self._workers_lock = threading.Lock()

    def get_engine(self, workspace: Optional[str] = None) -> Any:
        """Return (or lazily create) the shared engine instance."""
        if self.engine_factory:
            return self.engine_factory()
        with self._engine_lock:
            if self._engine is None:
                # Deferred import so tests can patch it easily
                from app.engineering.engine import AutonomousEngineeringEngine  # noqa

                self._engine = AutonomousEngineeringEngine(
                    workspace_root=workspace or os.getcwd(),
                    store=self.store,
                )
            return self._engine

    def get_control(self, task_id: str) -> TaskControl:
        with self._controls_lock:
            if task_id not in self.controls:
                self.controls[task_id] = TaskControl()
            return self.controls[task_id]

    def push_task_event(self, task_id: str, data: Dict[str, Any]) -> None:
        with self._controls_lock:
            ctrl = self.controls.get(task_id)
        if ctrl:
            ctrl.push_event(data)


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

def _cors_headers() -> Dict[str, str]:
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": "Content-Type",
    }


class WHISRequestHandler(BaseHTTPRequestHandler):
    """Minimal HTTP request router for the WHIS API."""

    # Set by WHISApiServer before serving
    server_state: ServerState = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # Logging — silence noisy per-request log lines in tests
    # ------------------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D102
        logger.debug("HTTP %s", fmt % args)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _send_json(self, code: int, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        for k, v in _cors_headers().items():
            self.send_header(k, v)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            self._send_json(400, {"error": "Invalid Content-Length"})
            return None
        if length == 0:
            return {}
        if length > MAX_REQUEST_BYTES:
            self._send_json(413, {"error": f"Request body exceeds {MAX_REQUEST_BYTES} bytes"})
            return None
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def _task_id_from_path(self, parts: List[str]) -> Optional[str]:
        """Extract task_id from path like ['', 'api', 'tasks', '<id>', ...]."""
        if len(parts) >= 4 and parts[1] == "api" and parts[2] == "tasks":
            return parts[3] if parts[3] else None
        return None

    # ------------------------------------------------------------------
    # OPTIONS (CORS pre-flight)
    # ------------------------------------------------------------------
    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        for k, v in _cors_headers().items():
            self.send_header(k, v)
        self.end_headers()

    # ------------------------------------------------------------------
    # GET dispatcher
    # ------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0].rstrip("/")
        parts = path.split("/")  # ['', 'api', ...]

        if path == "/api/health":
            self._handle_health()
        elif path == "/api/models":
            self._handle_models()
        elif path == "/api/tools":
            self._handle_tools()
        elif path == "/api/tasks":
            self._handle_list_tasks()
        elif len(parts) == 4 and parts[1] == "api" and parts[2] == "tasks":
            self._handle_get_task(parts[3])
        elif (
            len(parts) == 5
            and parts[1] == "api"
            and parts[2] == "tasks"
            and parts[4] == "events"
        ):
            self._handle_task_events(parts[3])
        else:
            self._send_json(404, {"error": "Not found"})

    # ------------------------------------------------------------------
    # POST dispatcher
    # ------------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0].rstrip("/")
        parts = path.split("/")

        if path == "/api/tasks":
            self._handle_create_task()
        elif path == "/api/chat":
            self._handle_chat()
        elif len(parts) == 5 and parts[1] == "api" and parts[2] == "tools" and parts[4] == "approve":
            self._handle_tool_approval(parts[3])
        elif len(parts) == 5 and parts[1] == "api" and parts[2] == "tools" and parts[4] == "execute":
            self._handle_tool_execute(parts[3])
        elif len(parts) == 5 and parts[1] == "api" and parts[2] == "tasks":
            task_id = parts[3]
            action = parts[4]
            if action == "approve":
                self._handle_task_action(task_id, "approve")
            elif action == "cancel":
                self._handle_task_action(task_id, "cancel")
            elif action == "pause":
                self._handle_task_action(task_id, "pause")
            elif action == "resume":
                self._handle_task_action(task_id, "resume")
            else:
                self._send_json(404, {"error": "Not found"})
        elif path == "/api/voice/transcribe":
            self._handle_voice_transcribe()
        elif path == "/api/voice/speak":
            self._handle_voice_speak()
        elif path == "/api/vision/screen":
            self._handle_vision_screen()
        elif path == "/api/vision/ocr":
            self._handle_vision_ocr()
        elif path == "/api/vision/understand":
            self._handle_vision_understand()
        else:
            self._send_json(404, {"error": "Not found"})

    # ==================================================================
    # Endpoint implementations
    # ==================================================================

    def _handle_models(self) -> None:
        try:
            from app.ai.model_manager import ModelRegistry
            registry = ModelRegistry()
            catalog = registry.model_catalog()
            try:
                from app.ai.server_adapter import ModelManagerServerAdapter
                adapter = ModelManagerServerAdapter.get_instance()
                for item in catalog:
                    server_role = {
                        "lfm2.5-230m": "lfm230m",
                        "lfm2.5-350m": "lfm350m",
                        "qwen3-0.6b": "qwen06b",
                        "qwen3.5-4b": "assistant",
                        "lfm2.5-thinking-1.2b": "agentic",
                        "qwen3-coder-30b": "coding",
                        "qwen3-vl-4b": "vision",
                        "glm-ocr": "ocr",
                        "qwen3-embedding-4b": "embeddings",
                    }.get(item["id"])
                    item["currently_loaded"] = bool(server_role and adapter.is_running(server_role))
                    item["server_healthy"] = bool(
                        server_role
                        and adapter.status(server_role).get("is_ready", False)
                    )
            except Exception:
                for item in catalog:
                    item["currently_loaded"] = False
                    item["server_healthy"] = False
            self._send_json(200, {"models": catalog, "mode": "auto"})
        except Exception as exc:
            self._send_json(500, {"error": f"Model catalog unavailable: {exc}"})

    def _handle_chat(self) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": "Invalid JSON body"})
            return
        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            self._send_json(400, {"error": "'prompt' is required"})
            return
        mode = str(body.get("mode", "auto")).strip().lower()
        selected_model = str(body.get("model_id", "")).strip()
        if mode not in {"auto", "manual"}:
            self._send_json(400, {"error": "mode must be 'auto' or 'manual'"})
            return

        try:
            from app.ai.model_manager import ModelRegistry
            registry = ModelRegistry()
            if mode == "manual":
                if not selected_model:
                    self._send_json(400, {"error": "'model_id' is required in manual mode"})
                    return
                if selected_model not in registry:
                    self._send_json(404, {"error": f"Unknown model '{selected_model}'"})
                    return
                model = registry.get(selected_model)
                resolved = registry.resolve_model_path(selected_model)
                if not model.enabled or not resolved.is_file():
                    self._send_json(
                        409,
                        {"error": f"Selected model '{selected_model}' is unavailable", "model_id": selected_model},
                    )
                    return

            from app.ui.facade import WHISApplication
            application = WHISApplication()
            if mode == "manual":
                from app.ai.router import RoutingPolicy
                try:
                    local_response = application.router.engine.generate(
                        prompt=prompt,
                        model_id=selected_model,
                        use_server=application.settings.use_server,
                    )
                except Exception as exc:
                    self._send_json(
                        502,
                        {
                            "success": False,
                            "error": f"Selected model '{selected_model}' failed: {exc}",
                            "model_id": selected_model,
                            "fallback_used": False,
                        },
                    )
                    return
                actual_model = local_response.model_id
                self._send_json(
                    200,
                    {
                        "text": local_response.text,
                        "success": True,
                        "mode": "manual",
                        "model_id": actual_model,
                        "requested_model_id": selected_model,
                        "fallback_used": False,
                        "backend": "local",
                    },
                )
                return
            else:
                response = application.chat(prompt)
                actual_model = response.model_id
                if getattr(response, "success", True):
                    self._send_json(
                        200,
                        {
                            "text": response.text,
                            "success": response.success,
                            "mode": "auto",
                            "model_id": actual_model,
                            "backend": response.backend,
                        },
                    )
                    return
                self._send_json(
                    502,
                    {
                        "success": False,
                        "error": "Automatic chat inference failed",
                        "model_id": actual_model,
                    },
                )
        except Exception as exc:
            self._send_json(
                502,
                {
                    "success": False,
                    "error": f"Inference failed: {type(exc).__name__}: {exc}",
                    "model_id": selected_model or None,
                },
            )

    def _handle_tools(self) -> None:
        try:
            from app.tools import create_default_registry
            registry = create_default_registry(workspace_root=os.getcwd())
            self._send_json(200, {"tools": registry.list_tools()})
        except Exception as exc:
            self._send_json(500, {"error": f"Tool registry unavailable: {exc}"})

    def _handle_tool_approval(self, tool_name: str) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": "Invalid JSON body"})
            return
        arguments = body.get("arguments")
        if not isinstance(arguments, dict):
            self._send_json(400, {"error": "'arguments' must be a JSON object"})
            return
        import secrets
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        canonical = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        argument_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        ctrl = self.server_state.get_control(f"tool-{token_hash[:12]}")
        ctrl.approved_tool_tokens[tool_name] = {
            "token": token_hash,
            "arguments": argument_hash,
        }
        self._send_json(200, {
            "approval_token": token,
            "tool_name": tool_name,
            "arguments": arguments,
        })

    def _handle_tool_execute(self, tool_name: str) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": "Invalid JSON body"})
            return
        approval_token = body.pop("approval_token", None)
        body.pop("confirmed", None)
        confirmed = False
        if approval_token:
            token_hash = hashlib.sha256(str(approval_token).encode("utf-8")).hexdigest()
            canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            argument_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            for ctrl in self.server_state.controls.values():
                approved = getattr(ctrl, "approved_tool_tokens", {}).get(tool_name)
                if approved and approved.get("token") == token_hash and approved.get("arguments") == argument_hash:
                    confirmed = True
                    ctrl.approved_tool_tokens.pop(tool_name, None)
                    break
        try:
            from app.tools import create_default_registry
            registry = create_default_registry(workspace_root=os.getcwd())
            result = registry.execute(tool_name, confirmed=confirmed, **body)
            self._send_json(
                200,
                {
                    "success": result.success,
                    "tool_name": result.tool_name,
                    "output": result.output,
                    "error": result.error,
                    "requires_confirmation": result.requires_confirmation,
                },
            )
        except Exception as exc:
            self._send_json(500, {"success": False, "error": str(exc)})

    def _handle_health(self) -> None:
        resources = {}
        try:
            import psutil
            mem = psutil.virtual_memory()
            disk = psutil.disk_usage(os.getcwd())
            resources = {
                "cpu_percent": psutil.cpu_percent(interval=None),
                "ram_percent": mem.percent,
                "ram_available_gb": round(mem.available / (1024**3), 2),
                "disk_percent": disk.percent,
            }
        except Exception:
            pass
        self._send_json(200, {
            "status": "ok",
            "version": "1.0.0",
            "resources": resources,
        })

    # ------------------------------------------------------------------
    def _handle_list_tasks(self) -> None:
        state = self.server_state
        conn = state.store._get_connection()
        try:
            rows = conn.execute(
                "SELECT task_id, objective, state, created_at FROM engineering_tasks ORDER BY created_at DESC"
            ).fetchall()
            tasks = [dict(r) for r in rows]
        finally:
            if str(state.store.db_path) != ":memory:":
                conn.close()
        self._send_json(200, tasks)

    # ------------------------------------------------------------------
    def _handle_get_task(self, task_id: str) -> None:
        task = self.server_state.store.get_task(task_id)
        if task is None:
            self._send_json(404, {"error": "Task not found"})
            return
        task["events"] = self.server_state.store.list_task_events(task_id)
        self._send_json(200, task)

    # ------------------------------------------------------------------
    def _handle_create_task(self) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": "Invalid JSON body"})
            return
        objective = body.get("objective", "").strip()
        if not objective:
            self._send_json(400, {"error": "'objective' is required"})
            return
        workspace = body.get("workspace") or os.getcwd()
        mode = str(body.get("mode", "auto")).strip().lower()
        selected_model = str(body.get("model_id", "")).strip()
        if mode not in {"auto", "manual"}:
            self._send_json(400, {"error": "mode must be 'auto' or 'manual'"})
            return
        if mode == "manual":
            if not selected_model:
                self._send_json(400, {"error": "'model_id' is required in manual mode"})
                return
            try:
                from app.ai.model_manager import ModelRegistry
                registry = ModelRegistry()
                if selected_model not in registry:
                    self._send_json(404, {"error": f"Unknown model '{selected_model}'"})
                    return
                model = registry.get(selected_model)
                resolved = registry.resolve_model_path(selected_model)
                if not model.enabled or not resolved.is_file():
                    self._send_json(
                        409,
                        {"error": f"Selected model '{selected_model}' is unavailable"},
                    )
                    return
            except Exception as exc:
                self._send_json(500, {"error": f"Model validation failed: {exc}"})
                return

        task_id = str(uuid.uuid4())
        state = self.server_state
        ctrl = state.get_control(task_id)

        # Create a placeholder record immediately
        state.store.create_task(task_id, objective, str(workspace))

        # Launch the engine in a daemon thread
        def _run() -> None:
            try:
                engine = state.get_engine(workspace)

                def _status_cb(msg: str) -> None:
                    event_data = {
                        "type": "STATUS",
                        "message": msg,
                        "task_id": task_id,
                        "timestamp": time.time(),
                    }
                    state.push_task_event(task_id, event_data)

                if ctrl.cancel_event.is_set():
                    state.store.update_task_state(task_id, TaskState.CANCELLED)
                    state.push_task_event(
                        task_id,
                        {"type": "CANCELLED", "task_id": task_id, "timestamp": time.time()},
                    )
                    return

                result = engine.run_task(
                    task_id,
                    objective,
                    confirmed=False,
                    status_callback=_status_cb,
                    cancel_event=ctrl.cancel_event,
                    approval_event=ctrl.approval_event,
                    approved_plan_hash=ctrl.approved_plan_hash,
                    selected_model_id=selected_model if mode == "manual" else None,
                )
                if ctrl.cancel_event.is_set():
                    state.store.update_task_state(task_id, TaskState.CANCELLED)
                    state.push_task_event(
                        task_id,
                        {"type": "CANCELLED", "task_id": task_id, "timestamp": time.time()},
                    )
                    return

                state.push_task_event(
                    task_id,
                    {"type": "DONE", "task_id": task_id, "result": result, "timestamp": time.time()},
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Task %s failed with exception", task_id)
                state.store.update_task_state(task_id, TaskState.FAILED, error=str(exc))
                state.push_task_event(
                    task_id,
                    {"type": "ERROR", "task_id": task_id, "error": str(exc), "timestamp": time.time()},
                )

        t = threading.Thread(target=_run, daemon=True, name=f"task-{task_id[:8]}")
        with state._workers_lock:
            state.worker_threads.add(t)
        t.start()

        self._send_json(200, {"task_id": task_id, "state": TaskState.CREATED.value})

    # ------------------------------------------------------------------
    def _handle_task_action(self, task_id: str, action: str) -> None:
        task = self.server_state.store.get_task(task_id)
        if task is None:
            self._send_json(404, {"error": "Task not found"})
            return

        ctrl = self.server_state.get_control(task_id)
        state = self.server_state

        if action == "approve":
            body = self._read_json_body() or {}
            plan_hash = body.get("plan_hash")
            if ctrl.approved_plan_hash and plan_hash != ctrl.approved_plan_hash:
                self._send_json(400, {"ok": False, "error": "Approval does not match the persisted plan."})
                return
            ctrl.approved_plan_hash = plan_hash
            ctrl.approval_event.set()
            state.store.update_task_state(task_id, TaskState.EXECUTING)
            state.push_task_event(
                task_id,
                {"type": "APPROVED", "task_id": task_id, "timestamp": time.time()},
            )
            self._send_json(200, {"ok": True, "action": "approve"})
        elif action == "cancel":
            ctrl.cancel_event.set()
            state.store.update_task_state(task_id, TaskState.CANCELLED)
            state.push_task_event(
                task_id,
                {"type": "CANCELLED", "task_id": task_id, "timestamp": time.time()},
            )
            self._send_json(200, {"ok": True, "action": "cancel"})
        elif action == "pause":
            ctrl.pause_event.set()
            state.store.update_task_state(task_id, TaskState.PAUSED)
            state.push_task_event(
                task_id,
                {"type": "PAUSED", "task_id": task_id, "timestamp": time.time()},
            )
            self._send_json(200, {"ok": True, "action": "pause"})
        elif action == "resume":
            ctrl.pause_event.clear()
            state.push_task_event(
                task_id,
                {"type": "RESUMED", "task_id": task_id, "timestamp": time.time()},
            )
            self._send_json(200, {"ok": True, "action": "resume"})
        else:
            self._send_json(400, {"error": f"Unknown action: {action}"})

    # ------------------------------------------------------------------
    def _handle_task_events(self, task_id: str) -> None:
        """SSE stream: send historical events then push live ones."""
        task = self.server_state.store.get_task(task_id)
        if task is None:
            self._send_json(404, {"error": "Task not found"})
            return

        ctrl = self.server_state.get_control(task_id)
        q = ctrl.add_subscriber()

        try:
            self.send_response(200)
            for k, v in _cors_headers().items():
                self.send_header(k, v)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            def _write_event(data: Dict[str, Any]) -> bool:
                try:
                    payload = f"data: {json.dumps(data)}\n\n"
                    self.wfile.write(payload.encode())
                    self.wfile.flush()
                    return True
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return False

            # Send historical events
            existing = self.server_state.store.list_task_events(task_id)
            for ev in existing:
                if not _write_event(ev):
                    return

            # Determine if already terminal
            current_task = self.server_state.store.get_task(task_id)
            if current_task and current_task.get("state") in TERMINAL_STATES:
                return

            # Stream live events
            while True:
                try:
                    event = q.get(timeout=15.0)
                except queue.Empty:
                    # Send heartbeat keep-alive comment
                    try:
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    continue

                if not _write_event(event):
                    return

                # Check terminal state
                event_type = event.get("type", "")
                if event_type in {"DONE", "ERROR", "CANCELLED"}:
                    return

                # Also check the DB state
                refreshed = self.server_state.store.get_task(task_id)
                if refreshed and refreshed.get("state") in TERMINAL_STATES:
                    return
        finally:
            ctrl.remove_subscriber(q)

    # ------------------------------------------------------------------
    def _handle_voice_transcribe(self) -> None:
        try:
            from app.audio import AudioManager  # noqa

            audio = AudioManager()
            result = audio.listen_once()
            transcript = getattr(result, "text", "") or ""
            self._send_json(200, {"transcript": transcript})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Voice transcribe unavailable: %s", exc)
            self._send_json(200, {"transcript": "", "error": str(exc)})

    # ------------------------------------------------------------------
    def _handle_voice_speak(self) -> None:
        body = self._read_json_body()
        text = (body or {}).get("text", "")
        if not text:
            self._send_json(400, {"error": "'text' is required"})
            return

        def _speak() -> None:
            try:
                from app.audio import AudioManager  # noqa

                audio = AudioManager()
                audio.speak(text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Voice speak unavailable: %s", exc)

        threading.Thread(target=_speak, daemon=True).start()
        self._send_json(200, {"ok": True})

    def _handle_vision_screen(self) -> None:
        body = self._read_json_body() or {}
        if body.get("confirmed") is not True:
            self._send_json(200, {
                "requires_confirmation": True,
                "error": "Screen capture requires explicit confirmation.",
            })
            return
        try:
            from app.vision import VisionEngine
            output_path = body.get("output_path")
            result = VisionEngine().capture_screen(output_path=output_path)
            self._send_json(200, {
                "success": result.success,
                "image_path": result.image_path,
                "width": result.width,
                "height": result.height,
                "error": result.error,
            })
        except Exception as exc:
            self._send_json(500, {"success": False, "error": str(exc)})

    def _handle_vision_ocr(self) -> None:
        body = self._read_json_body() or {}
        image_path = str(body.get("image_path", "")).strip()
        if not image_path:
            self._send_json(400, {"success": False, "error": "'image_path' is required"})
            return
        try:
            from app.vision import VisionEngine
            result = VisionEngine().extract_text(
                image_path=image_path,
                engine=str(body.get("engine", "auto")),
                use_server=bool(body.get("use_server", False)),
            )
            self._send_json(200, {
                "success": result.success,
                "text": result.text,
                "model_id": result.model_id,
                "image_path": result.image_path,
                "elapsed_seconds": result.elapsed_seconds,
                "is_experimental": result.is_experimental,
                "error": result.error,
            })
        except Exception as exc:
            self._send_json(500, {"success": False, "error": str(exc)})

    def _handle_vision_understand(self) -> None:
        body = self._read_json_body() or {}
        image_path = str(body.get("image_path", "")).strip()
        prompt = str(body.get("prompt", "Describe this image.")).strip()
        if not image_path:
            self._send_json(400, {"success": False, "error": "'image_path' is required"})
            return
        try:
            from app.vision import VisionEngine
            result = VisionEngine().understand_image(
                image_path=image_path,
                prompt=prompt,
                use_server=bool(body.get("use_server", False)),
            )
            self._send_json(200, {
                "success": result.success,
                "text": result.text,
                "model_id": result.model_id,
                "image_path": result.image_path,
                "elapsed_seconds": result.elapsed_seconds,
                "error": result.error,
            })
        except Exception as exc:
            self._send_json(500, {"success": False, "error": str(exc)})


# ---------------------------------------------------------------------------
# Server class
# ---------------------------------------------------------------------------

class WHISApiServer:
    """Manageable wrapper around HTTPServer for testability."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        store: Optional[TaskPersistenceStore] = None,
        engine_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self._store = store or TaskPersistenceStore()
        self._state = ServerState(store=self._store, engine_factory=engine_factory)
        self._httpd: Optional[HTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the HTTP server in a background daemon thread."""
        if self._httpd is not None:
            return  # already running

        # Build a handler class with the shared state injected
        state = self._state

        class _Handler(WHISRequestHandler):
            server_state = state

        self._httpd = ThreadedHTTPServer((self.host, self.port), _Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            daemon=True,
            name="whis-api-server",
        )
        self._thread.start()
        logger.info("WHIS API server started on http://%s:%d", self.host, self.port)

    def stop(self) -> None:
        """Shut down the HTTP server."""
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None
        with self._state._workers_lock:
            worker_threads = list(self._state.worker_threads)
        for worker in worker_threads:
            if worker.is_alive():
                worker.join(timeout=5)
        with self._state._workers_lock:
            self._state.worker_threads = {
                worker for worker in worker_threads
                if worker.is_alive()
            }
        logger.info("WHIS API server stopped.")

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Start and block until SIGINT/SIGTERM."""
    server = WHISApiServer(host=host, port=port)
    server.start()

    stop_event = threading.Event()

    def _shutdown(signum: int, frame: Any) -> None:  # noqa: ARG001
        logger.info("Received signal %d — shutting down.", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _shutdown)
    try:
        signal.signal(signal.SIGTERM, _shutdown)
    except (OSError, AttributeError):
        pass  # Windows may not support SIGTERM directly

    print(f"WHIS API server running on http://{host}:{port}  (Ctrl-C to stop)")
    stop_event.wait()
    server.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_server()
