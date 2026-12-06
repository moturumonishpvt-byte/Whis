"""Server process manager for local llama.cpp model servers."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from typing import Dict, List, Optional
import json
import urllib.request
import urllib.error
from dataclasses import replace
import threading

import psutil

from core.model_manager.exceptions import (
    PortConflictError,
    ServerExecutableNotFoundError,
    ServerStartupError,
    ServerTimeoutError,
)
from core.model_manager.health_check import check_server_health, is_port_in_use, wait_until_ready
from core.model_manager.registry import ModelEntry, RuntimeSettings

logger = logging.getLogger(__name__)


@dataclass
class ServerProcessInfo:
    """Information tracking a running llama.cpp server instance."""
    model_id: str
    pid: int
    process: Optional[subprocess.Popen]
    host: str
    port: int
    endpoint: str
    command: List[str]
    start_time: float = field(default_factory=time.time)
    owned: bool = False

    def is_alive(self) -> bool:
        """Check if subprocess is still running."""
        if self.process is not None:
            return self.process.poll() is None
        try:
            return psutil.pid_exists(self.pid)
        except Exception:
            return False


class ServerManager:
    """Manages subprocess lifecycles for llama-server instances."""

    def __init__(
        self,
        executable_path: Optional[str | Path] = None,
        project_root: Optional[Path] = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self._executable_path = self._discover_executable(executable_path)
        # Track processes started ONLY by this manager
        self._running_servers: Dict[str, ServerProcessInfo] = {}
        self._start_lock = threading.RLock()
        self._failed_ports: set[int] = set()
        self._actual_endpoints: Dict[str, str] = {}

    def _discover_executable(self, explicit_path: Optional[str | Path] = None) -> Path:
        """Locate llama-server.exe safely without guessing invalid paths."""
        if explicit_path:
            p = Path(explicit_path).resolve()
            if p.is_file():
                return p

        # Check candidate locations:
        candidates = [
            # 1. Project local runtime folder (if populated)
            self.project_root / "runtime" / "llama.cpp" / "llama-server.exe",
            # 2. PATH via shutil.which
            Path(shutil.which("llama-server.exe") or "") if shutil.which("llama-server.exe") else None,
            # 3. Known WinGet source package directory
            Path(r"C:\Users\motur\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"),
        ]

        for cand in candidates:
            if cand and cand.is_file():
                # Avoid 0-byte placeholders
                try:
                    if cand.stat().st_size > 0:
                        return cand.resolve()
                except OSError:
                    continue

        # If not found yet, fallback to PATH resolution or raise error
        which_path = shutil.which("llama-server") or shutil.which("llama-server.exe")
        if which_path:
            p = Path(which_path).resolve()
            if p.is_file() and p.stat().st_size > 0:
                return p

        raise ServerExecutableNotFoundError(
            "llama-server executable not found or is 0 bytes. Ensure llama.cpp build is installed."
        )

    def get_executable_path(self) -> Path:
        return self._executable_path

    def build_command(
        self,
        entry: ModelEntry,
        runtime: RuntimeSettings,
    ) -> List[str]:
        """Construct safe subprocess argument list according to hardware and model constraints."""
        threads = entry.threads if entry.threads is not None else runtime.threads
        ctx_size = entry.context_size if entry.context_size is not None else runtime.default_context

        cmd: List[str] = [
            str(self._executable_path),
            "--model", str(entry.path),
            "--host", runtime.host,
            "--port", str(entry.port),
            "-ngl", str(runtime.gpu_layers),  # CPU-only: -ngl 0
            "--threads", str(threads),
            "--ctx-size", str(ctx_size),
        ]

        # Multimodal projector (vision / ocr)
        if entry.projector:
            cmd.extend(["--mmproj", str(entry.projector)])

        # Dedicated flags
        if entry.is_embedding:
            cmd.append("--embeddings")

        if entry.is_reranker:
            cmd.append("--reranking")

        # Any model-specific extra arguments
        if entry.extra_args:
            cmd.extend(entry.extra_args)

        return cmd

    def determine_api_endpoint(self, entry: ModelEntry, host: str, port: int) -> str:
        """Return the appropriate primary API endpoint for the model role."""
        base_url = f"http://{host}:{port}"
        if entry.is_embedding:
            return f"{base_url}/v1/embeddings"
        if entry.is_reranker:
            return f"{base_url}/v1/rerank"
        # Standard chat, vision, ocr, coding, agentic
        return f"{base_url}/v1/chat/completions"

    def _find_listener_pid(self, host: str, port: int) -> Optional[int]:
        """Find the PID listening on a loopback port without modifying the process."""
        try:
            for connection in psutil.net_connections(kind="tcp"):
                if connection.status != psutil.CONN_LISTEN:
                    continue
                address = connection.laddr
                if address and int(address.port) == port:
                    if address.ip not in {"127.0.0.1", "0.0.0.0", "::", host}:
                        continue
                    return connection.pid
        except (psutil.AccessDenied, OSError):
            pass
        return None

    def _health_is_ok(self, host: str, port: int, timeout: float = 1.0) -> bool:
        try:
            from core.model_manager.health_check import check_server_health
            ready, _, _ = check_server_health(host, port, "/health", timeout=timeout)
            return ready
        except Exception:
            return False

    def _verify_external_model(
        self,
        entry: ModelEntry,
        host: str,
        port: int,
    ) -> Optional[ServerProcessInfo]:
        """Reuse a healthy external llama-server only after identity verification."""
        pid = self._find_listener_pid(host, port)
        if pid is None or not self._health_is_ok(host, port):
            return None
        try:
            process = psutil.Process(pid)
            executable = Path(process.exe()).resolve()
            command = process.cmdline()
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            return None

        exe_name = executable.name.lower()
        if "llama" not in exe_name or "server" not in exe_name:
            return None

        command_text = " ".join(command).lower()
        if "--model" not in command_text:
            return None

        try:
            model_index = command.index("--model")
            running_model = Path(command[model_index + 1]).resolve()
        except (ValueError, IndexError):
            return None

        requested_model = entry.path.resolve()
        if running_model != requested_model:
            return None

        endpoint = self.determine_api_endpoint(entry, host, port)
        info = ServerProcessInfo(
            model_id=entry.id,
            pid=pid,
            process=None,
            host=host,
            port=port,
            endpoint=endpoint,
            command=command,
            owned=False,
        )
        self._running_servers[entry.id] = info
        logger.info(
            "Reusing verified external llama-server for '%s' (PID %d, port %d).",
            entry.id,
            pid,
            port,
        )
        return info

    def discover_external_server(
        self,
        entry: ModelEntry,
        host: str = "127.0.0.1",
    ) -> Optional[ServerProcessInfo]:
        """Discover and verify an external llama-server on the configured port."""
        return self._verify_external_model(entry, host, entry.port)

    def find_available_port(self, preferred_port: int, host: str = "127.0.0.1") -> Optional[int]:
        """Find an unused loopback port near a configured port."""
        for candidate in range(preferred_port + 1, preferred_port + 21):
            if not is_port_in_use(candidate, host):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    probe.settimeout(0.2)
                    if probe.connect_ex((host, candidate)) != 0:
                        return candidate
        return None

    def is_server_running(self, model_id: str) -> bool:
        """Check if server for model_id is running and tracked by this manager."""
        if model_id in self._running_servers:
            info = self._running_servers[model_id]
            if info.is_alive():
                if info.process is None:
                    ready, _, _ = check_server_health(info.host, info.port, "/health", timeout=1.0)
                    if not ready:
                        del self._running_servers[model_id]
                        return False
                return True
            # Subprocess died unexpectedly; clean up tracking
            logger.warning(
                "Tracked server for '%s' (PID %d) terminated unexpectedly.",
                model_id,
                info.pid,
            )
            del self._running_servers[model_id]
        return False

    def get_server_info(self, model_id: str) -> Optional[ServerProcessInfo]:
        """Return tracking info if running."""
        if self.is_server_running(model_id):
            return self._running_servers[model_id]
        return None

    def start_server(
        self,
        entry: ModelEntry,
        runtime: RuntimeSettings,
        startup_timeout: float = 45.0,
    ) -> ServerProcessInfo:
        """Start a llama-server subprocess safely for the specified model."""
        with self._start_lock:
            # 1. If already running under our management, return existing info
            if self.is_server_running(entry.id):
                logger.info("Model '%s' server already running on port %d.", entry.id, entry.port)
                return self._running_servers[entry.id]

            # 2. Reuse a verified matching external server
            external = self.discover_external_server(entry, runtime.host)
            if external is not None:
                return external

            # 3. Check if port is occupied
            if is_port_in_use(entry.port, runtime.host):
                original_port = entry.port
                alternative = self.find_available_port(entry.port, runtime.host)
                if alternative is not None:
                    entry = replace(entry, port=alternative)
                    logger.warning(
                        "Port %d for model '%s' was mismatched or occupied; "
                        "registering alternative port %d.",
                        original_port,
                        entry.id,
                        alternative,
                    )
                else:
                    raise PortConflictError(
                        f"Port {entry.port} for model '{entry.id}' is occupied by an "
                        "unverified or mismatched process and no alternative port is available."
                    )

        # 3. Build command arguments
        cmd = self.build_command(entry, runtime)
        logger.info(
            "Launching llama-server for '%s': port=%d, threads=%d, ngl=%d, cmd=%s",
            entry.id,
            entry.port,
            entry.threads or runtime.threads,
            runtime.gpu_layers,
            " ".join(cmd),
        )

        # 4. Launch subprocess
        try:
            # Using safe list args, bound to 127.0.0.1, redirected stderr/stdout to pipe or null
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except Exception as e:
            logger.error("Failed to execute subprocess for '%s': %s", entry.id, e)
            raise ServerStartupError(f"Subprocess spawn failed for '{entry.id}': {e}") from e

        endpoint = self.determine_api_endpoint(entry, runtime.host, entry.port)
        info = ServerProcessInfo(
            model_id=entry.id,
            pid=process.pid,
            process=process,
            host=runtime.host,
            port=entry.port,
            endpoint=endpoint,
            command=cmd,
            owned=True,
        )

        # 5. Wait for server readiness
        def check_alive() -> bool:
            return process.poll() is None

        ready = wait_until_ready(
            host=runtime.host,
            port=entry.port,
            endpoint="/health",
            timeout=startup_timeout,
            poll_interval=0.5,
            process_check_cb=check_alive,
        )

        if not ready:
            # Determine why it failed
            poll_code = process.poll()
            stderr_out = ""
            if poll_code is not None:
                # Process died prematurely
                try:
                    _, errs = process.communicate(timeout=1.0)
                    stderr_out = errs
                except Exception:
                    pass
                msg = f"Server for '{entry.id}' exited prematurely with code {poll_code}. Stderr: {stderr_out.strip()}"
                logger.error(msg)
                raise ServerStartupError(msg)
            else:
                # Timed out waiting for /health
                logger.warning(
                    "Health check timed out after %.1fs for model '%s'. Terminating process (PID %d).",
                    startup_timeout,
                    entry.id,
                    process.pid,
                )
                self.stop_process(info, graceful_timeout=2.0)
                raise ServerTimeoutError(
                    f"Model server '{entry.id}' did not become ready within {startup_timeout}s."
                )

        # Successfully ready
        self._running_servers[entry.id] = info
        self._actual_endpoints[entry.id] = endpoint
        logger.info(
            "Model server '%s' started successfully (PID %d) at %s",
            entry.id,
            process.pid,
            endpoint,
        )
        return info

    def stop_process(self, info: ServerProcessInfo, graceful_timeout: float = 5.0) -> None:
        """Safely stop a tracked subprocess using graceful termination first."""
        if not info.owned:
            logger.info(
                "Leaving externally managed server '%s' (PID %d) running.",
                info.model_id,
                info.pid,
            )
            return
        if not info.is_alive():
            return

        logger.info(
            "Stopping server for '%s' (PID %d)...",
            info.model_id,
            info.pid,
        )

        try:
            # Graceful termination
            info.process.terminate()
            try:
                info.process.wait(timeout=graceful_timeout)
                logger.info("Server for '%s' terminated gracefully.", info.model_id)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "Server for '%s' (PID %d) did not terminate in %.1fs. Forcing kill...",
                    info.model_id,
                    info.pid,
                    graceful_timeout,
                )
                info.process.kill()
                info.process.wait(timeout=2.0)
                logger.info("Server for '%s' killed.", info.model_id)
        except Exception as e:
            logger.error("Error stopping server for '%s': %s", info.model_id, e)

    def stop_server(self, model_id: str, graceful_timeout: float = 5.0) -> bool:
        """Stop a tracked server by model_id."""
        if model_id not in self._running_servers:
            self._actual_endpoints.pop(model_id, None)
            return False

        info = self._running_servers[model_id]
        self.stop_process(info, graceful_timeout=graceful_timeout)
        del self._running_servers[model_id]
        self._actual_endpoints.pop(model_id, None)
        return True

    def stop_all(self, graceful_timeout: float = 5.0) -> None:
        """Stop all running servers tracked by this manager."""
        model_ids = list(self._running_servers.keys())
        for mid in model_ids:
            self.stop_server(mid, graceful_timeout=graceful_timeout)

    def get_running_model_ids(self) -> List[str]:
        """Return list of active model IDs."""
        # Prune dead processes
        active = []
        for mid, info in list(self._running_servers.items()):
            if info.is_alive():
                active.append(mid)
            else:
                del self._running_servers[mid]
        return active
