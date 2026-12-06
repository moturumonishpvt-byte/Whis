"""Integration bridge: core.model_manager → WHIS app.ai stack.

ModelManagerServerAdapter wraps the core.model_manager.ModelManager and
exposes a clean, testable API that the rest of the WHIS application can use
to request a running llama-server HTTP endpoint for any registered model.

Design goals:
  - Zero overlap with the existing app.ai.runtime.LlamaCppRuntime (which
    manages llama-cli one-shot processes for the local inference pipeline).
  - Lazy singleton: one shared ModelManager instance per process, initialised
    on first use.
  - Thin adapter: delegates all lifecycle logic to core.model_manager;
    re-raises as WHISError subclasses so callers don't have to import
    core exceptions directly.
  - Thread-safe: all state mutations are guarded by a module-level lock.

Usage:
    from app.ai.server_adapter import ModelManagerServerAdapter

    adapter = ModelManagerServerAdapter.get_instance()
    endpoint = adapter.request("assistant")       # e.g. http://127.0.0.1:9930/v1/chat/completions
    status   = adapter.status("assistant")
    adapter.release("assistant")
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

from app.core.exceptions import WHISError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thin exception wrappers so callers stay inside the app.* namespace
# ---------------------------------------------------------------------------


class ServerAdapterError(WHISError):
    """Base exception for server adapter failures."""


class ServerModelNotFoundError(ServerAdapterError):
    """Raised when the requested model is not in model_registry.json."""


class ServerStartupFailedError(ServerAdapterError):
    """Raised when the llama-server failed to start or become healthy."""


class ServerPortConflictError(ServerAdapterError):
    """Raised when the target port is in use by an external process."""


class ServerNotRunningError(ServerAdapterError):
    """Raised when an operation requires the server to be running but it isn't."""


# ---------------------------------------------------------------------------
# Singleton adapter
# ---------------------------------------------------------------------------

_GLOBAL_LOCK = threading.Lock()
_INSTANCE: Optional["ModelManagerServerAdapter"] = None


class ModelManagerServerAdapter:
    """Thin adapter exposing core.model_manager.ModelManager to app.ai components.

    Provides on-demand llama-server HTTP endpoints for the registered models
    in config/model_registry.json without replacing any existing llama-cli
    inference pipeline.

    Callers request a model by its registry ID (e.g. ``"assistant"``,
    ``"coding"``, ``"vision"``).  The adapter ensures only one heavy model
    runs at a time (delegated to ModelManager which enforces
    max_heavy_models_loaded = 1 with auto-eviction).
    """

    def __init__(
        self,
        registry_path: Optional[Path | str] = None,
        project_root: Optional[Path | str] = None,
        executable_path: Optional[Path | str] = None,
        auto_evict: bool = True,
    ) -> None:
        # Deferred import avoids circular imports and keeps startup fast
        from core.model_manager import ModelManager

        self._manager = ModelManager(
            registry_path=registry_path,
            project_root=project_root,
            executable_path=executable_path,
            auto_evict=auto_evict,
        )
        logger.info(
            "ModelManagerServerAdapter initialised with %d registered models.",
            len(self._manager.registry.models),
        )

    # ------------------------------------------------------------------
    # Singleton factory
    # ------------------------------------------------------------------

    @classmethod
    def get_instance(
        cls,
        *,
        registry_path: Optional[Path | str] = None,
        project_root: Optional[Path | str] = None,
        executable_path: Optional[Path | str] = None,
        auto_evict: bool = True,
    ) -> "ModelManagerServerAdapter":
        """Return or create the shared singleton adapter instance."""
        global _INSTANCE
        with _GLOBAL_LOCK:
            if _INSTANCE is None:
                _INSTANCE = cls(
                    registry_path=registry_path,
                    project_root=project_root,
                    executable_path=executable_path,
                    auto_evict=auto_evict,
                )
        return _INSTANCE

    @classmethod
    def reset_instance(cls) -> None:
        """Destroy the shared singleton (useful for testing)."""
        global _INSTANCE
        with _GLOBAL_LOCK:
            if _INSTANCE is not None:
                try:
                    _INSTANCE._manager.stop_all()
                except Exception:
                    pass
            _INSTANCE = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def request(
        self,
        model_id: str,
        startup_timeout: float = 60.0,
    ) -> str:
        """Ensure the model server is running and return its primary API endpoint.

        Args:
            model_id: Registry key (e.g. ``"assistant"``, ``"coding"``,
                      ``"vision"``, ``"ocr"``, ``"embeddings"``,
                      ``"reranker"``, ``"agentic"``).
            startup_timeout: Seconds to wait for the server to become ready.

        Returns:
            Full URL string of the model's primary endpoint, e.g.
            ``"http://127.0.0.1:9930/v1/chat/completions"``.

        Raises:
            ServerModelNotFoundError: model_id not in model_registry.json.
            ServerStartupFailedError: server process failed or timed out.
            ServerPortConflictError: port in use by external process.
        """
        try:
            from core.model_manager.exceptions import (
                ModelFilePathError,
                ModelNotFoundError,
                PortConflictError,
                ServerStartupError,
                ServerTimeoutError,
            )
            endpoint = self._manager.request_model(model_id, startup_timeout=startup_timeout)
            logger.info("Server adapter: '%s' ready at %s", model_id, endpoint)
            return endpoint
        except Exception as exc:
            exc_type_name = type(exc).__name__
            if "ModelNotFoundError" in exc_type_name or "RegistryConfigError" in exc_type_name:
                raise ServerModelNotFoundError(
                    f"Model '{model_id}' not found in model_registry.json."
                ) from exc
            if "PortConflictError" in exc_type_name:
                raise ServerPortConflictError(str(exc)) from exc
            if "ServerStartupError" in exc_type_name or "ServerTimeoutError" in exc_type_name:
                raise ServerStartupFailedError(str(exc)) from exc
            raise ServerAdapterError(
                f"Unexpected error starting server for '{model_id}': {exc}"
            ) from exc

    def release(self, model_id: str) -> bool:
        """Stop the server for model_id if it was started by this adapter.

        Returns True if a server was stopped, False if it wasn't running.
        """
        try:
            stopped = self._manager.stop_model(model_id)
            if stopped:
                logger.info("Server adapter: released model '%s'.", model_id)
            return stopped
        except Exception as exc:
            logger.warning("Server adapter: error releasing '%s': %s", model_id, exc)
            return False

    def release_all(self) -> None:
        """Stop all running servers managed by this adapter."""
        self._manager.stop_all()
        logger.info("Server adapter: all servers stopped.")

    def status(self, model_id: str) -> dict:
        """Return a status dictionary for the given model.

        Returns a plain dict with keys:
            id, name, role, port, is_running, is_ready, pid, endpoint, health_status
        """
        try:
            s = self._manager.get_status(model_id)
            return {
                "id": s.id,
                "name": s.name,
                "role": s.role,
                "port": s.port,
                "is_running": s.is_running,
                "is_ready": s.is_ready,
                "pid": s.pid,
                "endpoint": s.endpoint,
                "health_status": s.health_status,
            }
        except Exception as exc:
            raise ServerModelNotFoundError(
                f"Cannot get status for '{model_id}': {exc}"
            ) from exc

    def status_all(self) -> list[dict]:
        """Return status dicts for every registered model."""
        return [
            self.status(m.id)
            for m in self._manager.get_registered_models()
        ]

    def is_running(self, model_id: str) -> bool:
        """Check if the server for model_id is currently running and healthy."""
        return self._manager.server_manager.is_server_running(model_id)

    def actual_endpoint(self, model_id: str) -> Optional[str]:
        """Return the endpoint currently registered for a model, if any."""
        try:
            endpoints = getattr(
                getattr(self._manager, "server_manager", None),
                "_actual_endpoints",
                {},
            )
            endpoint = endpoints.get(model_id) if hasattr(endpoints, "get") else None
            if isinstance(endpoint, str):
                return endpoint
            status = self.status(model_id)
            endpoint = status.get("endpoint")
            return endpoint if isinstance(endpoint, str) else None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Convenience shortcuts matching InferenceEngine naming conventions
    # ------------------------------------------------------------------

    def request_assistant(self, **kw) -> str:
        """Return the primary assistant (Qwen3.5-4B) HTTP endpoint."""
        return self.request("assistant", **kw)

    def request_coding(self, **kw) -> str:
        """Return the coding model (Qwen2.5-Coder-1.5B) HTTP endpoint."""
        return self.request("coding", **kw)

    def request_agentic(self, **kw) -> str:
        """Return the agentic model (K2-Horizon) HTTP endpoint."""
        return self.request("agentic", **kw)

    def request_vision(self, **kw) -> str:
        """Return the vision model (Qwen3-VL-4B) HTTP endpoint."""
        return self.request("vision", **kw)

    def request_ocr(self, **kw) -> str:
        """Return the OCR model (GLM-OCR) HTTP endpoint."""
        return self.request("ocr", **kw)

    def request_embeddings(self, **kw) -> str:
        """Return the embeddings model (Qwen3-Embedding-4B) HTTP endpoint."""
        return self.request("embeddings", **kw)

    def request_reranker(self, **kw) -> str:
        """Return the reranker model (BGE-Reranker-v2-M3) HTTP endpoint."""
        return self.request("reranker", **kw)
