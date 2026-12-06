"""Central Model Manager for WHIS local llama.cpp servers."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Dict, List, Optional

from core.model_manager.exceptions import (
    ConcurrencyLimitError,
    ModelFilePathError,
    ModelNotFoundError,
)
from core.model_manager.health_check import check_server_health
from core.model_manager.registry import ModelEntry, ModelRegistry, RuntimeSettings
from core.model_manager.server_manager import ServerManager, ServerProcessInfo

logger = logging.getLogger(__name__)


@dataclass
class ModelStatus:
    """Status details for a registered model."""
    id: str
    name: str
    role: str
    port: int
    is_running: bool
    is_ready: bool
    pid: Optional[int] = None
    endpoint: Optional[str] = None
    health_status: Optional[str] = None


class ModelManager:
    """Centralized Model Manager coordinating registry, server lifecycle, and concurrency."""

    def __init__(
        self,
        registry_path: Optional[Path | str] = None,
        project_root: Optional[Path | str] = None,
        executable_path: Optional[Path | str] = None,
        auto_evict: bool = True,
    ) -> None:
        self.registry = ModelRegistry(registry_path=registry_path, project_root=project_root)
        self.server_manager = ServerManager(
            executable_path=executable_path,
            project_root=self.registry.project_root,
        )
        self.auto_evict = auto_evict
        self._lock = threading.RLock()

    @property
    def runtime(self) -> RuntimeSettings:
        return self.registry.runtime

    def get_registered_models(self) -> List[ModelEntry]:
        """Return list of all registered models."""
        return self.registry.list_models()

    def get_model_entry(self, model_id: str) -> ModelEntry:
        """Get model entry from registry."""
        return self.registry.get(model_id)

    def request_model(
        self,
        model_id: str,
        startup_timeout: float = 45.0,
    ) -> str:
        """Ensure the requested model is running and ready, returning its primary API endpoint.
        
        If concurrency limit would be exceeded and auto_evict is True,
        currently running models are gracefully stopped first.
        """
        with self._lock:
            entry = self.registry.get(model_id)
            self.registry.validate_model_files(model_id)

            external = self.server_manager.discover_external_server(entry)
            if external is not None:
                logger.info(
                    "ModelManager: reusing verified external server '%s' at %s.",
                    model_id,
                    external.endpoint,
                )
                return external.endpoint

            # If already running and healthy, return its endpoint
            if self.server_manager.is_server_running(model_id):
                info = self.server_manager.get_server_info(model_id)
                if info:
                    logger.info("Model '%s' is already running at %s", model_id, info.endpoint)
                    return info.endpoint

            # Check concurrency constraints
            running_ids = self.server_manager.get_running_model_ids()
            max_heavy = self.runtime.max_heavy_models_loaded

            if entry.is_heavy and len(running_ids) >= max_heavy:
                if self.auto_evict:
                    logger.info(
                        "Max loaded models reached (%d). Auto-evicting active models %s to load '%s'.",
                        max_heavy,
                        running_ids,
                        model_id,
                    )
                    for mid in running_ids:
                        self.stop_model(mid)
                else:
                    raise ConcurrencyLimitError(
                        f"Cannot load '{model_id}'. Concurrency limit reached ({max_heavy}) with models: {running_ids}"
                    )

            # Start server
            info = self.server_manager.start_server(
                entry=entry,
                runtime=self.runtime,
                startup_timeout=startup_timeout,
            )
            return info.endpoint

    def get_status(self, model_id: str) -> ModelStatus:
        """Query real-time lifecycle and health status of a model."""
        entry = self.registry.get(model_id)
        is_running = self.server_manager.is_server_running(model_id)
        info = self.server_manager.get_server_info(model_id) if is_running else None

        pid = info.pid if info else None
        endpoint = info.endpoint if info else self.server_manager.determine_api_endpoint(
            entry, self.runtime.host, entry.port
        )

        is_ready = False
        health_status = "offline"

        if is_running:
            ready, code, body = check_server_health(self.runtime.host, entry.port)
            is_ready = ready
            health_status = f"http_{code}" if code else ("ready" if ready else "unhealthy")

        return ModelStatus(
            id=entry.id,
            name=entry.name,
            role=entry.role,
            port=entry.port,
            is_running=is_running,
            is_ready=is_ready,
            pid=pid,
            endpoint=endpoint,
            health_status=health_status,
        )

    def list_status(self) -> List[ModelStatus]:
        """Return status for all registered models."""
        return [self.get_status(m.id) for m in self.registry.list_models()]

    def stop_model(self, model_id: str) -> bool:
        """Stop a specific model server if running."""
        with self._lock:
            # Check model is known
            _ = self.registry.get(model_id)
            return self.server_manager.stop_server(model_id)

    def stop_all(self) -> None:
        """Stop all running model servers."""
        with self._lock:
            self.server_manager.stop_all()

    def get_active_model(self) -> Optional[str]:
        """Return ID of currently active model if any."""
        running = self.server_manager.get_running_model_ids()
        return running[0] if running else None
