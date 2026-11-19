"""Model Registry loader and validator for WHIS Model Manager."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.model_manager.exceptions import (
    ModelFilePathError,
    ModelNotFoundError,
    RegistryConfigError,
)

logger = logging.getLogger(__name__)

# Default project root: two levels up from core/model_manager/
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGISTRY_PATH = DEFAULT_PROJECT_ROOT / "config" / "model_registry.json"


@dataclass(frozen=True)
class RuntimeSettings:
    """Runtime configuration for llama.cpp execution."""
    engine: str = "llama.cpp"
    host: str = "127.0.0.1"
    device: str = "cpu"
    gpu_layers: int = 0
    default_context: int = 2048
    threads: int = 2
    loading_strategy: str = "on_demand"
    max_heavy_models_loaded: int = 1


@dataclass(frozen=True)
class ModelEntry:
    """Definition and configuration for an individual model."""
    id: str
    name: str
    path: Path
    port: int
    role: str
    projector: Optional[Path] = None
    context_size: Optional[int] = None
    threads: Optional[int] = None
    extra_args: List[str] = field(default_factory=list)

    @property
    def is_heavy(self) -> bool:
        """Embedding and small models may be lighter, but according to memory constraints,
        roles like primary_assistant, agentic_reasoning, vision, code_generation, ocr, embeddings
        are constrained by max_heavy_models_loaded.
        """
        # All models listed in hardware constraints require significant memory on 16GB RAM.
        return True

    @property
    def is_multimodal(self) -> bool:
        """Whether the model requires a multimodal projector."""
        return self.projector is not None or self.role in {"vision", "ocr"}

    @property
    def is_embedding(self) -> bool:
        """Whether this model is an embedding model."""
        return self.role in {"embeddings", "embedding"}

    @property
    def is_reranker(self) -> bool:
        """Whether this model is a reranker model."""
        return self.role in {"reranking", "reranker"}


class ModelRegistry:
    """Loads, validates, and resolves models from config/model_registry.json."""

    def __init__(
        self,
        registry_path: Optional[Path | str] = None,
        project_root: Optional[Path | str] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve() if project_root else DEFAULT_PROJECT_ROOT
        self.registry_path = (
            Path(registry_path).resolve()
            if registry_path
            else self.project_root / "config" / "model_registry.json"
        )
        self.runtime: RuntimeSettings = RuntimeSettings()
        self.models: Dict[str, ModelEntry] = {}
        self._load()

    def _resolve_path(self, raw_path: str) -> Path:
        """Resolve model or projector path against HF cache or workspace root."""
        p = Path(raw_path)
        if p.is_absolute():
            return p.resolve()
        # Relative path -> resolve against project_root
        return (self.project_root / p).resolve()

    def _load(self) -> None:
        """Load and parse the JSON registry."""
        if not self.registry_path.exists():
            raise RegistryConfigError(f"Model registry file not found: {self.registry_path}")

        try:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            raise RegistryConfigError(f"Failed to parse registry JSON: {e}") from e

        if not isinstance(data, dict):
            raise RegistryConfigError("Registry root must be a JSON object.")

        # Parse runtime settings
        rt_data = data.get("runtime", {})
        self.runtime = RuntimeSettings(
            engine=str(rt_data.get("engine", "llama.cpp")),
            host=str(rt_data.get("host", "127.0.0.1")),
            device=str(rt_data.get("device", "cpu")),
            gpu_layers=int(rt_data.get("gpu_layers", 0)),
            default_context=int(rt_data.get("default_context", 2048)),
            threads=int(rt_data.get("threads", 2)),
            loading_strategy=str(rt_data.get("loading_strategy", "on_demand")),
            max_heavy_models_loaded=int(rt_data.get("max_heavy_models_loaded", 1)),
        )

        # Parse models
        raw_models = data.get("models", {})
        if not isinstance(raw_models, dict):
            raise RegistryConfigError("'models' in registry must be an object.")

        parsed_models: Dict[str, ModelEntry] = {}
        for model_id, model_cfg in raw_models.items():
            if not isinstance(model_cfg, dict):
                raise RegistryConfigError(f"Model definition for '{model_id}' must be an object.")

            name = model_cfg.get("name")
            raw_model_path = model_cfg.get("path")
            port = model_cfg.get("port")
            role = model_cfg.get("role", model_id)

            if not name or not raw_model_path or port is None:
                raise RegistryConfigError(
                    f"Model '{model_id}' is missing required fields (name, path, port)."
                )

            try:
                port = int(port)
            except (ValueError, TypeError) as e:
                raise RegistryConfigError(f"Invalid port for model '{model_id}': {port}") from e

            resolved_model_path = self._resolve_path(raw_model_path)

            raw_proj = model_cfg.get("projector")
            resolved_proj_path = self._resolve_path(raw_proj) if raw_proj else None

            ctx = model_cfg.get("context_size")
            ctx_size = int(ctx) if ctx is not None else None

            th = model_cfg.get("threads")
            threads = int(th) if th is not None else None

            extra_args = list(model_cfg.get("extra_args", []))

            entry = ModelEntry(
                id=model_id,
                name=name,
                path=resolved_model_path,
                port=port,
                role=role,
                projector=resolved_proj_path,
                context_size=ctx_size,
                threads=threads,
                extra_args=extra_args,
            )
            parsed_models[model_id] = entry

        self.models = parsed_models
        logger.info(
            "Loaded model registry version %s with %d models.",
            data.get("version", "unknown"),
            len(self.models),
        )

    def validate_model_files(self, model_id: str) -> None:
        """Validate that the model file (and projector if configured) exists on disk."""
        entry = self.get(model_id)
        if not entry.path.exists():
            raise ModelFilePathError(
                f"Model file for '{model_id}' not found at: {entry.path}"
            )
        if entry.projector is not None and not entry.projector.exists():
            raise ModelFilePathError(
                f"Projector file for multimodal model '{model_id}' not found at: {entry.projector}"
            )

    def get(self, model_id: str) -> ModelEntry:
        """Retrieve a ModelEntry by ID or raise ModelNotFoundError."""
        if model_id not in self.models:
            raise ModelNotFoundError(
                f"Model '{model_id}' not registered. Available: {list(self.models.keys())}"
            )
        return self.models[model_id]

    def list_models(self) -> List[ModelEntry]:
        """Return list of all registered models."""
        return list(self.models.values())

    def contains(self, model_id: str) -> bool:
        """Check if model_id is registered."""
        return model_id in self.models
