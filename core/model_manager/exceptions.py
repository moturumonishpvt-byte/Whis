"""Exceptions for WHIS Model Manager subsystem."""

from __future__ import annotations


class ModelManagerError(Exception):
    """Base exception for all Model Manager errors."""
    pass


class ModelNotFoundError(ModelManagerError):
    """Raised when a requested model is not found in the registry."""
    pass


class RegistryConfigError(ModelManagerError):
    """Raised when the model registry configuration is invalid or missing."""
    pass


class ModelFilePathError(ModelManagerError):
    """Raised when a model file or required projector path does not exist or is invalid."""
    pass


class ServerExecutableNotFoundError(ModelManagerError):
    """Raised when llama-server executable cannot be located."""
    pass


class PortConflictError(ModelManagerError):
    """Raised when the target port is already in use by an untracked process."""
    pass


class ServerStartupError(ModelManagerError):
    """Raised when the llama.cpp server fails to start or exits prematurely."""
    pass


class ServerTimeoutError(ModelManagerError):
    """Raised when the server health check fails to respond within the allotted timeout."""
    pass


class ConcurrencyLimitError(ModelManagerError):
    """Raised when loading another heavy model would exceed the configured concurrency limit."""
    pass
