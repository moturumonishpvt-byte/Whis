"""Cloud provider adapters for WHIS ModelRouter.

Defines a provider-neutral CloudAdapter ABC and concrete implementations.
All adapters are optional; WHIS works fully offline when no adapter is configured.

No cloud calls are made unless an adapter is explicitly configured and the router
decides to route to cloud.  API keys are read from environment variables only —
never from source code or config files committed to the repository.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
import logging
import time
from typing import Any, Dict, List, Optional

from app.core.exceptions import WHISError

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Shared types
# ──────────────────────────────────────────────────────────────────────────────

class CloudAdapterError(WHISError):
    """Raised when a cloud provider call fails."""


class CloudProviderUnavailableError(CloudAdapterError):
    """Raised when the configured cloud provider cannot be reached."""


class CloudNotConfiguredError(CloudAdapterError):
    """Raised when cloud routing is requested but no adapter is configured."""


class CloudProvider(str, Enum):
    """Supported cloud provider identifiers."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    CUSTOM = "custom"
    NONE = "none"


@dataclass(frozen=True)
class CloudResponse:
    """Normalised response returned by any CloudAdapter."""

    text: str
    provider: CloudProvider
    model_id: str
    success: bool
    elapsed_seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: Optional[str] = None

    def __str__(self) -> str:
        return self.text


# ──────────────────────────────────────────────────────────────────────────────
# Abstract base
# ──────────────────────────────────────────────────────────────────────────────

class CloudAdapter(ABC):
    """Provider-neutral interface for cloud inference."""

    provider: CloudProvider = CloudProvider.NONE

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the adapter is configured and reachable."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> CloudResponse:
        """Send prompt to the cloud provider and return a CloudResponse.

        Implementations must NEVER raise bare exceptions — they must wrap all
        errors into CloudAdapterError subclasses so the router can handle them
        gracefully.
        """


# ──────────────────────────────────────────────────────────────────────────────
# OpenAI-compatible adapter  (works with OpenAI, Azure OpenAI, and local
# servers that speak the OpenAI Chat Completions API, e.g. llama.cpp server)
# ──────────────────────────────────────────────────────────────────────────────

class OpenAIAdapter(CloudAdapter):
    """Calls any OpenAI Chat Completions compatible endpoint.

    Configuration is done entirely via constructor args or environment
    variables — no secrets in source code.

    Environment variables (read if constructor arg is None):
        WHIS_OPENAI_API_KEY   – required for openai.com endpoints
        WHIS_OPENAI_BASE_URL  – optional override (default: https://api.openai.com/v1)
    """

    provider: CloudProvider = CloudProvider.OPENAI

    _DEFAULT_BASE_URL = "https://api.openai.com/v1"
    _DEFAULT_MODEL = "gpt-4o-mini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        default_model: str = _DEFAULT_MODEL,
        timeout_seconds: float = 30.0,
    ) -> None:
        import os

        self._api_key: Optional[str] = api_key or os.environ.get("WHIS_OPENAI_API_KEY")
        self._base_url: str = (
            base_url
            or os.environ.get("WHIS_OPENAI_BASE_URL", self._DEFAULT_BASE_URL)
        ).rstrip("/")
        self.default_model = default_model
        self.timeout = max(1.0, timeout_seconds)

    def is_available(self) -> bool:
        """Return True if an API key is configured."""
        return bool(self._api_key)

    def generate(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> CloudResponse:
        if not self.is_available():
            raise CloudNotConfiguredError(
                "OpenAIAdapter: no API key configured. "
                "Set WHIS_OPENAI_API_KEY environment variable."
            )

        import json
        import urllib.request
        import urllib.error

        target_model = model_id or self.default_model
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = json.dumps(
            {
                "model": target_model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        ).encode()

        req = urllib.request.Request(
            url=f"{self._base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_key}",
            },
            method="POST",
        )

        t_start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                body = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            elapsed = time.monotonic() - t_start
            err = f"HTTP {exc.code}: {exc.reason}"
            raise CloudAdapterError(f"OpenAI request failed: {err}") from exc
        except Exception as exc:
            elapsed = time.monotonic() - t_start
            raise CloudProviderUnavailableError(
                f"OpenAI endpoint unreachable: {exc}"
            ) from exc

        elapsed = time.monotonic() - t_start
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage", {})

        return CloudResponse(
            text=text,
            provider=self.provider,
            model_id=target_model,
            success=True,
            elapsed_seconds=elapsed,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Null / stub adapter  (always unavailable — used as the default when no cloud
# provider is configured, enabling the router to function gracefully offline)
# ──────────────────────────────────────────────────────────────────────────────

class NullCloudAdapter(CloudAdapter):
    """Placeholder adapter that is always unavailable.

    Enables the router to instantiate without a real cloud provider while still
    type-checking cleanly.
    """

    provider: CloudProvider = CloudProvider.NONE

    def is_available(self) -> bool:
        return False

    def generate(self, prompt: str, **kwargs: Any) -> CloudResponse:  # type: ignore[override]
        raise CloudNotConfiguredError("No cloud provider is configured.")
