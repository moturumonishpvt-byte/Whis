"""Shared HTTP Model Client for WHIS local llama.cpp server endpoints.

Enables WHIS application components (InferenceEngine, AssistantAgent, VisionEngine, etc.)
to communicate with persistent llama-server HTTP endpoints managed by
ModelManagerServerAdapter without hardcoding ports or managing processes.

Conforms to OpenAI-compatible chat completion schema (/v1/chat/completions),
supporting text messages and multimodal (base64 image data URI) messages.
"""

from __future__ import annotations

import base64
import json
import logging
import mimetypes
from pathlib import Path
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from app.core.exceptions import WHISError

logger = logging.getLogger(__name__)

DEFAULT_CHAT_TIMEOUT = 60.0


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class HttpClientError(WHISError):
    """Base exception for HTTP Model Client errors."""

    def __init__(self, message: str, model_role: Optional[str] = None, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.model_role = model_role
        self.status_code = status_code


class HttpClientConnectionError(HttpClientError):
    """Raised when connecting to the model server fails (e.g. refused or unreachable)."""


class HttpClientTimeoutError(HttpClientError):
    """Raised when an HTTP request times out."""


class HttpClientResponseError(HttpClientError):
    """Raised when the server returns an HTTP error status (4xx/5xx) or malformed body."""


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HttpChatResponse:
    """Structured response from a chat-completion server call."""

    text: str
    model_role: str
    endpoint: str
    success: bool
    elapsed_seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    finish_reason: Optional[str] = None
    raw_response: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __str__(self) -> str:
        return self.text


# ---------------------------------------------------------------------------
# Helpers for Multimodal Encoding
# ---------------------------------------------------------------------------

def encode_image_to_data_uri(image_path: Union[str, Path]) -> str:
    """Read a local image file and encode it as a base64 data URI string.

    Args:
        image_path: Path to the image file.

    Returns:
        Data URI string formatted as 'data:<mime>;base64,<data>'.
    """
    p = Path(image_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Image file not found for encoding: {p}")

    ext = p.suffix.lower()
    mime_type, _ = mimetypes.guess_type(str(p))
    if not mime_type:
        if ext == ".bmp":
            mime_type = "image/bmp"
        elif ext in {".jpg", ".jpeg"}:
            mime_type = "image/jpeg"
        elif ext == ".png":
            mime_type = "image/png"
        elif ext == ".webp":
            mime_type = "image/webp"
        else:
            mime_type = "application/octet-stream"

    with open(p, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")

    return f"data:{mime_type};base64,{encoded}"


def build_multimodal_user_message(text: str, image_path: Union[str, Path]) -> Dict[str, Any]:
    """Construct an OpenAI-compatible multimodal user message containing text and image.

    Format:
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}
            ]
        }
    """
    data_uri = encode_image_to_data_uri(image_path)
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ],
    }


# ---------------------------------------------------------------------------
# Client Implementation
# ---------------------------------------------------------------------------

class HttpModelClient:
    """Client for querying llama.cpp persistent servers via OpenAI-compatible HTTP endpoints.

    Endpoints are resolved dynamically on-demand through ModelManagerServerAdapter.
    Supports standard text messages and multimodal (structured content) messages.
    """

    def __init__(
        self,
        server_adapter: Optional[Any] = None,
        default_timeout: float = DEFAULT_CHAT_TIMEOUT,
    ) -> None:
        if server_adapter is not None:
            self.server_adapter = server_adapter
        else:
            from app.ai.server_adapter import ModelManagerServerAdapter
            self.server_adapter = ModelManagerServerAdapter.get_instance()

        self.default_timeout = default_timeout

    def _resolve_endpoint(self, model_role: str, startup_timeout: float = 60.0) -> str:
        """Resolve or start the server for the requested model role via the adapter."""
        try:
            return self.server_adapter.request(model_role, startup_timeout=startup_timeout)
        except Exception as exc:
            logger.error("Failed to resolve or start server for role '%s': %s", model_role, exc)
            raise HttpClientConnectionError(
                f"Cannot acquire HTTP server endpoint for model role '{model_role}': {exc}",
                model_role=model_role,
            ) from exc

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        model_role: str = "assistant",
        temperature: float = 0.7,
        max_tokens: int = 512,
        stop: Optional[List[str]] = None,
        timeout: Optional[float] = None,
        startup_timeout: float = 60.0,
    ) -> HttpChatResponse:
        """Send a chat completion request to the persistent server for the given model_role.

        Args:
            messages: List of message dicts. Content can be string or list of content items (for multimodal).
            model_role: Registered model role key (e.g. "assistant", "coding", "agentic", "vision", "ocr").
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stop: Optional list of stop sequences.
            timeout: Request timeout in seconds.
            startup_timeout: Maximum seconds to wait for server initialization if not running.

        Returns:
            HttpChatResponse with generated text and metadata.

        Raises:
            HttpClientConnectionError: If connection to server fails.
            HttpClientTimeoutError: If request times out.
            HttpClientResponseError: If server returns HTTP error or invalid response.
        """
        endpoint = self._resolve_endpoint(model_role, startup_timeout=startup_timeout)
        req_timeout = timeout if timeout is not None else self.default_timeout

        payload: Dict[str, Any] = {
            "model": model_role,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if stop:
            payload["stop"] = stop

        json_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=json_bytes,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        t_start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                status_code = resp.status
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            elapsed = time.monotonic() - t_start
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            logger.error(
                "HTTP %d error from '%s' (%s) after %.2fs: %s",
                exc.code, model_role, endpoint, elapsed, err_body,
            )
            raise HttpClientResponseError(
                f"HTTP {exc.code} from server for role '{model_role}': {err_body or exc.reason}",
                model_role=model_role,
                status_code=exc.code,
            ) from exc
        except urllib.error.URLError as exc:
            elapsed = time.monotonic() - t_start
            logger.error(
                "Connection failed for '%s' (%s) after %.2fs: %s",
                model_role, endpoint, elapsed, exc,
            )
            # Differentiate timeout vs socket error
            if isinstance(exc.reason, TimeoutError) or "timed out" in str(exc).lower():
                raise HttpClientTimeoutError(
                    f"Request to '{model_role}' timed out after {req_timeout:.1f}s",
                    model_role=model_role,
                ) from exc
            raise HttpClientConnectionError(
                f"Connection error reaching '{model_role}' at {endpoint}: {exc.reason}",
                model_role=model_role,
            ) from exc
        except TimeoutError as exc:
            elapsed = time.monotonic() - t_start
            raise HttpClientTimeoutError(
                f"Request to '{model_role}' timed out after {req_timeout:.1f}s",
                model_role=model_role,
            ) from exc
        except Exception as exc:
            elapsed = time.monotonic() - t_start
            raise HttpClientConnectionError(
                f"Unexpected error communicating with '{model_role}' at {endpoint}: {exc}",
                model_role=model_role,
            ) from exc

        elapsed = time.monotonic() - t_start

        # Parse JSON
        try:
            parsed = json.loads(body)
        except Exception as exc:
            logger.error("Malformed JSON response from '%s': %s", model_role, body[:200])
            raise HttpClientResponseError(
                f"Malformed JSON response from model server for role '{model_role}'",
                model_role=model_role,
                status_code=status_code,
            ) from exc

        choices = parsed.get("choices")
        if not choices or not isinstance(choices, list):
            raise HttpClientResponseError(
                f"Server response missing 'choices' list for role '{model_role}'",
                model_role=model_role,
                status_code=status_code,
            )

        message = choices[0].get("message", {})
        content = message.get("content", "")
        # If content is empty but model emitted reasoning_content (e.g. Qwen3.5-4B with length cutoff in reasoning),
        # extract the reasoning_content as fallback so the client receives generated output.
        if (not content or not str(content).strip()) and message.get("reasoning_content"):
            content = message.get("reasoning_content", "")
        finish_reason = choices[0].get("finish_reason")

        usage = parsed.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

        return HttpChatResponse(
            text=content,
            model_role=model_role,
            endpoint=endpoint,
            success=True,
            elapsed_seconds=elapsed,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            raw_response=parsed,
        )

    def release_model(self, model_role: str) -> bool:
        """Release (stop) the running server for model_role."""
        return self.server_adapter.release(model_role)

    def release_all(self) -> None:
        """Release all running servers."""
        self.server_adapter.release_all()
