"""ModelRouter — provider-neutral intelligent routing for WHIS.

Decides whether an inference request should be served by the local model
(InferenceEngine) or an optional cloud provider (CloudAdapter).

Routing policy:
    LOCAL   – always use local model, never cloud.
    CLOUD   – always use cloud adapter (raises if unavailable).
    AUTO    – prefer local; fall back to cloud if local fails and cloud is available.

The router never modifies the local model lifecycle — it delegates fully to
InferenceEngine and CloudAdapter, which own their respective resources.

Usage::

    router = ModelRouter()                          # local-only (default)
    router = ModelRouter(cloud_adapter=OpenAIAdapter(), policy=RoutingPolicy.AUTO)
    response = router.route("Explain binary search")
    print(response.text)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import time
from typing import Any, List, Optional

from app.ai.cloud import (
    CloudAdapter,
    CloudAdapterError,
    CloudNotConfiguredError,
    CloudProviderUnavailableError,
    CloudResponse,
    NullCloudAdapter,
)
from app.ai.inference import InferenceEngine, InferenceError, InferenceResponse
from app.core.exceptions import WHISError

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Types
# ──────────────────────────────────────────────────────────────────────────────

class RoutingPolicy(str, Enum):
    """Routing decision policy."""

    LOCAL = "local"    # Always use local model.
    CLOUD = "cloud"    # Always use cloud (fail hard if unavailable).
    AUTO = "auto"      # Local first; cloud fallback on local failure.


class RouterError(WHISError):
    """Raised when routing fails on all available backends."""


@dataclass(frozen=True)
class RouteDecision:
    """Record of where a request was routed and why."""

    backend: str               # "local" or "cloud"
    policy: RoutingPolicy
    reason: str
    fallback_used: bool = False


@dataclass
class RouterResponse:
    """Unified response from the ModelRouter, regardless of backend used."""

    text: str
    success: bool
    decision: RouteDecision
    elapsed_seconds: float
    local_response: Optional[InferenceResponse] = None
    cloud_response: Optional[CloudResponse] = None
    error: Optional[str] = None

    def __str__(self) -> str:
        return self.text


# ──────────────────────────────────────────────────────────────────────────────
# Router
# ──────────────────────────────────────────────────────────────────────────────

class ModelRouter:
    """Routes inference requests to local or cloud backends based on policy.

    Args:
        inference_engine:   Local InferenceEngine instance.  Created automatically
                            if not provided.
        cloud_adapter:      CloudAdapter for cloud routing.  Defaults to
                            NullCloudAdapter (cloud routing disabled).
        policy:             Default routing policy (LOCAL / CLOUD / AUTO).
        prefer_local_below_tokens: AUTO policy only — if the estimated prompt
                            length is above this character count, the router
                            considers offloading to cloud.  Set to 0 to always
                            use the policy without length heuristics.
    """

    def __init__(
        self,
        inference_engine: Optional[InferenceEngine] = None,
        cloud_adapter: Optional[CloudAdapter] = None,
        policy: RoutingPolicy = RoutingPolicy.LOCAL,
        prefer_local_below_chars: int = 0,
    ) -> None:
        self.engine: InferenceEngine = (
            inference_engine if inference_engine is not None else InferenceEngine()
        )
        self.cloud: CloudAdapter = cloud_adapter if cloud_adapter is not None else NullCloudAdapter()
        self.policy: RoutingPolicy = policy
        self.prefer_local_below_chars: int = max(0, prefer_local_below_chars)

    # ──────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────

    def route(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        capability: Optional[str] = None,
        policy: Optional[RoutingPolicy] = None,
        cloud_model_id: Optional[str] = None,
        max_tokens: int = 512,
        **kwargs: Any,
    ) -> RouterResponse:
        """Route a prompt to the appropriate backend and return a RouterResponse.

        Args:
            prompt:         User prompt / question.
            model_id:       Explicit local model ID override.
            system_prompt:  System instruction passed to whichever backend is used.
            capability:     Capability hint for local model selection.
            policy:         Per-request policy override; uses instance default if None.
            cloud_model_id: Cloud provider model override.
            max_tokens:     Max tokens requested from cloud.
            **kwargs:       Forwarded to InferenceEngine.generate() for local calls.

        Returns:
            RouterResponse with text, decision metadata, and optional raw responses.

        Raises:
            RouterError: When all attempted backends fail.
            ValueError: If prompt is empty.
        """
        if not prompt or not prompt.strip():
            raise ValueError("ModelRouter: prompt must not be empty.")

        active_policy = policy if policy is not None else self.policy
        t_start = time.monotonic()

        if active_policy == RoutingPolicy.LOCAL:
            return self._route_local(
                prompt=prompt,
                model_id=model_id,
                system_prompt=system_prompt,
                capability=capability,
                t_start=t_start,
                reason="Policy=LOCAL: using local model.",
                **kwargs,
            )

        if active_policy == RoutingPolicy.CLOUD:
            return self._route_cloud(
                prompt=prompt,
                system_prompt=system_prompt,
                cloud_model_id=cloud_model_id,
                max_tokens=max_tokens,
                t_start=t_start,
                reason="Policy=CLOUD: using cloud provider.",
            )

        # AUTO: apply length heuristic then try local first
        return self._route_auto(
            prompt=prompt,
            model_id=model_id,
            system_prompt=system_prompt,
            capability=capability,
            cloud_model_id=cloud_model_id,
            max_tokens=max_tokens,
            t_start=t_start,
            **kwargs,
        )

    def cloud_available(self) -> bool:
        """Return True if the configured cloud adapter can serve requests."""
        return self.cloud.is_available()

    def set_policy(self, policy: RoutingPolicy) -> None:
        """Update the default routing policy."""
        self.policy = policy

    # ──────────────────────────────────────────────────────────────────────
    # Internal routing helpers
    # ──────────────────────────────────────────────────────────────────────

    def _route_local(
        self,
        prompt: str,
        model_id: Optional[str],
        system_prompt: Optional[str],
        capability: Optional[str],
        t_start: float,
        reason: str,
        **kwargs: Any,
    ) -> RouterResponse:
        decision = RouteDecision(
            backend="local",
            policy=RoutingPolicy.LOCAL,
            reason=reason,
        )
        try:
            local_resp = self.engine.generate(
                prompt=prompt,
                model_id=model_id,
                system_prompt=system_prompt,
                capability=capability,
                **kwargs,
            )
            return RouterResponse(
                text=local_resp.text,
                success=True,
                decision=decision,
                elapsed_seconds=time.monotonic() - t_start,
                local_response=local_resp,
            )
        except InferenceError as exc:
            elapsed = time.monotonic() - t_start
            raise RouterError(
                f"Local inference failed (policy=LOCAL): {exc}"
            ) from exc

    def _route_cloud(
        self,
        prompt: str,
        system_prompt: Optional[str],
        cloud_model_id: Optional[str],
        max_tokens: int,
        t_start: float,
        reason: str,
        fallback_used: bool = False,
    ) -> RouterResponse:
        if not self.cloud.is_available():
            elapsed = time.monotonic() - t_start
            raise RouterError(
                "Policy=CLOUD requested but no cloud adapter is configured or available."
            )
        decision = RouteDecision(
            backend="cloud",
            policy=RoutingPolicy.CLOUD if not fallback_used else RoutingPolicy.AUTO,
            reason=reason,
            fallback_used=fallback_used,
        )
        try:
            cloud_resp = self.cloud.generate(
                prompt=prompt,
                model_id=cloud_model_id,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
            )
            return RouterResponse(
                text=cloud_resp.text,
                success=True,
                decision=decision,
                elapsed_seconds=time.monotonic() - t_start,
                cloud_response=cloud_resp,
            )
        except CloudAdapterError as exc:
            raise RouterError(f"Cloud inference failed: {exc}") from exc

    def _route_auto(
        self,
        prompt: str,
        model_id: Optional[str],
        system_prompt: Optional[str],
        capability: Optional[str],
        cloud_model_id: Optional[str],
        max_tokens: int,
        t_start: float,
        **kwargs: Any,
    ) -> RouterResponse:
        """AUTO: try local first, fall back to cloud on failure."""

        # Length heuristic: if prompt is long and cloud is available, go cloud
        if (
            self.prefer_local_below_chars > 0
            and len(prompt) > self.prefer_local_below_chars
            and self.cloud.is_available()
        ):
            logger.info(
                "ModelRouter AUTO: prompt length %d > threshold %d, routing to cloud.",
                len(prompt),
                self.prefer_local_below_chars,
            )
            return self._route_cloud(
                prompt=prompt,
                system_prompt=system_prompt,
                cloud_model_id=cloud_model_id,
                max_tokens=max_tokens,
                t_start=t_start,
                reason=(
                    f"AUTO: prompt length ({len(prompt)} chars) exceeds "
                    f"local threshold ({self.prefer_local_below_chars}); routed to cloud."
                ),
            )

        # Try local first
        local_error: Optional[str] = None
        try:
            local_resp = self.engine.generate(
                prompt=prompt,
                model_id=model_id,
                system_prompt=system_prompt,
                capability=capability,
                **kwargs,
            )
            decision = RouteDecision(
                backend="local",
                policy=RoutingPolicy.AUTO,
                reason="AUTO: local inference succeeded.",
            )
            return RouterResponse(
                text=local_resp.text,
                success=True,
                decision=decision,
                elapsed_seconds=time.monotonic() - t_start,
                local_response=local_resp,
            )
        except InferenceError as exc:
            local_error = str(exc)
            logger.warning(
                "ModelRouter AUTO: local inference failed (%s). Attempting cloud fallback.",
                local_error,
            )

        # Cloud fallback
        if not self.cloud.is_available():
            raise RouterError(
                f"AUTO routing failed: local error=({local_error}); "
                "no cloud fallback available."
            )

        try:
            cloud_resp = self.cloud.generate(
                prompt=prompt,
                model_id=cloud_model_id,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
            )
            decision = RouteDecision(
                backend="cloud",
                policy=RoutingPolicy.AUTO,
                reason=f"AUTO: local failed ({local_error}); cloud fallback succeeded.",
                fallback_used=True,
            )
            return RouterResponse(
                text=cloud_resp.text,
                success=True,
                decision=decision,
                elapsed_seconds=time.monotonic() - t_start,
                cloud_response=cloud_resp,
            )
        except CloudAdapterError as exc:
            raise RouterError(
                f"AUTO routing failed: local=({local_error}), cloud=({exc})"
            ) from exc
