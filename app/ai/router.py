"""ModelRouter — provider-neutral intelligent routing for WHIS.

Decides whether an inference request should be served by the local model
(InferenceEngine) or an optional cloud provider (CloudAdapter).

Routing policies:
    LOCAL   – always use local model, never cloud.
    CLOUD   – always use cloud adapter (raises if unavailable).
    AUTO    – prefer local; fall back to cloud if local fails and cloud is available.
    FAST    – always local; selects the fastest/smallest capable local model.
    PRIVATE – always local; cloud is explicitly forbidden even if available.
    BEST    – cloud first for quality; falls back to local if cloud is unavailable or fails.
    AGENT   – AUTO with deterministic capability routing for Agent tasks.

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
import re
import time
from typing import Any, List, Optional
from threading import RLock

from app.ai.cloud import (
    CloudAdapter,
    CloudAdapterError,
    CloudNotConfiguredError,
    CloudProviderUnavailableError,
    CloudResponse,
    NullCloudAdapter,
)
from app.ai.inference import InferenceEngine, InferenceError, InferenceResponse
from app.ai.runtime import GenerationConfig
from app.core.exceptions import WHISError

logger = logging.getLogger(__name__)
_SIMPLE_ARITHMETIC = re.compile(
    r"(?<![\w.])-?\d+(?:\s*[+\-*/x×÷]\s*-?\d+)+(?![\w.])",
    re.IGNORECASE,
)
_SIMPLE_FACT_START = re.compile(
    r"^(?:what is|who is|where is|when was|how many|how much|"
    r"what are|define|meaning of|capital of)\b",
    re.IGNORECASE,
)
_SIMPLE_COMMAND_START = re.compile(
    r"^(?:say|tell me|repeat|list|show|convert)\b",
    re.IGNORECASE,
)

INSTANT_REQUEST_RE = re.compile(
    r"^(?:hi|hey|hello|good\s+(?:morning|afternoon|evening)|"
    r"thanks?|thank\s+you|goodbye|bye|see\s+you|how\s+are\s+you)[.! ]*$",
    re.IGNORECASE,
)
ENGINEERING_REQUEST_RE = re.compile(
    r"\b(?:workspace|repository|repo|codebase|my\s+(?:authentication|python|multiprocessing|"
    r"[a-z_]+)\s+(?:module|code|file)|authentication\s+module|"
    r"fix\s+(?:my|the|this)|implement\s+(?:in|on|for)?\s*(?:my|the|this|a)?\s*(?:workspace|codebase|module|file)|"
    r"modify\s+(?:my|the|this)|refactor\s+(?:my|the|this)|debug\s+(?:my|the|this)|"
    r"add\s+file|create\s+(?:a\s+)?(?:python\s+)?file|write\s+(?:to\s+)?(?:a\s+)?file|"
    r"edit\s+(?:the\s+)?file|analyz(?:e|ing)\s+(?:my|this|the)\s+(?:workspace|repository|repo|codebase|module|file)|"
    r"inspect\s+(?:my|this|the)\s+(?:workspace|repository|repo|codebase)|run\s+tests?|git)\b",
    re.IGNORECASE,
)
MEDIUM_REQUEST_RE = re.compile(
    r"\b(?:multi[- ]?step|difference\s+between|multiprocessing|multithreading|"
    r"algorithm|python|programming|decorator|calculation|"
    r"mathemat(?:ics|ical)|structured)\b",
    re.IGNORECASE,
)
LIGHT_REQUEST_RE = re.compile(
    r"\b(?:explain|define|definition|summarize|summary|what\s+is|who\s+is|"
    r"meaning\s+of|tell\s+me|describe)\b",
    re.IGNORECASE,
)
ADVANCED_REQUEST_RE = re.compile(
    r"\b(?:distributed|partition|recovery|architecture|multi[- ]?file|"
    r"authentication|security|complex|production|optimiz(?:e|ing)|"
    r"advanced|root\s+cause)\b",
    re.IGNORECASE,
)


def classify_request(prompt: str) -> dict[str, str]:
    """Deterministically classify ordinary requests before model inference."""
    cleaned = re.sub(r"\s+", " ", (prompt or "").strip())
    if not cleaned:
        return {"level": "specialized", "model_id": "engineering", "reason": "empty request"}
    if ENGINEERING_REQUEST_RE.search(cleaned):
        return {"level": "specialized", "model_id": "qwen3-coder-30b", "reason": "engineering or workspace task"}
    if INSTANT_REQUEST_RE.fullmatch(cleaned):
        return {"level": "instant", "model_id": "lfm2.5-230m", "reason": "deterministic greeting or acknowledgement"}
    if ADVANCED_REQUEST_RE.search(cleaned) or len(cleaned.split()) > 24:
        return {"level": "advanced", "model_id": "qwen3.5-4b", "reason": "complex technical or detailed request"}
    if MEDIUM_REQUEST_RE.search(cleaned):
        return {"level": "medium", "model_id": "qwen3-0.6b", "reason": "moderate reasoning or programming request"}
    if LIGHT_REQUEST_RE.search(cleaned):
        return {"level": "light", "model_id": "lfm2.5-350m", "reason": "simple or lightweight request"}
    if len(cleaned.split()) <= 12:
        return {"level": "instant", "model_id": "lfm2.5-230m", "reason": "short conversational request"}
    return {"level": "advanced", "model_id": "qwen3.5-4b", "reason": "default capable local model"}


def is_simple_fast_request(prompt: str) -> bool:
    """Recognize short, low-complexity requests suitable for the local fast model."""
    cleaned = re.sub(r"(?im)^\s*/no_think\s*$", "", prompt).strip().strip("?.! ")
    if not cleaned:
        return False
    if _SIMPLE_ARITHMETIC.search(cleaned):
        return True
    normalized = re.sub(r"\s+", " ", cleaned).lower()
    words = normalized.split()
    if len(words) > 12 or len(normalized) > 100:
        return False
    if normalized in {
        "hi", "hello", "hey", "good morning", "good afternoon",
        "good evening", "thanks", "thank you", "goodbye", "bye",
    }:
        return True
    if _SIMPLE_FACT_START.match(normalized):
        return True
    return _SIMPLE_COMMAND_START.match(normalized) is not None and len(words) <= 7


# ──────────────────────────────────────────────────────────────────────────────
# Types
# ──────────────────────────────────────────────────────────────────────────────

class RoutingPolicy(str, Enum):
    """Routing decision policy."""

    LOCAL   = "local"    # Always use local model.
    CLOUD   = "cloud"    # Always use cloud (fail hard if unavailable).
    AUTO    = "auto"     # Local first; cloud fallback on local failure.
    FAST    = "fast"     # Always local; prefers smallest/fastest model.
    PRIVATE = "private"  # Always local; cloud is EXPLICITLY forbidden.
    BEST    = "best"     # Cloud first for quality; local fallback.
    AGENT   = "agent"    # AUTO with deterministic capability routing.


class RouterError(WHISError):
    """Raised when routing fails on all available backends."""


class PrivacyViolationError(RouterError):
    """Raised when PRIVATE policy would have sent data to cloud."""


# ──────────────────────────────────────────────────────────────────────────────
# Deterministic router-level capability → (model_id, routing_hint) map
# ──────────────────────────────────────────────────────────────────────────────

# Maps capability string → (local_model_id, preferred_policy)
# "complex_reasoning" prefers cloud when configured.
ROUTER_CAPABILITY_MAP: dict[str, tuple[str, RoutingPolicy]] = {
    "chat":             ("lfm2.5-230m",          RoutingPolicy.LOCAL),
    "conversation":     ("lfm2.5-230m",          RoutingPolicy.LOCAL),
    "fast_reasoning":   ("lfm2.5-thinking-1.2b",  RoutingPolicy.LOCAL),
    "code":             ("qwen3-coder-30b",        RoutingPolicy.LOCAL),
    "coding":           ("qwen3-coder-30b",        RoutingPolicy.LOCAL),
    "vision":           ("qwen3-vl-4b",            RoutingPolicy.LOCAL),
    "ocr":              ("glm-ocr",                RoutingPolicy.LOCAL),
    "complex_reasoning":("qwen3.5-4b",            RoutingPolicy.AUTO),  # cloud when available
}


def resolve_capability(
    capability: str,
    cloud_available: bool = False,
) -> tuple[str, RoutingPolicy]:
    """Return (local_model_id, effective_policy) for a capability string.

    For capabilities that prefer cloud (e.g. complex_reasoning), returns
    RoutingPolicy.AUTO when cloud is available, LOCAL otherwise.
    """
    entry = ROUTER_CAPABILITY_MAP.get(capability.lower())
    if entry is None:
        return ("qwen3.5-4b", RoutingPolicy.LOCAL)
    model_id, preferred_policy = entry
    if preferred_policy == RoutingPolicy.AUTO and not cloud_available:
        return (model_id, RoutingPolicy.LOCAL)
    return (model_id, preferred_policy)


@dataclass
class RouteDecision:
    """Record of where a request was routed and why."""

    backend: str               # "local" or "cloud"
    policy: RoutingPolicy
    reason: str
    model_id: Optional[str] = None
    fallback_used: bool = False
    level: Optional[str] = None
    fallback_chain: list[str] = field(default_factory=list)
    escalation_reason: Optional[str] = None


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


def is_poor_quality_response(text: str) -> bool:
    """Conservative quality checks for bounded escalation."""
    if not text or not text.strip():
        return True
    cleaned = re.sub(r"\s+", " ", text.strip())
    if len(cleaned) < 12:
        return False
    words = cleaned.lower().split()
    if len(words) >= 12:
        if len(set(words[-20:])) <= 4:
            return True
    incomplete_markers = (
        "the answer is", "let me think", "[start thinking]",
        "<think>", "<analysis>",
    )
    lower = cleaned.lower()
    if lower.startswith(incomplete_markers) and len(cleaned) < 80:
        return True
    return False


def quality_failure_reason(text: str) -> Optional[str]:
    """Return a specific, observable reason for a bounded quality escalation."""
    if not text or not text.strip():
        return "empty_output"
    cleaned = re.sub(r"\s+", " ", text.strip())
    lower = cleaned.lower()
    if lower.startswith(("[start thinking]", "<think>", "<analysis>", "okay,", "let me think")):
        return "leaked_reasoning"
    words = cleaned.lower().split()
    if len(words) >= 12 and len(set(words[-20:])) <= 4:
        return "repetitive_output"
    if is_poor_quality_response(cleaned):
        return "truncated_or_incomplete_output"
    return None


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
        policy:             Default routing policy.
        prefer_local_below_chars: AUTO policy only — prompts above this
                            character count are considered for cloud routing.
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
        self._routing_lock = RLock()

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
        strict_manual: bool = False,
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

        if strict_manual:
            if not model_id:
                raise RouterError("Strict manual mode requires an explicit model_id.")
            t_start = time.monotonic()
            try:
                local_response = self.engine.generate(
                    prompt=prompt,
                    model_id=model_id,
                    system_prompt=system_prompt,
                    capability=capability,
                    **kwargs,
                )
            except InferenceError as exc:
                raise RouterError(
                    f"Selected model '{model_id}' failed; strict manual mode does not fall back: {exc}"
                ) from exc
            return RouterResponse(
                text=local_response.text,
                success=True,
                decision=RouteDecision(
                    backend="local",
                    policy=RoutingPolicy.PRIVATE,
                    reason="Strict manual model selection: no automatic fallback.",
                    model_id=model_id,
                    fallback_chain=[model_id],
                    fallback_used=False,
                ),
                elapsed_seconds=time.monotonic() - t_start,
                local_response=local_response,
            )

        active_policy = policy if policy is not None else self.policy
        t_start = time.monotonic()
        request_route = classify_request(prompt)
        if model_id is None and capability in (None, "chat", "conversation"):
            model_id = request_route["model_id"]
            logger.info(
                "ModelRouter: level=%s selected=%s reason=%s",
                request_route["level"],
                model_id,
                request_route["reason"],
            )
            if "config" not in kwargs or kwargs["config"] is None:
                if model_id == "lfm2.5-230m":
                    kwargs["config"] = GenerationConfig(
                        max_new_tokens=128,
                        reasoning=False,
                        reasoning_budget=0,
                    )
                elif model_id in {"lfm2.5-350m", "qwen3-0.6b"}:
                    kwargs["config"] = GenerationConfig(
                        max_new_tokens=256,
                        temperature=0.2,
                        reasoning=False,
                        reasoning_budget=0,
                    )
        simple_fast = (
            active_policy == RoutingPolicy.AUTO
            and model_id is None
            and capability in (None, "chat", "conversation")
            and is_simple_fast_request(prompt)
        )
        if simple_fast:
            model_id = "lfm2.5-thinking-1.2b"
        capability_policy = RoutingPolicy.LOCAL
        if capability:
            check_capability_cloud = (
                capability.lower() == "complex_reasoning"
                and active_policy in {RoutingPolicy.AUTO, RoutingPolicy.AGENT}
            )
            capability_model, capability_policy = resolve_capability(
                capability,
                cloud_available=(
                    self.cloud.is_available() if check_capability_cloud else False
                ),
            )
            if model_id is None:
                model_id = capability_model
        if "config" not in kwargs or kwargs["config"] is None:
            if model_id == "lfm2.5-thinking-1.2b":
                kwargs["config"] = GenerationConfig(
                    max_new_tokens=256,
                    reasoning=False,
                    reasoning_budget=0,
                )
            elif model_id == "qwen3.5-4b":
                kwargs["config"] = GenerationConfig(
                    max_new_tokens=384,
                    reasoning=False,
                    reasoning_budget=0,
                )

        # PRIVATE: hard guard — cloud must never be called.
        if active_policy == RoutingPolicy.PRIVATE:
            return self._route_local(
                prompt=prompt,
                model_id=model_id,
                system_prompt=system_prompt,
                capability=capability,
                t_start=t_start,
                reason="Policy=PRIVATE: local only; cloud forbidden.",
                decision_policy=RoutingPolicy.PRIVATE,
                **kwargs,
            )

        # FAST: local, smallest capable model (use capability map, stay local).
        if active_policy == RoutingPolicy.FAST:
            if model_id is None:
                model_id = "lfm2.5-230m"
            return self._route_local(
                prompt=prompt,
                model_id=model_id,
                system_prompt=system_prompt,
                capability=capability,
                t_start=t_start,
                reason="Policy=FAST: local model for minimum latency.",
                decision_policy=RoutingPolicy.FAST,
                **kwargs,
            )

        # BEST: cloud first; local fallback.
        if active_policy == RoutingPolicy.BEST:
            if self.cloud.is_available():
                try:
                    return self._route_cloud(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        cloud_model_id=cloud_model_id,
                        max_tokens=max_tokens,
                        t_start=t_start,
                        reason="Policy=BEST: cloud preferred for quality.",
                        decision_policy=RoutingPolicy.BEST,
                    )
                except RouterError as exc:
                    logger.warning("Policy=BEST cloud request failed; using local: %s", exc)
            return self._route_local(
                prompt=prompt,
                model_id=model_id,
                system_prompt=system_prompt,
                capability=capability,
                t_start=t_start,
                reason="Policy=BEST: cloud unavailable or failed; falling back to local.",
                decision_policy=RoutingPolicy.BEST,
                **kwargs,
            )

        # AGENT: AUTO with deterministic capability routing.
        if active_policy == RoutingPolicy.AGENT:
            if capability_policy == RoutingPolicy.AUTO and self.cloud.is_available():
                try:
                    return self._route_cloud(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        cloud_model_id=cloud_model_id,
                        max_tokens=max_tokens,
                        t_start=t_start,
                        reason=f"Policy=AGENT: capability '{capability}' prefers cloud.",
                        decision_policy=RoutingPolicy.AGENT,
                    )
                except RouterError as exc:
                    logger.warning("AGENT cloud request failed; using local: %s", exc)
                    return self._route_local(
                        prompt=prompt,
                        model_id=model_id,
                        system_prompt=system_prompt,
                        capability=capability,
                        t_start=t_start,
                        reason=f"Policy=AGENT: cloud request failed; local fallback for '{capability}'.",
                        decision_policy=RoutingPolicy.AGENT,
                        **kwargs,
                    )
            if capability:
                return self._route_local(
                    prompt=prompt,
                    model_id=model_id,
                    system_prompt=system_prompt,
                    capability=capability,
                    t_start=t_start,
                    reason=f"Policy=AGENT: capability '{capability}' → local model '{model_id}'.",
                    decision_policy=RoutingPolicy.AGENT,
                    **kwargs,
                )
            # Fall through to AUTO behaviour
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

        if active_policy == RoutingPolicy.AUTO and capability_policy == RoutingPolicy.AUTO:
            if self.cloud.is_available():
                try:
                    return self._route_cloud(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        cloud_model_id=cloud_model_id,
                        max_tokens=max_tokens,
                        t_start=t_start,
                        reason=f"AUTO: capability '{capability}' prefers cloud.",
                        decision_policy=RoutingPolicy.AUTO,
                    )
                except RouterError as exc:
                    logger.warning("AUTO capability cloud request failed; using local: %s", exc)
                    return self._route_local(
                        prompt=prompt,
                        model_id=model_id,
                        system_prompt=system_prompt,
                        capability=capability,
                        t_start=t_start,
                        reason=f"AUTO: cloud request failed; local fallback for '{capability}'.",
                        decision_policy=RoutingPolicy.AUTO,
                        **kwargs,
                    )
            return self._route_local(
                prompt=prompt,
                model_id=model_id,
                system_prompt=system_prompt,
                capability=capability,
                t_start=t_start,
                reason=f"AUTO: cloud unavailable; local fallback for '{capability}'.",
                decision_policy=RoutingPolicy.AUTO,
                **kwargs,
            )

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

        # AUTO (default): apply length heuristic then try local first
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

    def ask_agent(
        self,
        prompt: str,
        capability: Optional[str] = None,
        system_prompt: Optional[str] = None,
        **kwargs: Any,
    ) -> RouterResponse:
        """Integration hook for Stage 8 Agent execution.

        Routes using AGENT policy so the agent benefits from deterministic
        capability mapping without needing to know router internals.

        Args:
            prompt:        Agent task or question.
            capability:    Optional capability hint (e.g. 'chat', 'code', 'vision').
            system_prompt: Optional system instruction.
            **kwargs:      Forwarded to local InferenceEngine.generate().

        Returns:
            RouterResponse from the appropriate backend.
        """
        return self.route(
            prompt=prompt,
            capability=capability,
            system_prompt=system_prompt,
            policy=RoutingPolicy.AGENT,
            **kwargs,
        )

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
        decision_policy: RoutingPolicy = RoutingPolicy.LOCAL,
        **kwargs: Any,
    ) -> RouterResponse:
        decision = RouteDecision(
            backend="local",
            policy=decision_policy,
            reason=reason,
        )
        attempted: list[str] = []
        fallback_chain = (
            [model_id]
            if model_id
            else ["lfm2.5-230m", "lfm2.5-350m", "qwen3-0.6b", "qwen3.5-4b"]
        )
        if model_id == "lfm2.5-230m":
            fallback_chain = ["lfm2.5-230m", "lfm2.5-350m", "qwen3-0.6b", "qwen3.5-4b"]
        elif model_id == "lfm2.5-350m":
            fallback_chain = ["lfm2.5-350m", "qwen3-0.6b", "qwen3.5-4b"]
        elif model_id == "qwen3-0.6b":
            fallback_chain = ["qwen3-0.6b", "qwen3.5-4b", "lfm2.5-thinking-1.2b"]

        # Remove duplicate and unregistered candidates, preserving one bounded chain.
        deduplicated: list[str] = []
        for candidate in fallback_chain:
            if candidate in deduplicated:
                continue
            if candidate in {
                "assistant", "agentic", "coding", "vision", "ocr",
                "embeddings", "reranker",
            }:
                deduplicated.append(candidate)
                continue
            try:
                if hasattr(self.engine, "registry"):
                    self.engine.registry.get(candidate)
            except Exception:
                continue
            deduplicated.append(candidate)
        fallback_chain = deduplicated

        last_error: Optional[InferenceError] = None
        for candidate in fallback_chain:
            attempted.append(candidate)
            try:
                local_resp = self.engine.generate(
                    prompt=prompt,
                    model_id=candidate,
                    system_prompt=system_prompt,
                    capability=capability,
                    **kwargs,
                )
                if (
                    candidate in {"lfm2.5-230m", "lfm2.5-350m", "qwen3-0.6b"}
                    and quality_failure_reason(local_resp.text) is not None
                    and candidate != fallback_chain[-1]
                ):
                    failure_reason = quality_failure_reason(local_resp.text)
                    logger.warning(
                        "ModelRouter: poor-quality response from '%s' (%s); escalating within local fallback chain.",
                        candidate,
                        failure_reason,
                    )
                    decision.escalation_reason = failure_reason
                    continue
                decision.model_id = candidate
                decision.fallback_chain = attempted
                decision.fallback_used = len(attempted) > 1
                return RouterResponse(
                    text=local_resp.text,
                    success=True,
                    decision=decision,
                    elapsed_seconds=time.monotonic() - t_start,
                    local_response=local_resp,
                )
            except InferenceError as exc:
                last_error = exc
                logger.warning(
                    "ModelRouter: local model '%s' failed; trying fallback chain %s",
                    candidate,
                    attempted,
                )

        raise RouterError(
            f"Local inference failed for fallback chain {attempted}: {last_error}"
        ) from last_error

    def _route_cloud(
        self,
        prompt: str,
        system_prompt: Optional[str],
        cloud_model_id: Optional[str],
        max_tokens: int,
        t_start: float,
        reason: str,
        fallback_used: bool = False,
        decision_policy: Optional[RoutingPolicy] = None,
    ) -> RouterResponse:
        if not self.cloud.is_available():
            elapsed = time.monotonic() - t_start
            raise RouterError(
                "Policy=CLOUD requested but no cloud adapter is configured or available."
            )
        decision = RouteDecision(
            backend="cloud",
            policy=decision_policy or (
                RoutingPolicy.CLOUD if not fallback_used else RoutingPolicy.AUTO
            ),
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
