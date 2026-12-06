"""Inference engine for WHIS local model execution.

Provides a high-level ask/generate API that integrates context management,
model selection, model lifecycle management (via ModelLoader and UnloadManager),
and runtime execution (via RuntimeAdapter.generate()).

Architecture:
    InferenceEngine
        ↓
    ContextManager  (builds prompt, enforces context budget)
        ↓
    ModelLoader / UnloadManager  (lifecycle management)
        ↓
    RuntimeAdapter.generate()  (one-shot llama-cli call)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
import logging
import re
import time
from typing import Dict, List, Optional

from app.ai.context import BuiltContext, ContextManager, ContextError, DEFAULT_GENERATION_TOKENS
from app.ai.lifecycle import ModelLifecycleState
from app.ai.loader import (
    ModelAlreadyLoadedError,
    ModelDisabledError,
    ModelLoadError,
    ModelLoader,
)
from app.ai.model_manager import ModelNotFoundError, ModelRegistry
from app.ai.ram_manager import InsufficientMemoryError, RAMManager
from app.ai.runtime import (
    GenerationConfig,
    InferenceResult,
    LlamaCppRuntime,
    RuntimeAdapter,
    RuntimeAdapterError,
    RuntimeInferenceError,
)
from app.ai.unload import UnloadManager
from app.core.exceptions import WHISError

logger = logging.getLogger(__name__)

# Capability-to-server-role mapping for HttpModelClient (persistent server mode)
CAPABILITY_SERVER_ROLE_MAP: Dict[str, str] = {
    "chat": "lfm230m",
    "text_generation": "lfm350m",
    "conversation": "lfm230m",
    "reasoning": "qwen06b",
    "complex_reasoning": "qwen06b",
    "code": "coding",
    "coding": "coding",
    "vision": "vision",
    "ocr": "ocr",
    "embedding": "embeddings",
    "rerank": "reranker",
}
_THINKING_PREFIX = re.compile(
    r"^\s*(?:"
    r"\[start thinking\]|<think>|<analysis>|thinking process\s*:|"
    r"okay,\s*(?:let me|let's)\s+(?:think|process|reason|see|check|look|tackle)\b|"
    r"let me\s+(?:think|process|reason|see|check|look)\b|"
    r"let's\s+(?:think|process|reason|see|check|look)\b|"
    r"the user\s+(?:asks|asked|is asking|wants|wanted|greeted|requested)\b|"
    r"the user['?]s\s+(?:current|latest|previous)\s+(?:query|message|question)\b|"
    r"the current user message\b|"
    r"the instructions?\s+(?:say|says|state|states|tell|tells)\b|"
    r"the user wants me to\b|"
    r"as whis\b|"
    r"i will\s+(?:acknowledge|respond|answer)\b|"
    r"first,?\s*considering\b|"
    r"we need to\s+(?:answer|respond)\b"
    r")",
    re.IGNORECASE,
)

_REASONING_CONTENT = re.compile(
    r"\b(?:reason(?:ing)?|thinking|the user|user query|prompt|let me|"
    r"we need to|considering)\b",
    re.IGNORECASE,
)
_FINAL_ANSWER_HEADER = re.compile(
    r"(?i)\b(?:\*\*)?(?:final answer|final response|response|answer)(?:\*\*)?\s*[:\-]\s*"
)
_FINAL_ANSWER_CLAIM = re.compile(
    r"(?i)\b(?:the )?(?:final )?answer(?:\s+to\s+[^.!?\n]+)?\s+is\s+"
    r"(.{1,120}?)\s*[.!]?\s*$"
)
_BOXED_ANSWER = re.compile(r"\\boxed\{([^{}]+)\}")
_THINKING_END = re.compile(r"</think>|</analysis>|\[/think\]|\[/analysis\]", re.IGNORECASE)
_META_RESPONSE_LINE = re.compile(
    r"^\s*(?:\*{1,2}\s*$|\*?\(?\s*(?:note|internal reasoning|analysis)\s*:|"
    r"\*?\(?\s*no internal reasoning\b|"
    r"\(?\s*since the user requested\b).*$",
    re.IGNORECASE,
)
_SELF_REFERENTIAL_COMMENTARY = re.compile(
    r"(?im)(?:^|(?<=[.!?])\s+)\s*(?:"
    r"however,\s+adhering\b|"
    r"\(?\s*(?:though|but)\s+(?:the )?system\s+(?:says|instructs)\b|"
    r"\(?\s*but\s+to\s+strictly\b|"
    r"\*?\(?\s*per\s+(?:the )?system['’]s\s+instruction\b|"
    r"\(?\s*assuming\s+(?:the )?user\b|"
    r"\(?\s*(?:or\s+simpler|alternatively|another\s+option)\s*[:,]?|"
    r"this\s+(?:adheres|follows|complies)\s+(?:to|with)\b"
    r").*$"
)


# ------------------------------------------------------------------
# Deterministic model capability mapping (no LLM routing)
# ------------------------------------------------------------------

DEFAULT_MODEL_ID: str = "qwen3.5-4b"

CAPABILITY_MODEL_MAP: Dict[str, str] = {
    "chat": "lfm2.5-230m",
    "conversation": "lfm2.5-230m",
    "text_generation": "lfm2.5-350m",
    "reasoning": "qwen3-0.6b",
    "code": "qwen3-coder-30b",
    "coding": "qwen3-coder-30b",
    "vision": "qwen3-vl-4b",
    "ocr": "glm-ocr",
    "embedding": "qwen3-embedding-4b",
}


ROLE_TO_CLI_MODEL_MAP: Dict[str, str] = {
    "lfm230m": "lfm2.5-230m",
    "lfm350m": "lfm2.5-350m",
    "qwen06b": "qwen3-0.6b",
    "primary_conversation": "lfm2.5-230m",
    "lightweight_assistant": "lfm2.5-350m",
    "medium_reasoning": "qwen3-0.6b",
    "assistant": "qwen3.5-4b",
    "agentic": "lfm2.5-thinking-1.2b",
    "coding": "lfm2.5-thinking-1.2b",
    "vision": "qwen3-vl-4b",
    "ocr": "glm-ocr",
    "embeddings": "qwen3-embedding-4b",
    "reranker": "qwen3.5-4b",
}


class InferenceError(WHISError):
    """Base exception for inference engine failures."""

    def __init__(self, message: str, model_id: Optional[str] = None) -> None:
        super().__init__(message)
        self.model_id = model_id


class ModelSelectionError(InferenceError):
    """Raised when no suitable model can be selected."""


class IncompleteResponseError(InferenceError):
    """Raised when bounded recovery still produces no user-facing answer."""


def extract_final_answer(text: str) -> Optional[str]:
    """Extract a separated answer or reject a response containing only reasoning."""
    commentary = _SELF_REFERENTIAL_COMMENTARY.search(text)
    if commentary is not None:
        text = text[:commentary.start()].rstrip()
    text = "\n".join(
        line for line in text.splitlines() if not _META_RESPONSE_LINE.match(line)
    ).strip()
    if not text.strip():
        return None
    thinking_ends = list(_THINKING_END.finditer(text))
    if thinking_ends:
        ans = text[thinking_ends[-1].end():].strip()
        if ans:
            return ans
    if "```" in text:
        return text.strip()
    thinking_starts = list(
        re.finditer(r"\[start thinking\]|<think>|<analysis>", text, re.IGNORECASE)
    )
    if thinking_starts:
        start = thinking_starts[0].end()
        answer_header = _FINAL_ANSWER_HEADER.search(text, start)
        if answer_header is not None:
            return text[answer_header.end():].strip() or None
        final_claims = list(_FINAL_ANSWER_CLAIM.finditer(text, start))
        if final_claims:
            return final_claims[-1].group(1).strip() or None

        # Some local models place the actual answer inside their reasoning,
        # e.g. "Binary search runs in O(log n) time."
        quoted_answers = re.findall(
            r'"([^"\\]{3,240})"',
            text[start:],
        )
        for candidate in reversed(quoted_answers):
            candidate = candidate.strip()
            if (
                candidate
                and not _REASONING_CONTENT.search(candidate)
                and not re.search(
                    r'\b(?:user|instruction|prompt|context|system|assistant)\b',
                    candidate,
                    re.IGNORECASE,
                )
            ):
                return candidate

        final_line = next(
            (line.strip() for line in reversed(text.splitlines()) if line.strip()),
            "",
        )
        if (
            final_line
            and len(final_line) <= 120
            and not _REASONING_CONTENT.search(final_line)
        ):
            return final_line
        return None
    answer_header = _FINAL_ANSWER_HEADER.search(text)
    if answer_header is not None:
        return text[answer_header.end():].strip() or None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) == 1:
        boxed_answer = _BOXED_ANSWER.fullmatch(lines[0])
        if boxed_answer is not None:
            return boxed_answer.group(1).strip() or None
    if len(lines) > 1:
        last_boxed = _BOXED_ANSWER.fullmatch(lines[-1])
        if (
            last_boxed is not None
            and lines[-2].rstrip(".!").strip() == last_boxed.group(1).strip()
        ):
            return lines[-2]
        for line in lines[:-1]:
            claim = _FINAL_ANSWER_CLAIM.search(line)
            if claim is not None:
                claimed_value = claim.group(1).strip().rstrip(".!")
                last_line = lines[-1]
                boxed = _BOXED_ANSWER.fullmatch(last_line)
                if claimed_value == last_line.rstrip(".!") or (
                    boxed is not None and claimed_value == boxed.group(1).strip()
                ):
                    return line
    for line in lines:
        boxed_answers = list(_BOXED_ANSWER.finditer(line))
        without_boxed = _BOXED_ANSWER.sub("", line).strip()
        if (
            boxed_answers
            and without_boxed.rstrip(".!").strip()
            == boxed_answers[-1].group(1).strip()
        ):
            return without_boxed
        claim = _FINAL_ANSWER_CLAIM.search(without_boxed)
        if (
            claim is not None
            and boxed_answers
            and claim.group(1).strip().rstrip(".!") == boxed_answers[-1].group(1).strip()
        ):
            return without_boxed
    if _THINKING_PREFIX.match(text):
        final_claims = list(_FINAL_ANSWER_CLAIM.finditer(text))
        if final_claims:
            return final_claims[-1].group(1).strip() or None

        # Plain self-talk can contain the final answer inside quotes.
        quoted_answers = re.findall(
            r'"([^"\\]{3,240})"',
            text,
        )
        for candidate in reversed(quoted_answers):
            candidate = candidate.strip()
            if (
                candidate
                and not _REASONING_CONTENT.search(candidate)
                and not re.search(
                    r'\b(?:user|instruction|prompt|context|system|assistant)\b',
                    candidate,
                    re.IGNORECASE,
                )
            ):
                return candidate

        final_line = next(
            (line.strip() for line in reversed(text.splitlines()) if line.strip()),
            "",
        )
        if (
            final_line
            and len(final_line) <= 120
            and not _REASONING_CONTENT.search(final_line)
        ):
            return final_line
        return None
    return text.strip()


@dataclass(frozen=True)
class InferenceResponse:
    """Full structured response from a single inference request."""

    text: str
    model_id: str
    success: bool
    elapsed_seconds: float
    load_seconds: float
    inference_seconds: float
    prompt_tokens_estimate: int = 0
    generated_tokens_estimate: int = 0
    model_reused: bool = False
    error: Optional[str] = None

    def __str__(self) -> str:
        return self.text


class InferenceEngine:
    """Orchestrates the full inference lifecycle for WHIS local model queries.

    Integrates ContextManager, ModelLoader, UnloadManager, and RuntimeAdapter
    to deliver a simple ask/generate interface without bypassing Stage 3
    lifecycle ownership.

    Usage::

        engine = InferenceEngine()
        response = engine.ask("What is binary search?")
        print(response.text)
    """

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        runtime: Optional[RuntimeAdapter] = None,
        loader: Optional[ModelLoader] = None,
        unload_manager: Optional[UnloadManager] = None,
        ram_manager: Optional[RAMManager] = None,
        context_manager: Optional[ContextManager] = None,
        generation_tokens: int = DEFAULT_GENERATION_TOKENS,
    ) -> None:
        self.registry: ModelRegistry = registry if registry is not None else ModelRegistry()

        # Build runtime if not provided
        self.runtime: RuntimeAdapter = runtime if runtime is not None else LlamaCppRuntime()

        # Build ram manager if not provided
        self.ram_manager: Optional[RAMManager] = (
            ram_manager
            if ram_manager is not None
            else RAMManager(registry=self.registry)
        )

        # Build loader if not provided
        self.loader: ModelLoader = (
            loader
            if loader is not None
            else ModelLoader(
                registry=self.registry,
                runtime=self.runtime,
                ram_manager=self.ram_manager,
            )
        )

        # Build unload manager if not provided
        self.unload_manager: UnloadManager = (
            unload_manager
            if unload_manager is not None
            else UnloadManager(loader=self.loader, ram_manager=self.ram_manager)
        )

        # Context manager
        self.context_manager: ContextManager = (
            context_manager
            if context_manager is not None
            else ContextManager(generation_tokens=generation_tokens)
        )
        self._http_client = None

    # ------------------------------------------------------------------
    # Model selection
    # ------------------------------------------------------------------

    def select_model_id(
        self,
        explicit_model_id: Optional[str] = None,
        capability: Optional[str] = None,
    ) -> str:
        """Return the model ID to use for an inference request.

        Priority:
        1. explicit_model_id if provided.
        2. Capability mapping lookup if capability provided.
        3. DEFAULT_MODEL_ID fallback.
        """
        if explicit_model_id:
            # Map logical server roles to CLI model IDs if necessary
            mapped = ROLE_TO_CLI_MODEL_MAP.get(explicit_model_id.lower().strip())
            chosen = mapped if mapped else explicit_model_id
            if self.loader.ram_manager is not None:
                try:
                    safety = self.loader.ram_manager.evaluate_safety(chosen)
                    if safety.decision.value == "UNSAFE":
                        logger.warning(
                            "Model '%s' is UNSAFE under current RAM. Falling back to 'lfm2.5-thinking-1.2b'.",
                            chosen,
                        )
                        return "lfm2.5-thinking-1.2b"
                except Exception:
                    pass
            return chosen
        if capability:
            return CAPABILITY_MODEL_MAP.get(capability.lower(), DEFAULT_MODEL_ID)
        return DEFAULT_MODEL_ID

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        capability: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        check_ram: bool = True,
        allow_warning: bool = True,
        use_server: bool = False,
    ) -> InferenceResponse:
        """Run a full inference request through the local model subsystem.

        Steps:
        1. Select model (explicit → capability → default).
        2. Build and validate context prompt (ContextManager).
        3. Ensure model is loaded (reuse active or switch via UnloadManager).
        4. Run one-shot inference (RuntimeAdapter.generate).
        5. Return structured InferenceResponse.

        Args:
            prompt: User instruction or question.
            model_id: Explicit model override (skips capability mapping).
            system_prompt: Optional system instruction prepended to context.
            capability: Hint for capability-based model selection.
            config: GenerationConfig for max_new_tokens, temperature, etc.
            check_ram: Whether to enforce RAM safety check before loading.
            allow_warning: Whether to allow RAM WARNING state at load time.
            use_server: If True, executes via persistent llama-server HTTP endpoint
                        managed by ModelManagerServerAdapter instead of CLI runtime.

        Returns:
            InferenceResponse with text, timing, and metadata.

        Raises:
            ContextError: If prompt is invalid or causes context overflow.
            InferenceError: On model selection, load, or runtime failure.
        """
        if not prompt or not prompt.strip():
            raise ContextError("prompt must not be empty")

        if use_server:
            return self._generate_via_server(
                prompt=prompt,
                model_id=model_id,
                system_prompt=system_prompt,
                capability=capability,
                config=config,
            )

        t_total_start = time.monotonic()

        # 1. Select target model
        target_id = self.select_model_id(model_id, capability)

        # Validate model exists before proceeding
        try:
            model_def = self.registry.get(target_id)
        except ModelNotFoundError as exc:
            raise InferenceError(
                f"Cannot run inference: model '{target_id}' is not registered.",
                model_id=target_id,
            ) from exc

        # 2. Build context prompt
        built_context = self.context_manager.build(
            user_prompt=prompt,
            model_id=target_id,
            model_context_tokens=model_def.default_context,
            system_prompt=system_prompt,
        )

        # 3. Ensure target model is loaded (reuse or switch)
        load_seconds, model_reused = self._ensure_model_loaded(
            target_id,
            check_ram=check_ram,
            allow_warning=allow_warning,
        )

        # 4. Run inference through RuntimeAdapter
        t_inf_start = time.monotonic()
        try:
            inference_result = self.runtime.generate(
                model=model_def,
                prompt=built_context.prompt,
                config=config,
            )
        except RuntimeInferenceError as exc:
            inference_seconds = time.monotonic() - t_inf_start
            total_seconds = time.monotonic() - t_total_start
            raise InferenceError(
                f"Inference failed for model '{target_id}': {exc}",
                model_id=target_id,
            ) from exc
        except RuntimeAdapterError as exc:
            raise InferenceError(
                f"Runtime error during inference for '{target_id}': {exc}",
                model_id=target_id,
            ) from exc

        response_text = extract_final_answer(inference_result.text)
        if response_text is None:
            recovery_config = replace(
                config or GenerationConfig(),
                max_new_tokens=max(256, config.max_new_tokens if config else 0),
                reasoning=False,
                reasoning_budget=0,
            )
            recovery_context = self.context_manager.build(
                user_prompt=(
                    f"{prompt.strip()}\n\n"
                    "Answer with only the final answer. Do not include reasoning."
                ),
                model_id=target_id,
                model_context_tokens=model_def.default_context,
                system_prompt=(
                    f"{system_prompt.strip()} "
                    if system_prompt and system_prompt.strip()
                    else ""
                )
                + "Provide only the final answer. Do not include internal reasoning.",
            )
            try:
                inference_result = self.runtime.generate(
                    model=model_def,
                    prompt=recovery_context.prompt,
                    config=recovery_config,
                )
            except RuntimeInferenceError as exc:
                raise InferenceError(
                    f"Recovery inference failed for model '{target_id}': {exc}",
                    model_id=target_id,
                ) from exc
            except RuntimeAdapterError as exc:
                raise InferenceError(
                    f"Runtime error during recovery for '{target_id}': {exc}",
                    model_id=target_id,
                ) from exc
            response_text = extract_final_answer(inference_result.text)
            if response_text is None:
                raise IncompleteResponseError(
                    "Model did not produce a final answer after one bounded recovery attempt.",
                    model_id=target_id,
                )

        inference_seconds = time.monotonic() - t_inf_start
        total_seconds = time.monotonic() - t_total_start

        logger.info(
            "InferenceEngine: completed request for model '%s' in %.2fs "
            "(load=%.2fs, inference=%.2fs).",
            target_id,
            total_seconds,
            load_seconds,
            inference_seconds,
        )

        return InferenceResponse(
            text=response_text,
            model_id=target_id,
            success=True,
            elapsed_seconds=total_seconds,
            load_seconds=load_seconds,
            inference_seconds=inference_seconds,
            prompt_tokens_estimate=inference_result.prompt_tokens_estimate,
            generated_tokens_estimate=inference_result.generated_tokens_estimate,
            model_reused=model_reused,
        )

    def ask(
        self,
        question: str,
        model_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        capability: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        use_server: bool = False,
    ) -> InferenceResponse:
        """Convenience wrapper around generate() for simple question-answer requests.

        Args:
            question: The user question or instruction.
            model_id: Explicit model override.
            system_prompt: Optional system instruction.
            capability: Hint for deterministic model selection.
            config: GenerationConfig override.
            use_server: If True, executes via persistent HTTP server.

        Returns:
            InferenceResponse with text and metadata.
        """
        return self.generate(
            prompt=question,
            model_id=model_id,
            system_prompt=system_prompt,
            capability=capability,
            config=config,
            use_server=use_server,
        )

    def _get_http_client(self):
        """Lazy-instantiate HttpModelClient."""
        if self._http_client is None:
            from app.ai.http_client import HttpModelClient
            self._http_client = HttpModelClient()
        return self._http_client

    def _map_to_server_role(self, model_id: Optional[str], capability: Optional[str]) -> str:
        """Map model_id or capability to registered model_registry.json role key."""
        if model_id:
            # If caller passed a direct role key (e.g. "assistant", "coding")
            cleaned = model_id.lower().strip()
            if cleaned in {"assistant", "coding", "agentic", "vision", "ocr", "embeddings", "reranker"}:
                return cleaned
            if cleaned in {"lfm230m", "lfm2.5-230m", "lfm2.5-230m.gguf"}:
                return "lfm230m"
            if cleaned in {"lfm350m", "lfm2.5-350m", "lfm2.5-350m.gguf"}:
                return "lfm350m"
            if cleaned in {"qwen06b", "qwen3-0.6b", "qwen3-0.6b.gguf"}:
                return "qwen06b"
            # Map legacy CLI model names to server roles
            if "coder" in cleaned or "coding" in cleaned:
                return "coding"
            if "thinking" in cleaned or "k2" in cleaned or "horizon" in cleaned:
                return "agentic"
            if "vl" in cleaned or "vision" in cleaned:
                return "vision"
            if "ocr" in cleaned:
                return "ocr"
            if "embed" in cleaned:
                return "embeddings"
            if "rerank" in cleaned:
                return "reranker"
            return "assistant"
        if capability:
            return CAPABILITY_SERVER_ROLE_MAP.get(capability.lower().strip(), "assistant")
        return "assistant"

    def _generate_via_server(
        self,
        prompt: str,
        model_id: Optional[str],
        system_prompt: Optional[str],
        capability: Optional[str],
        config: Optional[GenerationConfig],
    ) -> InferenceResponse:
        """Execute chat inference via persistent llama-server HTTP endpoint."""
        t_start = time.monotonic()
        server_role = self._map_to_server_role(model_id, capability)

        messages = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        temp = config.temperature if config and config.temperature is not None else 0.7
        max_tokens = config.max_new_tokens if config and config.max_new_tokens is not None else 512
        stop_seqs = config.stop_sequences if config and config.stop_sequences else None
        timeout = config.timeout if config and config.timeout is not None else 60.0

        client = self._get_http_client()
        try:
            http_resp = client.chat_completion(
                messages=messages,
                model_role=server_role,
                temperature=temp,
                max_tokens=max_tokens,
                stop=stop_seqs,
                timeout=timeout,
            )
        except Exception as exc:
            logger.error("HTTP server inference failed for role '%s': %s", server_role, exc)
            raise InferenceError(
                f"Server inference failed for model role '{server_role}': {exc}",
                model_id=server_role,
            ) from exc

        elapsed = time.monotonic() - t_start
        cleaned_text = extract_final_answer(http_resp.text) or http_resp.text.strip()

        return InferenceResponse(
            text=cleaned_text,
            model_id=(
                "assistant"
                if capability == "chat" and server_role == "lfm230m"
                else server_role
            ),
            success=True,
            elapsed_seconds=elapsed,
            load_seconds=0.0,
            inference_seconds=http_resp.elapsed_seconds,
            prompt_tokens_estimate=http_resp.prompt_tokens,
            generated_tokens_estimate=http_resp.completion_tokens,
            model_reused=True,
        )

    # ------------------------------------------------------------------
    # Internal lifecycle helpers
    # ------------------------------------------------------------------

    def _ensure_model_loaded(
        self,
        target_model_id: str,
        check_ram: bool = True,
        allow_warning: bool = True,
    ) -> tuple[float, bool]:
        """Ensure the target model is loaded and active.

        Returns:
            (load_seconds, model_reused) tuple.
        """
        t_load_start = time.monotonic()

        # Case 1: Target model already active → reuse
        if self.loader.is_loaded(target_model_id):
            load_seconds = time.monotonic() - t_load_start
            logger.debug("InferenceEngine: reusing active model '%s'.", target_model_id)
            return load_seconds, True

        # Case 2: Different model active → unload it first
        if self.loader.is_loaded():
            active_id = self.loader._loaded_model_id
            logger.info(
                "InferenceEngine: switching from '%s' to '%s'.",
                active_id,
                target_model_id,
            )
            result = self.unload_manager.unload_current(
                reason=f"Switching to model '{target_model_id}'"
            )
            if not result.success:
                raise InferenceError(
                    f"Cannot switch to model '{target_model_id}': "
                    f"failed to unload active model '{active_id}': {result.reason}",
                    model_id=target_model_id,
                )

        # Case 3: No model active → load target
        try:
            self.loader.load(
                target_model_id,
                check_ram=check_ram,
                allow_warning=allow_warning,
            )
        except ModelNotFoundError as exc:
            raise InferenceError(str(exc), model_id=target_model_id) from exc
        except ModelDisabledError as exc:
            raise InferenceError(str(exc), model_id=target_model_id) from exc
        except InsufficientMemoryError as exc:
            if target_model_id != "lfm2.5-thinking-1.2b":
                logger.warning(
                    "InsufficientMemoryError for '%s': %s. Retrying with fallback 'lfm2.5-thinking-1.2b'.",
                    target_model_id,
                    exc,
                )
                try:
                    self.loader.load("lfm2.5-thinking-1.2b", check_ram=check_ram, allow_warning=allow_warning)
                    load_seconds = time.monotonic() - t_load_start
                    return load_seconds, False
                except Exception:
                    pass
            raise InferenceError(str(exc), model_id=target_model_id) from exc
        except ModelLoadError as exc:
            raise InferenceError(str(exc), model_id=target_model_id) from exc

        load_seconds = time.monotonic() - t_load_start
        return load_seconds, False

    def unload(self) -> None:
        """Unload any currently active model through UnloadManager."""
        if self.loader.is_loaded():
            self.unload_manager.unload_current(reason="InferenceEngine explicit unload")

    @property
    def active_model_id(self) -> Optional[str]:
        """Return the currently loaded model ID, or None."""
        return self.loader._loaded_model_id if self.loader.is_loaded() else None

    @property
    def is_model_loaded(self) -> bool:
        """Return True if any model is currently loaded and ready."""
        return self.loader.is_loaded()
