"""UI-facing application facade over existing WHIS backend services."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import threading
from typing import Callable, Optional

from app.ai.cloud import CloudAdapter, NullCloudAdapter, OpenAIAdapter
from app.ai.inference import extract_final_answer
from app.ai.router import ModelRouter, RouterError, RoutingPolicy
from app.agents.assistant import AssistantAgent
from app.audio import AudioManager, SpeechResult, SpeechSynthesisResult
from app.memory.manager import MemoryManager
from app.memory.models import MemoryRecord
from app.ui.settings import UISettings, UISettingsStore

logger = logging.getLogger(__name__)
_ASSISTANT_TURN = re.compile(r"(?im)^\s*Assistant:\s*")
_NO_FINAL_ANSWER = "The model returned internal reasoning without a separate final answer."


def sanitize_assistant_text(text: str) -> str:
    """Remove echoed prompt turns and return only an extracted final answer."""
    text = text.strip()
    if text.lower().startswith("user:"):
        assistant_turns = list(_ASSISTANT_TURN.finditer(text))
        if assistant_turns:
            text = text[assistant_turns[-1].end():].strip()

    return extract_final_answer(text) or _NO_FINAL_ANSWER


@dataclass(frozen=True)
class ChatReply:
    text: str
    backend: str
    model_id: Optional[str]
    elapsed_seconds: float
    success: bool = True
    activities: tuple[str, ...] = ()
    requires_confirmation: bool = False


@dataclass(frozen=True)
class MemorySummary:
    total: int
    records: tuple[MemoryRecord, ...]


class WHISApplication:
    """Expose chat, agent, audio, memory, and settings to the desktop UI."""

    def __init__(
        self,
        router: Optional[ModelRouter] = None,
        memory_manager: Optional[MemoryManager] = None,
        audio_manager: Optional[AudioManager] = None,
        agent: Optional[AssistantAgent] = None,
        settings_store: Optional[UISettingsStore] = None,
        cloud_adapter: Optional[CloudAdapter] = None,
    ) -> None:
        self.settings_store = settings_store if settings_store is not None else UISettingsStore()
        self.settings = self.settings_store.load()
        self._configured_cloud: CloudAdapter
        if cloud_adapter is not None:
            self._configured_cloud = cloud_adapter
        elif router is not None:
            self._configured_cloud = router.cloud
        else:
            self._configured_cloud = OpenAIAdapter()
        self.router = router if router is not None else ModelRouter(
            cloud_adapter=self._configured_cloud,
        )
        self.memory_manager = (
            memory_manager if memory_manager is not None else MemoryManager()
        )
        self.audio_manager = audio_manager if audio_manager is not None else AudioManager()
        self.agent = agent if agent is not None else AssistantAgent(
            memory_manager=self.memory_manager,
            model_router=self.router,
        )
        self._owns_memory = memory_manager is None
        self._closed = False
        self._agent_activity = "idle"
        self._apply_cloud_setting()

    def chat(self, prompt: str) -> ChatReply:
        try:
            response = self.router.route(
                prompt,
                system_prompt=(
                    "You are WHIS, a concise and helpful assistant. "
                    "Give the user the answer directly without exposing internal reasoning."
                ),
                capability="chat",
                policy=RoutingPolicy(self.settings.routing_mode),
            )
        except RouterError as exc:
            if "one bounded recovery attempt" not in str(exc).lower():
                raise
            logger.warning("Local model could not produce a final answer after recovery.")
            return ChatReply(
                text=(
                    "I couldn't produce a final answer after one recovery attempt. "
                    "Please rephrase your question and try again."
                ),
                backend="local",
                model_id=getattr(getattr(exc, "__cause__", None), "model_id", None),
                elapsed_seconds=0,
                success=False,
            )
        local = response.local_response
        cloud = response.cloud_response
        return ChatReply(
            text=sanitize_assistant_text(response.text),
            backend=response.decision.backend,
            model_id=local.model_id if local else (cloud.model_id if cloud else None),
            elapsed_seconds=response.elapsed_seconds,
            success=response.success,
        )

    def run_agent(
        self,
        task: str,
        confirmed: bool = False,
        cancel_event: Optional[threading.Event] = None,
        activity_callback: Optional[Callable[[str], None]] = None,
    ) -> ChatReply:
        def report_activity(activity: str) -> None:
            self._agent_activity = activity
            if activity_callback is not None:
                activity_callback(activity)

        try:
            result = self.agent.run(
                task,
                confirmed=confirmed,
                cancel_event=cancel_event,
                activity_callback=report_activity,
            )
        finally:
            self._agent_activity = "idle"
        activity = ["Planning..."]
        if result.plan is not None:
            for step in result.plan.steps:
                activity.append(step.tool_name or step.action_type.value)
                if step.status in {"COMPLETED", "FAILED", "CONFIRMATION_REQUIRED"}:
                    activity.append("Verifying...")
                activity.append(step.status.lower().replace("_", " "))
        active_model = self.router.engine.active_model_id
        return ChatReply(
            text=sanitize_assistant_text(result.final_response),
            backend="agent",
            model_id=active_model,
            elapsed_seconds=result.elapsed_seconds,
            success=result.success,
            activities=tuple(activity),
            requires_confirmation=result.requires_confirmation,
        )

    def transcribe(self, audio_path: str) -> SpeechResult:
        if not self.settings.voice_enabled:
            raise RuntimeError("Voice input is disabled in WHIS settings.")
        return self.audio_manager.transcribe(audio_path)

    def listen_once(self) -> SpeechResult:
        if not self.settings.voice_enabled:
            raise RuntimeError("Voice input is disabled in WHIS settings.")
        return self.audio_manager.listen_once()

    def warm_up_stt(self) -> bool:
        if not self.settings.voice_enabled:
            return False
        return self.audio_manager.warm_up_stt()

    def start_listening(
        self,
        on_partial: Callable[[str], None],
        on_complete: Callable[[SpeechResult], None],
        on_started: Callable[[], None],
    ) -> None:
        if not self.settings.voice_enabled:
            raise RuntimeError("Voice input is disabled in WHIS settings.")
        self.audio_manager.start_listening(
            on_partial=on_partial,
            on_complete=on_complete,
            on_started=on_started,
        )

    def stop_listening(self) -> None:
        self.audio_manager.stop_listening()

    def cancel_listening(self, wait: bool = False) -> None:
        self.audio_manager.cancel_listening(wait=wait)

    def speak(self, text: str) -> SpeechSynthesisResult:
        if not self.settings.tts_enabled:
            raise RuntimeError("Voice output is disabled in WHIS settings.")
        cleaned_text = sanitize_assistant_text(text)
        if cleaned_text.startswith("The model returned internal reasoning"):
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.audio_manager.tts_backend,
                error="No final response is available for speech.",
            )
        return self.audio_manager.speak(cleaned_text)

    def warm_up_tts(self) -> bool:
        if not self.settings.tts_enabled:
            return False
        return self.audio_manager.warm_up()

    def speak_sentences(self, sentences: tuple[str, ...]) -> SpeechSynthesisResult:
        if not self.settings.tts_enabled:
            raise RuntimeError("Voice output is disabled in WHIS settings.")
        cleaned = tuple(sanitize_assistant_text(sentence) for sentence in sentences)
        if any(sentence == _NO_FINAL_ANSWER for sentence in cleaned):
            return SpeechSynthesisResult(
                success=False,
                text=" ".join(sentences),
                backend=self.audio_manager.tts_backend,
                error="No final response is available for speech.",
            )
        return self.audio_manager.speak_sentences(cleaned)

    def stop_speaking(self) -> None:
        self.audio_manager.stop_speaking()

    @property
    def is_speaking(self) -> bool:
        return self.audio_manager.is_speaking

    def memory_summary(self, limit: int = 20) -> MemorySummary:
        records = self.memory_manager.list_memories()
        recent = sorted(records, key=lambda record: record.created_at, reverse=True)[:limit]
        return MemorySummary(total=self.memory_manager.count(), records=tuple(recent))

    def delete_memory(self, memory_id: str) -> bool:
        return self.memory_manager.delete(memory_id)

    def status(self) -> dict[str, str]:
        active_model = self.router.engine.active_model_id or "not loaded"
        if not self.settings.cloud_enabled:
            cloud_status = "disabled"
        else:
            cloud_status = (
                "available" if self.router.cloud_available() else "not configured"
            )
        memory_count = self.memory_manager.count()
        voice_status = (
            "microphone enabled"
            if self.settings.voice_enabled
            else "disabled"
        )
        tts_status = "on" if self.settings.tts_enabled else "off"
        return {
            "model": active_model,
            "routing": self.settings.routing_mode.upper(),
            "cloud": cloud_status,
            "memory": str(memory_count),
            "agent": self._agent_activity,
            "audio": f"voice {voice_status}; TTS {tts_status}",
        }

    def update_settings(self, settings: UISettings) -> None:
        self.settings_store.save(settings)
        self.settings = settings
        self._apply_cloud_setting()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.audio_manager.close()
        if self._owns_memory:
            self.memory_manager.storage.close()

    def _apply_cloud_setting(self) -> None:
        self.router.cloud = (
            self._configured_cloud
            if self.settings.cloud_enabled
            else NullCloudAdapter()
        )
