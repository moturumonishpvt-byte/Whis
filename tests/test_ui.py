"""Focused tests for the WHIS desktop interface and application facade."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.ai.cloud import NullCloudAdapter
from app.ai.inference import GenerationConfig
from app.ai.router import RouteDecision, RouterResponse, RoutingPolicy
from app.audio.speech_to_text import SpeechResult
from app.agents.planner import ActionType, Plan, PlanStep
from app.agents.assistant import AssistantAgent
from app.memory.embeddings import MockEmbeddingProvider
from app.memory.manager import MemoryManager
from app.memory.storage import MemoryStorage
from app.ui.facade import ChatReply, WHISApplication, sanitize_assistant_text
from app.ui.settings import UISettings, UISettingsStore
from app.ui.window import MainWindow, format_reply, split_speech_sentences


class _Variable:
    def __init__(self, value="") -> None:
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class TestDesktopUI(unittest.TestCase):
    def setUp(self) -> None:
        self.root = MagicMock()
        self.application = MagicMock()
        self.application.settings = UISettings()
        self.application.status.return_value = {
            "model": "not loaded",
            "routing": "AUTO",
            "cloud": "not configured",
            "memory": "0",
            "agent": "idle",
            "audio": "voice recording selection enabled; TTS off",
        }
        self._patchers = []
        self._patch("app.ui.window.tk.StringVar", side_effect=lambda value="": _Variable(value))
        self._patch("app.ui.window.tk.BooleanVar", side_effect=lambda value=False: _Variable(value))
        for name in ("Text",):
            self._patch(f"app.ui.window.tk.{name}", side_effect=lambda *args, **kwargs: MagicMock())
        for name in ("Frame", "Label", "Button", "Scrollbar", "Entry", "Checkbutton"):
            self._patch(f"app.ui.window.ttk.{name}", side_effect=lambda *args, **kwargs: MagicMock())

    def tearDown(self) -> None:
        for patcher in reversed(self._patchers):
            patcher.stop()

    def _patch(self, target, **kwargs):
        patcher = patch(target, **kwargs)
        patcher.start()
        self._patchers.append(patcher)
        return patcher

    def _window(self) -> MainWindow:
        return MainWindow(root=self.root, application=self.application)

    @staticmethod
    def _wait_for_workers(window: MainWindow) -> None:
        with window._workers_lock:
            workers = list(window._workers)
        for worker in workers:
            deadline = time.monotonic() + 5
            while worker.ident is None and time.monotonic() < deadline:
                time.sleep(0.001)
            if worker.ident is None:
                raise AssertionError("UI worker was not started.")
            worker.join(timeout=5)

    def test_window_initializes_and_registers_clean_close(self) -> None:
        self._window()

        self.root.title.assert_called_once_with("WHIS")
        self.root.protocol.assert_called_once_with("WM_DELETE_WINDOW", unittest.mock.ANY)
        self.root.minsize.assert_called_once_with(640, 480)
        self.root.after.assert_called_once()

    def test_chat_request_is_rendered_with_backend_and_model(self) -> None:
        self.application.chat.return_value = ChatReply(
            text="A sorted array is searched by halving the range.",
            backend="local",
            model_id="qwen3.5-4b",
            elapsed_seconds=0.4,
        )
        window = self._window()
        window.input_var.set("Explain binary search.")

        window.send()
        self._wait_for_workers(window)
        window._poll_events()

        self.application.chat.assert_called_once_with("Explain binary search.")
        window.conversation.insert.assert_any_call(
            "end",
            "WHIS (local · qwen3.5-4b):\nA sorted array is searched by halving the range.",
        )

    def test_ui_renders_and_speaks_only_the_extracted_final_answer(self) -> None:
        router = MagicMock()
        router.cloud = MagicMock()
        router.route.return_value = RouterResponse(
            text=(
                "Let me think through the arithmetic carefully. "
                "The user asks what 2+2 is. Final Answer: 4"
            ),
            success=True,
            decision=RouteDecision("local", RoutingPolicy.AUTO, "test"),
            elapsed_seconds=0.1,
        )
        audio = MagicMock()
        audio.speak_sentences.return_value.success = True
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                router=router,
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=True))
            self.application = app
            window = self._window()

            window._start_request("What is 2+2?", use_agent=False, confirmed=False)
            self._wait_for_workers(window)
            window._poll_events()
            self._wait_for_workers(window)

            audio.speak_sentences.assert_called_once_with(("4",))
            self.assertIn(
                "WHIS (local):\n4",
                [call.args[-1] for call in window.conversation.insert.call_args_list],
            )

    def test_self_referential_commentary_is_removed_from_display_and_speech(self) -> None:
        router = MagicMock()
        router.cloud = MagicMock()
        router.route.return_value = RouterResponse(
            text=(
                "Hello! How can I assist you today?\n\n"
                "Final answer: Hello! How may I assist you?\n\n"
                "However, adhering strictly to the instruction to avoid internal reasoning, "
                "the simplest response is a greeting.\n\n"
                "But to strictly avoid any internal steps: the user only said hi."
            ),
            success=True,
            decision=RouteDecision("local", RoutingPolicy.AUTO, "test"),
            elapsed_seconds=0.1,
        )
        audio = MagicMock()
        audio.speak_sentences.return_value.success = True
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                router=router,
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=True))
            self.application = app
            window = self._window()

            window._start_request("Hi", use_agent=False, confirmed=False)
            self._wait_for_workers(window)
            window._poll_events()
            self._wait_for_workers(window)

            audio.speak_sentences.assert_called_once_with(
                ("Hello!", "How may I assist you?")
            )
            rendered = [call.args[-1] for call in window.conversation.insert.call_args_list]
            self.assertIn("WHIS (local):\nHello! How may I assist you?", rendered)
            self.assertFalse(any("adhering strictly" in text for text in rendered))

    def test_adherence_note_is_removed_from_both_display_and_tts(self) -> None:
        router = MagicMock()
        router.cloud = MagicMock()
        router.route.return_value = RouterResponse(
            text=(
                '**  \n"Hi! How can I assist you today?"\n\n'
                "This adheres to being helpful and concise without unnecessary elaboration."
            ),
            success=True,
            decision=RouteDecision("local", RoutingPolicy.AUTO, "test"),
            elapsed_seconds=0.1,
        )
        audio = MagicMock()
        audio.speak_sentences.return_value.success = True
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                router=router,
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=True))
            self.application = app
            window = self._window()

            window._start_request("Hi", use_agent=False, confirmed=False)
            self._wait_for_workers(window)
            window._poll_events()
            self._wait_for_workers(window)

            expected = '"Hi! How can I assist you today?"'
            audio.speak_sentences.assert_called_once_with(
                ('"Hi!', 'How can I assist you today?"')
            )
            rendered = [call.args[-1] for call in window.conversation.insert.call_args_list]
            self.assertIn(f"WHIS (local):\n{expected}", rendered)
            self.assertFalse(any("This adheres" in text for text in rendered))

    def test_alternative_answer_commentary_never_reaches_tts(self) -> None:
        router = MagicMock()
        router.cloud = MagicMock()
        router.route.return_value = RouterResponse(
            text=(
                "**  \nHello! Ready to assist.\n"
                '(Or simpler: "Hi! How can I help?" but since the user requested a '
                "direct answer, the minimal response adheres to the brief.)"
            ),
            success=True,
            decision=RouteDecision("local", RoutingPolicy.AUTO, "test"),
            elapsed_seconds=0.1,
        )
        audio = MagicMock()
        audio.speak_sentences.return_value.success = True
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                router=router,
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=True))
            self.application = app
            window = self._window()

            window._start_request("Hi", use_agent=False, confirmed=False)
            self._wait_for_workers(window)
            window._poll_events()
            self._wait_for_workers(window)

            audio.speak_sentences.assert_called_once_with(("Hello!", "Ready to assist."))
            rendered = [call.args[-1] for call in window.conversation.insert.call_args_list]
            self.assertIn("WHIS (local):\nHello! Ready to assist.", rendered)
            self.assertFalse(any("Or simpler" in text for text in rendered))

    def test_ui_does_not_start_speech_when_tts_setting_is_off(self) -> None:
        self.application.settings = UISettings(tts_enabled=False)
        self.application.chat.return_value = ChatReply(
            text="4",
            backend="local",
            model_id="lfm2.5-thinking-1.2b",
            elapsed_seconds=0.1,
        )
        window = self._window()

        window._start_request("What is 2+2?", use_agent=False, confirmed=False)
        self._wait_for_workers(window)
        window._poll_events()

        self.application.speak_sentences.assert_not_called()
        self.assertIn(
            "WHIS (local · lfm2.5-thinking-1.2b):\n4",
            [call.args[-1] for call in window.conversation.insert.call_args_list],
        )

    def test_ui_displays_response_while_tts_playback_is_blocked(self) -> None:
        playback_started = threading.Event()
        finish_playback = threading.Event()
        self.application.settings = UISettings(tts_enabled=True)
        self.application.chat.return_value = ChatReply(
            text="Hi",
            backend="local",
            model_id="lfm2.5-thinking-1.2b",
            elapsed_seconds=0.1,
        )

        def blocking_speak(sentences):
            playback_started.set()
            finish_playback.wait(timeout=5)
            return MagicMock(success=True, error=None)

        self.application.speak_sentences.side_effect = blocking_speak
        window = self._window()
        window._start_request("Hi", use_agent=False, confirmed=False)
        deadline = time.monotonic() + 5
        while not window._events.qsize() and time.monotonic() < deadline:
            time.sleep(0.001)
        window._poll_events()

        try:
            self.assertTrue(playback_started.wait(timeout=2))
            rendered = [call.args[-1] for call in window.conversation.insert.call_args_list]
            self.assertIn("WHIS (local · lfm2.5-thinking-1.2b):\nHi", rendered)
        finally:
            finish_playback.set()
            self._wait_for_workers(window)

    def test_sentence_speech_queue_preserves_order_and_short_answers_stay_single(self) -> None:
        self.assertEqual(split_speech_sentences("Hi"), ("Hi",))
        self.assertEqual(
            split_speech_sentences("First sentence. Second sentence! Third?"),
            ("First sentence.", "Second sentence!", "Third?"),
        )
        self.application.settings = UISettings(tts_enabled=True)
        self.application.speak_sentences.return_value = MagicMock(success=True, error=None)
        window = self._window()

        window._queue_speech("First sentence. Second sentence! Third?")
        self._wait_for_workers(window)

        self.assertEqual(
            [call.args[0] for call in self.application.speak_sentences.call_args_list],
            [("First sentence.", "Second sentence!", "Third?")],
        )

    def test_speech_queue_prevents_overlapping_playback(self) -> None:
        active = 0
        maximum_active = 0
        state_lock = threading.Lock()
        second_started = threading.Event()
        release_first = threading.Event()
        self.application.settings = UISettings(tts_enabled=True)

        def track_speech(sentences):
            nonlocal active, maximum_active
            text = sentences[0]
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
                if text == "Second.":
                    second_started.set()
            if text == "First.":
                release_first.wait(timeout=20)
            with state_lock:
                active -= 1
            return MagicMock(success=True, error=None)

        self.application.speak_sentences.side_effect = track_speech
        window = self._window()
        window._queue_speech("First.")
        window._queue_speech("Second.")
        try:
            self.assertFalse(second_started.wait(timeout=0.05))
        finally:
            release_first.set()
        self.assertTrue(second_started.wait(timeout=5))
        self._wait_for_workers(window)

        self.assertEqual(maximum_active, 1)
        self.assertEqual(
            [call.args[0] for call in self.application.speak_sentences.call_args_list],
            [("First.",), ("Second.",)],
        )

    def test_stop_speaking_clears_queued_responses(self) -> None:
        playback_started = threading.Event()
        finish_playback = threading.Event()
        self.application.settings = UISettings(tts_enabled=True)

        def blocking_speak(sentences):
            playback_started.set()
            finish_playback.wait(timeout=5)
            return MagicMock(success=False, error="Speech was cancelled.")

        self.application.speak_sentences.side_effect = blocking_speak
        window = self._window()
        window._queue_speech("Current sentence.")
        self.assertTrue(playback_started.wait(timeout=2))
        window._queue_speech("Queued sentence must not play.")
        window._stop_speech_nonblocking()
        finish_playback.set()
        self._wait_for_workers(window)

        self.assertEqual(
            [call.args[0] for call in self.application.speak_sentences.call_args_list],
            [("Current sentence.",)],
        )

    def test_chat_passes_selected_routing_mode_through_facade(self) -> None:
        router = MagicMock()
        router.cloud = MagicMock()
        router.route.return_value = RouterResponse(
            text="Private reply",
            success=True,
            decision=RouteDecision("local", RoutingPolicy.PRIVATE, "private"),
            elapsed_seconds=0.1,
        )
        manager = MagicMock()
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                router=router,
                memory_manager=manager,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(routing_mode="private"))
            reply = app.chat("hello")

        self.assertEqual(reply.backend, "local")
        router.route.assert_called_once()
        call_args = router.route.call_args
        self.assertEqual(call_args.args[0], "hello")
        self.assertEqual(call_args.kwargs["capability"], "chat")
        self.assertEqual(call_args.kwargs["policy"], RoutingPolicy.PRIVATE)
        self.assertFalse(call_args.kwargs["config"].reasoning)
        self.assertFalse(call_args.kwargs["use_server"])
        self.assertIn("Respond to the current user message directly", call_args.kwargs["system_prompt"])

    def test_error_is_rendered_without_exception_details(self) -> None:
        self.application.chat.side_effect = RuntimeError("private backend detail")
        window = self._window()
        window.input_var.set("hello")

        window.send()
        self._wait_for_workers(window)
        window._poll_events()

        rendered = window.conversation.insert.call_args_list[-1].args[-1]
        self.assertIn("Check the WHIS log", rendered)
        self.assertNotIn("private backend detail", rendered)

    def test_settings_are_persisted_and_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = UISettingsStore(Path(temp_dir) / "config" / "ui.yaml")
            settings = UISettings(
                routing_mode="private",
                manual_model_id="lfm2.5-350m",
                voice_enabled=False,
                tts_enabled=True,
                confirm_agent_actions=False,
                cloud_enabled=False,
            )

            store.save(settings)

            self.assertEqual(store.load(), settings)
            self.assertNotIn("api_key", store.path.read_text(encoding="utf-8").lower())

    def test_voice_configuration_supplies_tts_default_without_overriding_saved_choice(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = UISettingsStore(Path(temp_dir) / "ui.yaml")
            with patch(
                "app.ui.settings.VoiceConfig.load",
                return_value=MagicMock(voice_enabled=True, tts_enabled=True),
            ):
                self.assertTrue(store.load().tts_enabled)
                store.save(UISettings(tts_enabled=False))
                self.assertFalse(store.load().tts_enabled)

    def test_disabling_cloud_replaces_adapter_with_null_adapter(self) -> None:
        router = MagicMock()
        cloud_adapter = MagicMock()
        router.cloud = cloud_adapter
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                router=router,
                memory_manager=MagicMock(),
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
                cloud_adapter=cloud_adapter,
            )
            app.update_settings(UISettings(cloud_enabled=False))

        self.assertIsInstance(router.cloud, NullCloudAdapter)
        self.assertEqual(app.status()["cloud"], "disabled")

    def test_memory_summary_shows_recent_records_and_total(self) -> None:
        storage = MemoryStorage(db_path=":memory:")
        memory = MemoryManager(
            storage=storage,
            embedding_provider=MockEmbeddingProvider(dimension=32),
        )
        memory.remember("Earlier", category="WORKING")
        memory.remember("Later", category="PERSONAL")
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=memory,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )

            summary = app.memory_summary(limit=1)

        self.assertEqual(summary.total, 2)
        self.assertEqual(len(summary.records), 1)
        self.assertEqual(summary.records[0].content, "Later")
        storage.close()

    def test_memory_delete_uses_memory_manager(self) -> None:
        memory = MagicMock()
        memory.delete.return_value = True
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=memory,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            self.assertTrue(app.delete_memory("memory-id"))
        memory.delete.assert_called_once_with("memory-id")

    def test_voice_button_records_and_fills_chat_input(self) -> None:
        window = self._window()
        window.input_var.set("Typed context")
        window.start_voice_input()
        callbacks = self.application.start_listening.call_args.kwargs
        callbacks["on_started"]()
        callbacks["on_partial"]("Give me a longer...")
        window._poll_events()

        self.assertEqual(window.input_var.get(), "Give me a longer...")
        self.assertEqual(window.activity_var.get(), "Listening...")
        window.start_voice_input()
        self.application.stop_listening.assert_called_once_with()
        self.assertEqual(window.activity_var.get(), "Finalizing transcription...")
        callbacks["on_complete"](SpeechResult(
            success=True,
            text="Give me a longer explanation of binary search.",
            backend="whisper.cpp",
        ))
        window._poll_events()

        self.assertEqual(
            window.input_var.get(),
            "Give me a longer explanation of binary search.",
        )
        self.assertEqual(window.activity_var.get(), "Final transcript with whisper.cpp")
        self.assertFalse(window._busy)
        self.application.send.assert_not_called()

    def test_voice_cancel_restores_existing_typed_input(self) -> None:
        window = self._window()
        window.input_var.set("Existing typed prompt")
        window.start_voice_input()
        callbacks = self.application.start_listening.call_args.kwargs
        callbacks["on_partial"]("Provisional recognized text")
        window._poll_events()

        window.cancel_request()

        self.assertEqual(window.input_var.get(), "Existing typed prompt")
        self.assertFalse(window._busy)
        self.application.cancel_listening.assert_called_once_with()

    def test_voice_transcription_delegates_to_audio_manager(self) -> None:
        audio = MagicMock()
        audio.transcribe.return_value = SpeechResult(success=True, text="captured")
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            result = app.transcribe("chosen.wav")

        self.assertEqual(result.text, "captured")
        audio.transcribe.assert_called_once_with("chosen.wav")

    def test_listen_once_delegates_to_audio_manager(self) -> None:
        audio = MagicMock()
        audio.listen_once.return_value = SpeechResult(
            success=True, text="hello", backend="whisper.cpp"
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            result = app.listen_once()

        self.assertEqual(result.text, "hello")
        audio.listen_once.assert_called_once_with()

    def test_voice_disabled_setting_blocks_transcription(self) -> None:
        audio = MagicMock()
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(voice_enabled=False))
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                app.transcribe("chosen.wav")
        audio.transcribe.assert_not_called()

    def test_speech_output_uses_audio_manager_when_enabled(self) -> None:
        audio = MagicMock()
        audio.speak.return_value.success = True
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=True))
            result = app.speak("Hello")

        self.assertTrue(result.success)
        audio.speak.assert_called_once_with("Hello")

    def test_speech_output_strips_reasoning_before_audio_manager(self) -> None:
        audio = MagicMock()
        audio.speak.return_value.success = True
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=True))
            result = app.speak("[Start thinking]\nprivate reasoning\nFinal Answer: 4")

        self.assertTrue(result.success)
        audio.speak.assert_called_once_with("4")

    def test_sentence_speech_output_reuses_the_final_answer_cleaner(self) -> None:
        audio = MagicMock()
        audio.speak_sentences.return_value.success = True
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=True))
            result = app.speak_sentences((
                "The user asks 2+2. Final Answer: 4",
            ))

        self.assertTrue(result.success)
        audio.speak_sentences.assert_called_once_with(("4",))

    def test_speech_output_stays_disabled_when_setting_is_off(self) -> None:
        audio = MagicMock()
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=False))
            with self.assertRaisesRegex(RuntimeError, "disabled"):
                app.speak("4")

        audio.speak.assert_not_called()

    def test_internal_reasoning_without_answer_is_not_sent_to_tts(self) -> None:
        audio = MagicMock()
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                memory_manager=MagicMock(),
                audio_manager=audio,
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            app.update_settings(UISettings(tts_enabled=True))
            result = app.speak("[Start thinking]\nprivate reasoning")

        self.assertFalse(result.success)
        audio.speak.assert_not_called()

    def test_agent_reply_exposes_only_compact_activity(self) -> None:
        agent = MagicMock()
        step = PlanStep(
            id="step_1",
            description="write file",
            action_type=ActionType.TOOL,
            tool_name="write_file",
            status="COMPLETED",
        )
        agent.run.return_value.final_response = "Done"
        agent.run.return_value.plan = Plan(task="create file", steps=[step])
        agent.run.return_value.elapsed_seconds = 0.2
        agent.run.return_value.success = True
        agent.run.return_value.requires_confirmation = False
        router = MagicMock()
        router.cloud = MagicMock()
        router.engine.active_model_id = "qwen3.5-4b"
        with tempfile.TemporaryDirectory() as temp_dir:
            app = WHISApplication(
                router=router,
                agent=agent,
                memory_manager=MagicMock(),
                settings_store=UISettingsStore(Path(temp_dir) / "ui.yaml"),
            )
            reply = app.run_agent("create file")

        self.assertEqual(reply.activities, ("Planning...", "write_file", "Verifying...", "completed"))
        self.assertEqual(reply.model_id, "qwen3.5-4b")

    def test_agent_cancellation_prevents_unstarted_tool_execution(self) -> None:
        registry = MagicMock()
        registry.execute.return_value.success = True
        registry.execute.return_value.requires_confirmation = False
        registry.execute.return_value.output = "done"
        agent = AssistantAgent(tool_registry=registry)
        cancel_event = threading.Event()
        cancel_event.set()

        result = agent.run(
            "Create a text file containing 'No execution'",
            cancel_event=cancel_event,
        )

        self.assertFalse(result.success)
        self.assertEqual(result.steps_executed[0].status, "CANCELLED")
        registry.execute.assert_not_called()

    def test_shutdown_closes_owned_memory_once(self) -> None:
        memory = MagicMock()
        with tempfile.TemporaryDirectory() as temp_dir:
            store = UISettingsStore(Path(temp_dir) / "ui.yaml")
            with patch("app.ui.facade.MemoryManager", return_value=memory), patch(
                "app.ui.facade.AudioManager"
            ), patch("app.ui.facade.AssistantAgent"):
                app = WHISApplication(settings_store=store)
                app.close()
                app.close()

        memory.storage.close.assert_called_once()

    def test_reply_rendering_includes_provenance(self) -> None:
        rendered = format_reply(
            ChatReply("Answer", "cloud", "remote-model", 1.2)
        )

        self.assertEqual(rendered, "WHIS (cloud · remote-model):\nAnswer")

    def test_private_reasoning_is_not_shown_in_chat_or_voice_reply(self) -> None:
        thought = "[Start thinking]\nsecret reasoning\nFinal Answer: 4"
        self.assertEqual(sanitize_assistant_text(thought), "4")
        self.assertNotIn("secret reasoning", sanitize_assistant_text(thought))

    def test_unmarked_internal_reasoning_is_not_shown(self) -> None:
        thought = (
            "Let me think through this carefully. "
            "The user asks what 2+2 is. Final Answer: 4"
        )

        result = sanitize_assistant_text(thought)

        self.assertEqual(result, "4")
        self.assertNotIn("think", result.lower())
        self.assertNotIn("user asks", result.lower())

    def test_reasoning_without_final_answer_is_withheld(self) -> None:
        result = sanitize_assistant_text("[Start thinking]\nsecret reasoning")
        self.assertNotIn("secret reasoning", result)
        self.assertIn("without a separate final answer", result)

    def test_prompt_template_echo_is_removed_from_assistant_text(self) -> None:
        echoed = (
            "User: Explain binary search in one paragraph.\n"
            "Assistant:\n"
            "Binary search is a method for finding a target in sorted data "
            "by repeatedly halving the search range."
        )

        self.assertEqual(
            sanitize_assistant_text(echoed),
            "Binary search is a method for finding a target in sorted data "
            "by repeatedly halving the search range.",
        )

    def test_normal_assistant_text_is_preserved(self) -> None:
        answer = "Binary search is efficient on sorted data."

        self.assertEqual(sanitize_assistant_text(answer), answer)


if __name__ == "__main__":
    unittest.main()
