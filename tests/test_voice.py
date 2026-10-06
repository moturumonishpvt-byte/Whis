"""Focused tests for isolated local STT/TTS integrations."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.audio.kokoro_tts import KokoroTTSService, normalize_speech_text
from app.audio.voice_config import VoiceConfig
from app.audio.whisper_cpp import WhisperCppBackend, parse_whisper_transcript


class _FakeWorker:
    def __init__(self, responses: list[dict[str, object]]) -> None:
        self._responses = iter(responses)
        self._send_noise_line = True
        self.stdin = self
        self.stdout = self
        self.returncode = None
        self.requests: list[dict[str, object]] = []

    def poll(self):
        return self.returncode

    def write(self, line: str) -> int:
        request = json.loads(line)
        self.requests.append(request)
        if "output_path" in request:
            with wave.open(request["output_path"], "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(24000)
                wav_file.writeframes(b"\x00\x00" * 16)
        return len(line)

    def flush(self) -> None:
        return None

    def readline(self) -> str:
        if self._send_noise_line:
            self._send_noise_line = False
            return "\n"
        return json.dumps(next(self._responses)) + "\n"

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.returncode = 1

    def kill(self) -> None:
        self.returncode = 1

    def close(self) -> None:
        return None


class TestVoiceConfig(unittest.TestCase):
    def test_default_paths_resolve_from_project(self) -> None:
        config = VoiceConfig()

        self.assertTrue(
            config.resolve_path(config.whisper_executable_path).as_posix().endswith(
                "runtime/whisper/whisper.cpp-1.9.4/build/bin/Release/whisper-cli.exe"
            )
        )
        self.assertEqual(config.kokoro_voice, "bm_george")
        self.assertEqual(config.kokoro_language, "b")
        self.assertEqual(config.kokoro_sample_rate, 24000)

    def test_loads_voice_configuration_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "voice.yaml"
            path.write_text(
                "microphone_device: 2\nrecording_duration_seconds: 3.5\n"
                "kokoro_voice: bm_george\n",
                encoding="utf-8",
            )

            config = VoiceConfig.load(path)

        self.assertEqual(config.microphone_device, 2)
        self.assertEqual(config.recording_duration_seconds, 3.5)
        self.assertEqual(config.kokoro_voice, "bm_george")


class TestWhisperCpp(unittest.TestCase):
    def test_parses_text_and_timestamped_transcripts(self) -> None:
        self.assertEqual(
            parse_whisper_transcript(
                "[00:00:00.000 --> 00:00:01.200] Hello\n"
                "[00:00:01.200 --> 00:00:02.000] WHIS.\n"
            ),
            "Hello WHIS.",
        )

    def test_missing_executable_or_model_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            audio_path = root / "audio.wav"
            audio_path.write_bytes(b"wave")
            missing_executable = VoiceConfig(
                whisper_executable_path=root / "missing.exe",
                whisper_model_path=root / "model.bin",
            )
            self.assertIn(
                "executable not found",
                WhisperCppBackend(missing_executable).transcribe_file(
                    str(audio_path)
                ).error,
            )

            executable = root / "whisper.exe"
            executable.touch()
            missing_model = VoiceConfig(
                whisper_executable_path=executable,
                whisper_model_path=root / "missing.bin",
            )
            self.assertIn(
                "model not found",
                WhisperCppBackend(missing_model).transcribe_file(
                    str(audio_path)
                ).error,
            )

    def test_voice_input_configuration_can_disable_recording(self) -> None:
        backend = WhisperCppBackend(VoiceConfig(voice_enabled=False))

        result = backend.record_and_transcribe()

        self.assertFalse(result.success)
        self.assertIn("disabled", result.error)

    def test_transcribe_uses_output_file_and_returns_text_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            executable = root / "whisper.exe"
            model = root / "model.bin"
            audio = root / "audio.wav"
            executable.touch()
            model.touch()
            audio.write_bytes(b"test")
            backend = WhisperCppBackend(
                VoiceConfig(
                    whisper_executable_path=executable,
                    whisper_model_path=model,
                )
            )

            def run(command, **kwargs):
                output_base = Path(command[command.index("-of") + 1])
                output_base.with_suffix(".txt").write_text(
                    "  recognized   phrase\n", encoding="utf-8"
                )
                return MagicMock(returncode=0, stdout="", stderr="")

            with patch("app.audio.whisper_cpp.subprocess.run", side_effect=run) as run_mock:
                result = backend.transcribe_file(str(audio))

        self.assertTrue(result.success)
        self.assertEqual(result.text, "recognized phrase")
        self.assertEqual(result.backend, "whisper.cpp")
        self.assertFalse(Path(run_mock.call_args.args[0][run_mock.call_args.args[0].index("-of") + 1] + ".txt").exists())

    def test_microphone_capture_uses_16khz_mono_and_cleans_wav(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as temp_dir:
            config = VoiceConfig(
                microphone_device=3,
                recording_duration_seconds=0.1,
                whisper_executable_path=Path(temp_dir) / "whisper.exe",
                whisper_model_path=Path(temp_dir) / "model.bin",
            )
            backend = WhisperCppBackend(config)
            backend.transcribe_file = MagicMock(
                return_value=MagicMock(success=True, text="recognized")
            )
            with patch("sounddevice.query_devices", return_value={"max_input_channels": 1}), patch(
                "sounddevice.rec",
                return_value=np.zeros((1600, 1), dtype=np.int16),
            ) as record, patch("sounddevice.wait"):
                result = backend.record_and_transcribe()

        self.assertTrue(result.success)
        record.assert_called_once_with(
            1600,
            samplerate=16000,
            channels=1,
            dtype="int16",
            device=3,
        )
        recorded_path = Path(backend.transcribe_file.call_args.args[0])
        self.assertFalse(recorded_path.exists())
        self.assertEqual(backend.transcribe_file.call_args.kwargs["duration_seconds"], 0.1)


class TestKokoroTTS(unittest.TestCase):
    def test_pronunciation_normalization_changes_only_speech_copy(self) -> None:
        original = "WHIS helps WHIS users."

        self.assertEqual(normalize_speech_text(original), "Whiss helps Whiss users.")
        self.assertEqual(original, "WHIS helps WHIS users.")

    def test_worker_is_reused_and_temp_audio_is_cleaned(self) -> None:
        worker = _FakeWorker([{"success": True}, {"success": True}])

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )
            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker) as popen, patch.object(
                service, "_play_audio"
            ):
                first = service.speak("Hello WHIS.")
                first_path = Path(worker.requests[0]["output_path"])
                second = service.speak("Hello again.")

        self.assertTrue(first.success)
        self.assertTrue(second.success)
        self.assertEqual(first.text, "Hello WHIS.")
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(worker.requests[0]["text"], "Hello Whiss.")
        self.assertFalse(first_path.exists())

    def test_warmup_loads_kokoro_in_the_reusable_worker(self) -> None:
        worker = _FakeWorker([{"success": True}])

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )
            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker) as popen:
                self.assertTrue(service.warm_up())

        self.assertEqual(popen.call_count, 1)
        self.assertEqual(worker.requests[0]["warmup"], True)
        self.assertFalse(service.is_speaking)

    def test_sentence_preparation_overlaps_prior_playback_and_preserves_order(self) -> None:
        worker = _FakeWorker([{"success": True}, {"success": True}, {"success": True}])
        playback_started = threading.Event()
        release_playback = threading.Event()
        result_box = []

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )

            def play_audio(path, cancel_event):
                if not playback_started.is_set():
                    playback_started.set()
                    release_playback.wait(timeout=10)

            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker), patch.object(
                service, "_play_audio", side_effect=play_audio
            ):
                thread = threading.Thread(
                    target=lambda: result_box.append(
                        service.speak_sentences(("First sentence.", "Second sentence."))
                    )
                )
                thread.start()
                self.assertTrue(playback_started.wait(timeout=5))
                deadline = time.monotonic() + 5
                while len(worker.requests) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertGreaterEqual(len(worker.requests), 2)
                release_playback.set()
                thread.join(timeout=5)

        self.assertFalse(thread.is_alive())
        self.assertTrue(result_box[0].success)
        self.assertEqual(
            [request["text"] for request in worker.requests],
            ["First sentence.", "Second sentence."],
        )
        self.assertTrue(
            all(not Path(request["output_path"]).exists() for request in worker.requests)
        )

    def test_stop_during_sentence_playback_cancels_and_cleans_prepared_audio(self) -> None:
        worker = _FakeWorker([{"success": True}, {"success": True}])

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )

            def stop_on_playback(path, cancel_event):
                service.stop_speaking()

            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker), patch(
                "sounddevice.stop"
            ), patch.object(service, "_play_audio", side_effect=stop_on_playback):
                result = service.speak_sentences(("First sentence.", "Second sentence."))

        self.assertFalse(result.success)
        self.assertIn("cancelled", result.error.lower())
        self.assertFalse(service.is_speaking)
        self.assertTrue(
            all(not Path(request["output_path"]).exists() for request in worker.requests)
        )

    def test_cancellation_stops_playback_and_cleans_temp_audio(self) -> None:
        worker = _FakeWorker([{"success": True}])

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )

            def cancel_during_play(path, event):
                self.assertTrue(service.is_speaking)
                service.stop_speaking()

            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker), patch(
                "sounddevice.stop"
            ), patch.object(service, "_play_audio", side_effect=cancel_during_play):
                result = service.speak("This will be canceled.")

        self.assertFalse(result.success)
        self.assertIn("cancelled", result.error.lower())
        self.assertFalse(Path(worker.requests[0]["output_path"]).exists())
        self.assertFalse(service.is_speaking)

    def test_overlapping_speech_is_rejected(self) -> None:
        service = KokoroTTSService()
        service._speech_lock.acquire()
        try:
            result = service.speak("Another sentence.")
        finally:
            service._speech_lock.release()

        self.assertFalse(result.success)
        self.assertIn("already active", result.error)

    def test_missing_kokoro_python_is_reported(self) -> None:
        service = KokoroTTSService(
            VoiceConfig(kokoro_python_executable_path=Path("missing-python.exe"))
        )

        result = service.speak("Hello.")

        self.assertFalse(result.success)
        self.assertIn("Python executable not found", result.error)

    def test_tts_configuration_can_disable_speech(self) -> None:
        service = KokoroTTSService(VoiceConfig(tts_enabled=False))

        result = service.speak("Hello.")

        self.assertFalse(result.success)
        self.assertIn("disabled", result.error)
