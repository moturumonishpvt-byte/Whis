"""Focused tests for isolated local STT/TTS integrations."""

from __future__ import annotations

import base64
import json
from queue import Empty, Queue
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from app.audio.kokoro_tts import KokoroTTSService, normalize_speech_text
from app.audio.piper_tts import PiperTTSService
from app.audio.speech_to_text import SpeechResult
from app.audio.voice_config import VoiceConfig
from app.audio.whisper_cpp import (
    WhisperCppBackend,
    _LiveTranscriptionSession,
    _trim_silence,
    parse_whisper_transcript,
)


class _FakeInputStream:
    def __init__(self, *, callback, **_kwargs) -> None:
        self.callback = callback
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def active(self) -> bool:
        return not self._stop_event.is_set()

    def __enter__(self):
        import numpy as np

        def capture() -> None:
            samples = np.full((1024, 1), 1500, dtype=np.int16)
            while not self._stop_event.is_set():
                self.callback(samples, len(samples), None, None)
                self._stop_event.wait(1024 / 16000)

        self._thread = threading.Thread(target=capture, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc_info) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def stop(self, ignore_errors: bool = True) -> None:
        self._stop_event.set()


class _FakeWorker:
    def __init__(
        self,
        responses: list[dict[str, object]],
        block_stream_completion: bool = False,
    ) -> None:
        self._responses = iter(responses)
        self._send_noise_line = True
        self._lines: Queue[str] = Queue()
        self._completion_gate = threading.Event()
        if not block_stream_completion:
            self._completion_gate.set()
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
        if request.get("stream"):
            import numpy as np

            value = 0.1 if "First" in request["text"] else 0.2
            samples = np.full(512, value, dtype="<f4")
            def emit() -> None:
                self._lines.put(json.dumps({
                    "type": "audio_chunk",
                    "data": base64.b64encode(samples.tobytes()).decode("ascii"),
                }) + "\n")
                self._completion_gate.wait(timeout=5)
                self._lines.put(
                    json.dumps({"type": "complete", "success": True}) + "\n"
                )

            threading.Thread(target=emit, daemon=True).start()
        else:
            self._lines.put(json.dumps(next(self._responses)) + "\n")
        return len(line)

    def flush(self) -> None:
        return None

    def readline(self) -> str:
        if self._send_noise_line:
            self._send_noise_line = False
            return "\n"
        try:
            return self._lines.get(timeout=5)
        except Empty:
            return ""

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def terminate(self) -> None:
        self.returncode = 1
        self._completion_gate.set()

    def kill(self) -> None:
        self.returncode = 1

    def close(self) -> None:
        return None


class _FakeOutputStream:
    def __init__(
        self,
        *,
        callback,
        on_output=None,
        **_kwargs,
    ) -> None:
        self.callback = callback
        self.on_output = on_output
        self._stop_event = threading.Event()
        self._finished = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        import numpy as np
        import sounddevice as sd

        def run() -> None:
            try:
                while not self._stop_event.is_set():
                    output = np.zeros((16, 1), dtype=np.float32)
                    try:
                        self.callback(output, len(output), None, None)
                    except (sd.CallbackAbort, sd.CallbackStop):
                        return
                    if np.any(output) and self.on_output is not None:
                        self.on_output(output.copy())
                    time.sleep(0.001)
            finally:
                self._finished.set()

        self._thread = threading.Thread(target=run)
        self._thread.daemon = True
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def abort(self) -> None:
        self.stop()

    def close(self) -> None:
        self.stop()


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
        self.assertEqual(config.tts_provider, "piper")
        self.assertEqual(config.piper_voice, "en_GB-alan-medium")
        self.assertEqual(config.piper_language, "en_GB")
        self.assertEqual(config.piper_sample_rate, 22050)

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
        command = run_mock.call_args.args[0]
        for option, value in (
            ("-tp", "0.0"),
            ("-tpi", "0.2"),
            ("-bo", "5"),
            ("-bs", "5"),
            ("-nth", "0.6"),
        ):
            self.assertEqual(command[command.index(option) + 1], value)
        self.assertIn("-sns", command)
        self.assertFalse(Path(run_mock.call_args.args[0][run_mock.call_args.args[0].index("-of") + 1] + ".txt").exists())

    def test_persistent_server_cancel_reports_cancellation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            executable = root / "whisper-server.exe"
            model = root / "model.bin"
            audio = root / "audio.wav"
            executable.touch()
            model.touch()
            audio.write_bytes(b"test")
            cancel_event = threading.Event()
            backend = WhisperCppBackend(
                VoiceConfig(
                    whisper_server_executable_path=executable,
                    whisper_model_path=model,
                )
            )

            def cancel_request(*_args, **_kwargs):
                cancel_event.set()
                return ""

            with patch.object(
                backend,
                "_transcribe_with_server",
                side_effect=cancel_request,
            ):
                result = backend.transcribe_file(
                    str(audio),
                    cancel_event=cancel_event,
                    use_persistent_server=True,
                )

        self.assertFalse(result.success)
        self.assertEqual(result.error, "Speech transcription was canceled.")

    def test_persistent_server_disables_cross_request_text_context(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            server = root / "whisper-server.exe"
            model = root / "model.bin"
            server.touch()
            model.touch()
            config = VoiceConfig(
                whisper_server_executable_path=server,
                whisper_model_path=model,
            )
            backend = WhisperCppBackend(config)
            process = MagicMock()
            process.poll.return_value = None
            health_response = MagicMock(status=200)
            connection = MagicMock()
            connection.getresponse.return_value = health_response
            port_socket = MagicMock()
            port_socket.__enter__.return_value = port_socket
            port_socket.getsockname.return_value = ("127.0.0.1", 43210)

            with patch(
                "app.audio.whisper_cpp.socket.socket",
                return_value=port_socket,
            ), patch(
                "app.audio.whisper_cpp.subprocess.Popen",
                return_value=process,
            ) as popen, patch(
                "app.audio.whisper_cpp.http.client.HTTPConnection",
                return_value=connection,
            ):
                backend._ensure_server()
                backend.close()

        command = popen.call_args.args[0]
        self.assertEqual(command[command.index("-mc") + 1], "0")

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

    def test_live_capture_updates_partials_then_replaces_with_final(self) -> None:
        backend = WhisperCppBackend(VoiceConfig())
        partial_ready = threading.Event()
        started = threading.Event()
        completed = threading.Event()
        partials: list[str] = []
        results = []
        partial_decode_count = 0

        def transcribe(_path, *, decode_profile, **_kwargs):
            nonlocal partial_decode_count
            if decode_profile == "partial":
                partial_decode_count += 1
                text = "Give me a longer explanation"
                if partial_decode_count > 1:
                    text += " of binary search."
            else:
                text = "Give me a longer explanation of binary search."
            return SpeechResult(
                success=True,
                text=text,
                backend="whisper.cpp",
            )

        backend.transcribe_file = MagicMock(side_effect=transcribe)

        with patch("sounddevice.InputStream", _FakeInputStream):
            backend.start_live_session(
                on_partial=lambda text: (partials.append(text), partial_ready.set()),
                on_complete=lambda result: (results.append(result), completed.set()),
                on_started=started.set,
            )
            self.assertTrue(started.wait(timeout=2))
            self.assertTrue(partial_ready.wait(timeout=5))
            backend.stop_live_session()
            self.assertTrue(completed.wait(timeout=5))

        self.assertTrue(partials)
        self.assertEqual(partials[0], "Give me a longer explanation")
        self.assertEqual(
            results[0].text,
            "Give me a longer explanation of binary search.",
        )
        self.assertGreaterEqual(backend.transcribe_file.call_count, 2)
        for call in backend.transcribe_file.call_args_list[:-1]:
            self.assertTrue(call.kwargs["use_persistent_server"])
            self.assertEqual(call.kwargs["cancel_event"].is_set(), False)
            self.assertEqual(call.kwargs["decode_profile"], "partial")
        self.assertEqual(
            backend.transcribe_file.call_args_list[-1].kwargs["decode_profile"],
            "final",
        )
        self.assertFalse(
            backend.transcribe_file.call_args_list[-1].kwargs["use_persistent_server"]
        )
        backend.close()

    def test_stop_during_partial_decode_stops_microphone_before_finalizing(self) -> None:
        backend = WhisperCppBackend(VoiceConfig())
        started = threading.Event()
        decode_started = threading.Event()
        release_decode = threading.Event()
        completed = threading.Event()
        results = []
        streams: list[_FakeInputStream] = []
        decode_count = 0

        def transcribe(*_args, **_kwargs):
            nonlocal decode_count
            decode_count += 1
            if decode_count == 1:
                decode_started.set()
                self.assertTrue(release_decode.wait(timeout=5))
                return SpeechResult(
                    success=True,
                    text="Give me a longer explanation",
                    backend="whisper.cpp",
                )
            return SpeechResult(
                success=True,
                text="Give me a longer explanation of binary search.",
                backend="whisper.cpp",
            )

        backend.transcribe_file = MagicMock(side_effect=transcribe)

        def make_stream(**kwargs):
            stream = _FakeInputStream(**kwargs)
            streams.append(stream)
            return stream

        with patch("sounddevice.InputStream", side_effect=make_stream):
            backend.start_live_session(
                on_partial=lambda _text: None,
                on_complete=lambda result: (results.append(result), completed.set()),
                on_started=started.set,
            )
            self.assertTrue(started.wait(timeout=2))
            self.assertTrue(decode_started.wait(timeout=5))
            backend.stop_live_session()
            self.assertTrue(streams[0]._stop_event.wait(timeout=2))
            if streams[0]._thread is not None:
                streams[0]._thread.join(timeout=2)
            stopped_audio_duration = len(
                backend._live_session._snapshot_audio()
            ) / 32000
            release_decode.set()
            self.assertTrue(completed.wait(timeout=5))

        self.assertTrue(results[0].success)
        self.assertAlmostEqual(
            backend.transcribe_file.call_args_list[-1].kwargs["duration_seconds"],
            stopped_audio_duration,
            delta=0.1,
        )
        backend.close()

    def test_live_hypotheses_publish_only_the_common_stable_prefix(self) -> None:
        stable = _LiveTranscriptionSession._common_stable_prefix(
            ["What", "is", "the", "difference", "between", "stack", "and", "Q?"],
            ["what", "is", "the", "difference", "between", "stack", "and", "queue?"],
        )

        self.assertEqual(stable, ["what", "is", "the", "difference", "between", "stack", "and"])
        self.assertEqual(
            _LiveTranscriptionSession._meaningful_partial("[BLANK_AUDIO]"),
            [],
        )

    def test_final_silence_trim_keeps_padding_and_removes_only_edges(self) -> None:
        import numpy as np

        silence = np.zeros(16000, dtype="<i2")
        speech = np.full(16000, 1600, dtype="<i2")
        recording = silence.tobytes() + speech.tobytes() + silence.tobytes()

        trimmed, leading, trailing = _trim_silence(recording)

        self.assertAlmostEqual(leading, 0.75, delta=0.02)
        self.assertAlmostEqual(trailing, 0.75, delta=0.02)
        self.assertAlmostEqual(len(trimmed) / 32000, 1.5, delta=0.02)

    def test_final_silence_trim_returns_empty_for_all_silence(self) -> None:
        import numpy as np

        silence = np.zeros(16000, dtype="<i2").tobytes()

        trimmed, leading, trailing = _trim_silence(silence)

        self.assertEqual(trimmed, b"")
        self.assertEqual(leading, 1.0)
        self.assertEqual(trailing, 0.0)

    def test_vad_rejects_short_impulse_and_background_level_noise(self) -> None:
        import numpy as np

        audio = np.full(16000, 80, dtype="<i2")
        audio[4000:4320] = 2500

        self.assertFalse(_LiveTranscriptionSession._has_any_speech(audio.tobytes()))

    def test_partial_window_is_bounded_and_stale_audio_is_not_decoded(self) -> None:
        window_bytes = 20 * 16000 * 2
        audio = b"\x01" * (window_bytes + 16000)

        window = _LiveTranscriptionSession._partial_audio_window(audio)

        self.assertEqual(len(window), window_bytes)
        self.assertEqual(window, audio[-window_bytes:])
        self.assertFalse(
            _LiveTranscriptionSession._needs_partial_decode(
                100000,
                100000,
            )
        )
        self.assertTrue(
            _LiveTranscriptionSession._needs_partial_decode(
                100000 + 16000,
                100000,
            )
        )

    def test_live_microphone_failure_completes_with_error(self) -> None:
        backend = WhisperCppBackend(VoiceConfig())
        completed = threading.Event()
        results = []
        with patch(
            "sounddevice.query_devices",
            side_effect=OSError("microphone disconnected"),
        ):
            backend.start_live_session(
                on_partial=lambda _text: self.fail("No partial expected."),
                on_complete=lambda result: (results.append(result), completed.set()),
                on_started=lambda: self.fail("Capture must not start."),
            )
            self.assertTrue(completed.wait(timeout=3))

        self.assertFalse(results[0].success)
        self.assertIn("microphone", results[0].error.lower())
        backend.close()

    def test_live_cancel_stops_capture_and_suppresses_partial_audio(self) -> None:
        backend = WhisperCppBackend(VoiceConfig())
        started = threading.Event()
        completed = threading.Event()
        results = []
        backend.transcribe_file = MagicMock(
            side_effect=AssertionError("Canceled input must not be decoded.")
        )
        with patch("sounddevice.InputStream", _FakeInputStream):
            backend.start_live_session(
                on_partial=lambda _text: self.fail("Canceled input must not emit partials."),
                on_complete=lambda result: (results.append(result), completed.set()),
                on_started=started.set,
            )
            self.assertTrue(started.wait(timeout=2))
            backend.cancel_live_session(wait=True)

        self.assertTrue(completed.is_set())
        self.assertFalse(results[0].success)
        self.assertIn("canceled", results[0].error.lower())
        backend.transcribe_file.assert_not_called()
        self.assertFalse(backend._live_session.is_running)
        backend.close()

    def test_live_vad_ignores_silence_and_keeps_speech(self) -> None:
        import numpy as np

        silence = np.zeros(16000, dtype="<i2").tobytes()
        speech = np.full(16000, 1000, dtype="<i2").tobytes()

        self.assertFalse(_LiveTranscriptionSession._has_any_speech(silence))
        self.assertTrue(_LiveTranscriptionSession._has_any_speech(speech))
        self.assertFalse(_LiveTranscriptionSession._has_recent_speech(silence))
        self.assertTrue(_LiveTranscriptionSession._has_recent_speech(speech))

    def test_live_server_transcription_uses_loopback_api_and_returns_text(self) -> None:
        class _Response:
            status = 200

            @staticmethod
            def read() -> bytes:
                return b'{"text":"  recognized phrase.\\n"}'

        connection = MagicMock()
        connection.getresponse.return_value = _Response()
        backend = WhisperCppBackend(VoiceConfig())
        process = MagicMock()
        process.poll.return_value = None
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            server = root / "whisper-server.exe"
            model = root / "model.bin"
            wav = root / "speech.wav"
            server.touch()
            model.touch()
            wav.write_bytes(b"test wav bytes")
            backend.config = VoiceConfig(
                whisper_server_executable_path=server,
                whisper_model_path=model,
            )
            with patch.object(
                backend,
                "_ensure_server",
                return_value=(process, 43210),
            ) as ensure_server, patch(
                "app.audio.whisper_cpp.http.client.HTTPConnection",
                return_value=connection,
            ) as connection_factory:
                first = backend.transcribe_file(str(wav), use_persistent_server=True)
                second = backend.transcribe_file(
                    str(wav),
                    use_persistent_server=True,
                    decode_profile="partial",
                )

        self.assertTrue(first.success)
        self.assertEqual(first.text, "recognized phrase.")
        self.assertEqual(second.text, first.text)
        self.assertEqual(ensure_server.call_count, 2)
        self.assertEqual(
            connection_factory.call_args_list,
            [call("127.0.0.1", 43210, timeout=60.0)] * 2,
        )
        request_bodies = [
            request_call.kwargs["body"]
            for request_call in connection.request.call_args_list
        ]
        for request_call in connection.request.call_args_list:
            self.assertEqual(request_call.args[:2], ("POST", "/inference"))
            self.assertIn(
                b'Content-Disposition: form-data; name="file"',
                request_call.kwargs["body"],
            )
        final_body = connection.request.call_args_list[0].kwargs["body"]
        partial_body = connection.request.call_args_list[1].kwargs["body"]
        self.assertIn(
            b'name="beam_size"\r\n\r\n5\r\n',
            final_body,
        )
        self.assertIn(
            b'name="beam_size"\r\n\r\n1\r\n',
            partial_body,
        )
        self.assertIn(
            b'name="temperature_inc"\r\n\r\n0.2\r\n',
            final_body,
        )
        self.assertIn(
            b'name="temperature_inc"\r\n\r\n0.0\r\n',
            partial_body,
        )
        for body in request_bodies:
            self.assertIn(
                b'Content-Disposition: form-data; name="no_speech_thold"',
                body,
            )
            self.assertIn(
                b'Content-Disposition: form-data; name="suppress_nst"',
                body,
            )


class TestKokoroTTS(unittest.TestCase):
    def test_pronunciation_normalization_changes_only_speech_copy(self) -> None:
        original = "WHIS helps WHIS users."

        self.assertEqual(normalize_speech_text(original), "Whiss helps Whiss users.")
        self.assertEqual(original, "WHIS helps WHIS users.")

    def test_worker_is_reused_for_streamed_speech(self) -> None:
        worker = _FakeWorker([{"success": True}, {"success": True}])

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )
            self.addCleanup(service.close)
            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker) as popen, patch(
                "sounddevice.OutputStream",
                side_effect=lambda **kwargs: _FakeOutputStream(**kwargs),
            ) as output_stream:
                first = service.speak("Hello WHIS.")
                second = service.speak("Hello again.")

        self.assertTrue(first.success)
        self.assertTrue(second.success)
        self.assertEqual(first.text, "Hello WHIS.")
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(output_stream.call_count, 1)
        self.assertEqual(worker.requests[0]["text"], "Hello Whiss.")
        self.assertTrue(worker.requests[0]["stream"])
        self.assertNotIn("output_path", worker.requests[0])

    def test_first_chunk_reaches_speaker_before_generation_completes(self) -> None:
        worker = _FakeWorker([{"success": True}], block_stream_completion=True)
        playback_started = threading.Event()
        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )
            self.addCleanup(service.close)
            timings: dict[str, float] = {}
            service._timing_observer = lambda name, at: timings.__setitem__(name, at)

            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker), patch(
                "sounddevice.OutputStream",
                side_effect=lambda **kwargs: _FakeOutputStream(
                    **kwargs,
                    on_output=lambda _audio: playback_started.set(),
                ),
            ):
                result_box = []
                thread = threading.Thread(
                    target=lambda: result_box.append(service.speak("Hi."))
                )
                thread.start()
                self.assertTrue(playback_started.wait(timeout=3))
                self.assertFalse(worker._completion_gate.is_set())
                worker._completion_gate.set()
                thread.join(timeout=3)

        self.assertFalse(thread.is_alive())
        self.assertTrue(result_box[0].success)
        self.assertLess(timings["first_chunk_available"], timings["playback_started"])
        self.assertIn("generation_started", timings)

    def test_warmup_loads_kokoro_in_the_reusable_worker(self) -> None:
        worker = _FakeWorker([{"success": True}])

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )
            self.addCleanup(service.close)
            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker) as popen:
                with patch(
                    "sounddevice.OutputStream",
                    side_effect=lambda **kwargs: _FakeOutputStream(**kwargs),
                ) as output_stream:
                    self.assertTrue(service.warm_up())

        self.assertEqual(popen.call_count, 1)
        self.assertEqual(output_stream.call_count, 1)
        self.assertEqual(worker.requests[0]["warmup"], True)
        self.assertEqual(worker.requests[0]["voice"], "bm_george")
        self.assertFalse(service.is_speaking)

    def test_streamed_sentence_chunks_preserve_order_on_one_output_stream(self) -> None:
        worker = _FakeWorker([{"success": True}, {"success": True}, {"success": True}])
        outputs = []
        timings: list[tuple[str, float]] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )
            self.addCleanup(service.close)
            service._timing_observer = lambda name, stamp: timings.append((name, stamp))

            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker), patch(
                "sounddevice.OutputStream",
                side_effect=lambda **kwargs: _FakeOutputStream(
                    **kwargs,
                    on_output=outputs.append,
                ),
            ) as output_stream:
                result = service.speak_sentences(("First sentence.", "Second sentence."))

        self.assertTrue(result.success)
        self.assertEqual(output_stream.call_count, 1)
        for event_name in (
            "tts_accepted",
            "generation_started",
            "first_chunk_available",
            "playback_started",
        ):
            self.assertEqual(
                sum(name == event_name for name, _stamp in timings),
                1,
                event_name,
            )
        event_times = dict(timings)
        self.assertLess(
            event_times["first_chunk_available"],
            event_times["playback_started"],
        )
        self.assertEqual(
            [request["text"] for request in worker.requests],
            ["First sentence.", "Second sentence."],
        )
        heard = [samples[:, 0] for samples in outputs]
        played = __import__("numpy").concatenate(heard)
        nonzero = played[played != 0]
        transition = next(index for index, value in enumerate(nonzero) if value > 0.15)
        self.assertTrue((nonzero[:transition] < 0.15).all())
        self.assertTrue((nonzero[transition:] > 0.15).all())

    def test_wav_export_path_remains_available(self) -> None:
        worker = _FakeWorker([{"success": True}])

        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )
            self.addCleanup(service.close)
            output_path = Path(temp_dir) / "export.wav"
            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker), patch.object(
                service, "_play_audio"
            ):
                result = service.speak("Export this sentence.", output_path=str(output_path))
            output_created = output_path.is_file()

        self.assertTrue(result.success)
        self.assertTrue(output_created)
        self.assertNotIn("stream", worker.requests[0])

    def test_stop_cancels_stream_and_clears_pending_chunks(self) -> None:
        worker = _FakeWorker([{"success": True}], block_stream_completion=True)
        playback_started = threading.Event()
        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = KokoroTTSService(
                VoiceConfig(kokoro_python_executable_path=python_path)
            )

            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker), patch(
                "sounddevice.OutputStream",
                side_effect=lambda **kwargs: _FakeOutputStream(
                    **kwargs,
                    on_output=lambda _audio: playback_started.set(),
                ),
            ):
                result_box = []
                thread = threading.Thread(
                    target=lambda: result_box.append(
                        service.speak_sentences(("First sentence.", "Second sentence."))
                    )
                )
                thread.start()
                self.assertTrue(playback_started.wait(timeout=3))
                service.stop_speaking()
                thread.join(timeout=3)

        self.assertFalse(thread.is_alive())
        self.assertFalse(result_box[0].success)
        self.assertIn("cancelled", result_box[0].error.lower())
        self.assertEqual(len(worker.requests), 1)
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


class TestPiperTTS(unittest.TestCase):
    def test_configured_audio_manager_uses_piper_without_fallback(self) -> None:
        from app.audio.audio_manager import AudioManager

        manager = AudioManager()

        self.assertEqual(manager.tts_backend, "piper")
        self.assertIsInstance(manager._tts, PiperTTSService)

    def test_piper_uses_shared_stream_and_reuses_its_worker(self) -> None:
        worker = _FakeWorker([{"success": True}, {"success": True}])
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            python_path = root / "python.exe"
            model_path = root / "voice.onnx"
            config_path = root / "voice.onnx.json"
            for path in (python_path, model_path, config_path):
                path.touch()
            service = PiperTTSService(VoiceConfig(
                piper_python_executable_path=python_path,
                piper_model_path=model_path,
                piper_config_path=config_path,
            ))
            self.addCleanup(service.close)
            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker) as popen, patch(
                "sounddevice.OutputStream",
                side_effect=lambda **kwargs: _FakeOutputStream(**kwargs),
            ) as output_stream:
                first = service.speak("Hello WHIS.")
                second = service.speak("Ready.")

        self.assertTrue(first.success)
        self.assertTrue(second.success)
        self.assertEqual(first.backend, "piper")
        self.assertEqual(popen.call_count, 1)
        self.assertEqual(output_stream.call_count, 1)
        self.assertEqual(worker.requests[0]["text"], "Hello Whiss.")
        self.assertTrue(worker.requests[0]["stream"])
        self.assertEqual(
            output_stream.call_args.kwargs["samplerate"],
            22050,
        )

    def test_missing_piper_assets_fail_without_kokoro_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            python_path = Path(temp_dir) / "python.exe"
            python_path.touch()
            service = PiperTTSService(VoiceConfig(
                piper_python_executable_path=python_path,
                piper_model_path=Path(temp_dir) / "missing.onnx",
                piper_config_path=Path(temp_dir) / "missing.onnx.json",
            ))
            with patch("app.audio.kokoro_tts.subprocess.Popen") as popen:
                result = service.speak("Hi.")

        self.assertFalse(result.success)
        self.assertEqual(result.backend, "piper")
        self.assertIn("Piper voice model not found", result.error)
        popen.assert_not_called()

    def test_piper_cancellation_stops_shared_playback_pipeline(self) -> None:
        worker = _FakeWorker([{"success": True}], block_stream_completion=True)
        playback_started = threading.Event()
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            python_path = root / "python.exe"
            model_path = root / "voice.onnx"
            config_path = root / "voice.onnx.json"
            for path in (python_path, model_path, config_path):
                path.touch()
            service = PiperTTSService(VoiceConfig(
                piper_python_executable_path=python_path,
                piper_model_path=model_path,
                piper_config_path=config_path,
            ))
            self.addCleanup(service.close)
            with patch("app.audio.kokoro_tts.subprocess.Popen", return_value=worker), patch(
                "sounddevice.OutputStream",
                side_effect=lambda **kwargs: _FakeOutputStream(
                    **kwargs,
                    on_output=lambda _audio: playback_started.set(),
                ),
            ):
                result_box = []
                thread = threading.Thread(
                    target=lambda: result_box.append(service.speak_sentences(
                        ("First sentence.", "Second sentence.")
                    ))
                )
                thread.start()
                self.assertTrue(playback_started.wait(timeout=3))
                service.stop_speaking()
                thread.join(timeout=3)

        self.assertFalse(thread.is_alive())
        self.assertFalse(result_box[0].success)
        self.assertEqual(result_box[0].backend, "piper")
        self.assertIn("cancelled", result_box[0].error.lower())
        self.assertEqual(len(worker.requests), 1)
