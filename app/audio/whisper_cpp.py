"""On-demand microphone recording and local whisper.cpp transcription."""

from __future__ import annotations

import logging
import http.client
import json
import re
import socket
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from queue import Empty, Queue
from typing import Callable, Optional, Protocol

from app.audio.speech_to_text import SpeechResult
from app.audio.voice_config import VoiceConfig

logger = logging.getLogger(__name__)
_SAMPLE_RATE = 16000
_LIVE_DECODE_INTERVAL_SECONDS = 1.0
_LIVE_MIN_AUDIO_SECONDS = 0.8
_LIVE_VAD_RMS_THRESHOLD = 180.0
_WHISPER_SERVER_START_TIMEOUT_SECONDS = 60.0
_TIMESTAMP_LINE = re.compile(
    r"^\s*\[\d{2}:\d{2}:\d{2}[.,]\d+\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d+\]\s*"
)


def parse_whisper_transcript(output: str) -> str:
    """Return transcript text, discarding whisper.cpp timestamps and blank lines."""
    lines = []
    for line in output.splitlines():
        cleaned = _TIMESTAMP_LINE.sub("", line).strip()
        if cleaned:
            lines.append(cleaned)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


class WhisperCppBackend:
    """Run short-lived whisper.cpp transcription processes."""

    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        self._live_lock = threading.Lock()
        self._live_session: Optional[_LiveTranscriptionSession] = None
        self._server_lock = threading.Lock()
        self._server_process: Optional[subprocess.Popen[bytes]] = None
        self._server_port: Optional[int] = None

    def warm_up(self) -> bool:
        """Load the configured local Whisper model into the persistent server."""
        if not self.config.voice_enabled:
            return False
        try:
            self._ensure_server()
            return True
        except Exception as exc:
            logger.warning("Whisper server warm-up failed: %s", exc)
            return False

    def start_live_session(
        self,
        on_partial: Callable[[str], None],
        on_complete: Callable[[SpeechResult], None],
        on_started: Callable[[], None],
    ) -> None:
        """Start microphone capture and incremental local decoding in a worker."""
        if not self.config.voice_enabled:
            raise RuntimeError("Voice input is disabled.")
        with self._live_lock:
            if self._live_session is not None and self._live_session.is_running:
                raise RuntimeError("A live transcription session is already active.")
            session = _LiveTranscriptionSession(
                self,
                on_partial=on_partial,
                on_complete=on_complete,
                on_started=on_started,
            )
            self._live_session = session
            session.start()

    def stop_live_session(self) -> None:
        """Stop microphone capture and keep the final decode enabled."""
        with self._live_lock:
            session = self._live_session
        if session is not None:
            session.stop()

    def cancel_live_session(self, wait: bool = False) -> None:
        """Cancel microphone capture and active Whisper decoding."""
        with self._live_lock:
            session = self._live_session
        if session is not None:
            session.cancel()
            if wait:
                session.join()

    def close(self) -> None:
        """Cancel an active session and release its worker before shutdown."""
        self.cancel_live_session(wait=True)
        with self._server_lock:
            self._stop_server_locked()

    def record_and_transcribe(
        self,
        duration_seconds: Optional[float] = None,
        device: object = ...,
    ) -> SpeechResult:
        if not self.config.voice_enabled:
            return SpeechResult(success=False, backend="whisper.cpp", error="Voice input is disabled.")
        duration = duration_seconds or self.config.recording_duration_seconds
        selected_device = (
            self.config.microphone_device if device is ... else device
        )
        if duration <= 0:
            return SpeechResult(success=False, backend="whisper.cpp", error="Recording duration must be positive.")
        try:
            import sounddevice as sd

            input_info = sd.query_devices(selected_device, kind="input")
            if input_info["max_input_channels"] < 1:
                raise RuntimeError("Selected audio device has no microphone input.")
            sample_rate = _SAMPLE_RATE
            frames = sd.rec(
                int(duration * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
                device=selected_device,
            )
            sd.wait()
            with tempfile.TemporaryDirectory(prefix="whis-stt-") as temp_dir:
                wav_path = Path(temp_dir) / "microphone.wav"
                with wave.open(str(wav_path), "wb") as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(sample_rate)
                    wav_file.writeframes(frames.tobytes())
                return self.transcribe_file(str(wav_path), duration_seconds=duration)
        except Exception as exc:
            logger.warning("Microphone transcription unavailable: %s", exc)
            return SpeechResult(
                success=False,
                backend="whisper.cpp",
                error="Could not access the configured microphone or finish recording.",
            )

    def transcribe_file(
        self,
        audio_path: str,
        duration_seconds: Optional[float] = None,
        *,
        cancel_event: Optional[threading.Event] = None,
        use_persistent_server: bool = False,
    ) -> SpeechResult:
        model = self.config.resolve_path(self.config.whisper_model_path)
        if not use_persistent_server:
            executable = self.config.resolve_path(self.config.whisper_executable_path)
        else:
            executable = self.config.resolve_path(
                self.config.whisper_server_executable_path
            )
        if not executable.is_file():
            return SpeechResult(
                success=False,
                backend="whisper.cpp",
                error=f"whisper.cpp {'server' if use_persistent_server else 'CLI'} executable not found: {executable}",
                duration_seconds=duration_seconds,
            )
        if not model.is_file():
            return SpeechResult(
                success=False,
                backend="whisper.cpp",
                error=f"Whisper model not found: {model}",
                duration_seconds=duration_seconds,
            )
        audio = Path(audio_path)
        if not audio.is_file() or audio.stat().st_size == 0:
            return SpeechResult(
                success=False,
                backend="whisper.cpp",
                error="Audio recording is missing or empty.",
                duration_seconds=duration_seconds,
            )
        if use_persistent_server:
            if cancel_event is not None and cancel_event.is_set():
                return SpeechResult(
                    success=False,
                    backend="whisper.cpp",
                    error="Speech transcription was canceled.",
                    duration_seconds=duration_seconds,
                )
            try:
                transcript = self._transcribe_with_server(
                    audio,
                    duration_seconds=duration_seconds,
                    cancel_event=cancel_event or threading.Event(),
                )
            except subprocess.TimeoutExpired:
                return SpeechResult(
                    success=False,
                    backend="whisper.cpp",
                    error="Speech transcription timed out.",
                    duration_seconds=duration_seconds,
                )
            except (OSError, http.client.HTTPException, json.JSONDecodeError, RuntimeError) as exc:
                logger.warning("whisper.cpp server transcription failed: %s", exc)
                return SpeechResult(
                    success=False,
                    backend="whisper.cpp",
                    error=f"Whisper server transcription failed: {exc}",
                    duration_seconds=duration_seconds,
                )
            if cancel_event is not None and cancel_event.is_set():
                return SpeechResult(
                    success=False,
                    backend="whisper.cpp",
                    error="Speech transcription was canceled.",
                    duration_seconds=duration_seconds,
                )
            if not transcript:
                return SpeechResult(
                    success=False,
                    backend="whisper.cpp",
                    error="No speech was recognized.",
                    duration_seconds=duration_seconds,
                )
            return SpeechResult(
                success=True,
                text=transcript,
                backend="whisper.cpp",
                duration_seconds=duration_seconds,
            )
        try:
            with tempfile.TemporaryDirectory(prefix="whis-whisper-") as temp_dir:
                output_base = Path(temp_dir) / "transcript"
                command = [
                    str(executable),
                    "-m", str(model),
                    "-f", str(audio.resolve()),
                    "-otxt",
                    "-of", str(output_base),
                    "-np",
                    "-nt",
                    "-l", "en",
                    "-t", str(self.config.whisper_threads),
                    "--no-gpu",
                ]
                timeout = max(60.0, (duration_seconds or 0.0) * 4.0)
                if cancel_event is None:
                    result = subprocess.run(
                        command,
                        capture_output=True,
                        text=True,
                        timeout=timeout,
                        check=False,
                    )
                else:
                    result = self._run_cancellable(command, timeout, cancel_event)
                    if result is None:
                        return SpeechResult(
                            success=False,
                            backend="whisper.cpp",
                            error="Speech transcription was canceled.",
                            duration_seconds=duration_seconds,
                        )
                if result.returncode != 0:
                    logger.warning(
                        "whisper.cpp exited with code %s: %s",
                        result.returncode,
                        result.stderr.strip(),
                    )
                    return SpeechResult(
                        success=False,
                        backend="whisper.cpp",
                        error="whisper.cpp transcription failed. Check the WHIS log.",
                        duration_seconds=duration_seconds,
                    )
                transcript_file = output_base.with_suffix(".txt")
                raw_text = (
                    transcript_file.read_text(encoding="utf-8-sig")
                    if transcript_file.is_file()
                    else result.stdout
                )
                text = parse_whisper_transcript(raw_text)
                if not text:
                    return SpeechResult(
                        success=False,
                        backend="whisper.cpp",
                        error="No speech was recognized.",
                        duration_seconds=duration_seconds,
                    )
                return SpeechResult(
                    success=True,
                    text=text,
                    backend="whisper.cpp",
                    duration_seconds=duration_seconds,
                )
        except subprocess.TimeoutExpired:
            return SpeechResult(
                success=False,
                backend="whisper.cpp",
                error="Speech transcription timed out.",
                duration_seconds=duration_seconds,
            )
        except (OSError, UnicodeError) as exc:
            logger.warning("whisper.cpp transcription failed: %s", exc)
            return SpeechResult(
                success=False,
                backend="whisper.cpp",
                error=f"Speech transcription failed: {exc}",
                duration_seconds=duration_seconds,
            )

    def _ensure_server(
        self,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[subprocess.Popen[bytes], int]:
        with self._server_lock:
            process = self._server_process
            port = self._server_port
            if process is not None and process.poll() is None and port is not None:
                return process, port

            executable = self.config.resolve_path(
                self.config.whisper_server_executable_path
            )
            model = self.config.resolve_path(self.config.whisper_model_path)
            if not executable.is_file():
                raise FileNotFoundError(f"whisper.cpp server executable not found: {executable}")
            if not model.is_file():
                raise FileNotFoundError(f"Whisper model not found: {model}")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as port_socket:
                port_socket.bind(("127.0.0.1", 0))
                port = int(port_socket.getsockname()[1])
            process = subprocess.Popen(
                [
                    str(executable),
                    "-m", str(model),
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "-t", str(self.config.whisper_threads),
                    "-ng",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._server_process = process
            self._server_port = port
            deadline = time.monotonic() + _WHISPER_SERVER_START_TIMEOUT_SECONDS
            while time.monotonic() < deadline:
                if cancel_event is not None and cancel_event.is_set():
                    self._stop_server_locked()
                    raise RuntimeError("Speech transcription was canceled.")
                if process.poll() is not None:
                    self._stop_server_locked()
                    raise RuntimeError(
                        f"whisper.cpp server exited during startup with code {process.returncode}."
                    )
                try:
                    connection = http.client.HTTPConnection(
                        "127.0.0.1", port, timeout=0.5
                    )
                    try:
                        connection.request("GET", "/health")
                        response = connection.getresponse()
                        response.read()
                        if response.status == 200:
                            return process, port
                    finally:
                        connection.close()
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.1)
            self._stop_server_locked()
            raise TimeoutError("whisper.cpp server did not become ready.")

    def _stop_server_locked(self) -> None:
        process = self._server_process
        self._server_process = None
        self._server_port = None
        if process is None or process.poll() is not None:
            return
        try:
            process.terminate()
        except OSError:
            if process.poll() is not None:
                return
            raise
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                if process.poll() is not None:
                    return
                raise
            process.wait(timeout=3)

    def _transcribe_with_server(
        self,
        audio: Path,
        *,
        duration_seconds: Optional[float],
        cancel_event: threading.Event,
    ) -> str:
        process, port = self._ensure_server(cancel_event)
        if cancel_event.is_set():
            return ""
        boundary = f"----whis-{threading.get_ident()}-{time.monotonic_ns()}"
        fields = (
            ("response_format", "json"),
            ("temperature", "0.0"),
            ("temperature_inc", "0.2"),
            ("language", "en"),
            ("best_of", "5"),
            ("beam_size", "5"),
        )
        body_parts: list[bytes] = []
        for name, value in fields:
            body_parts.append(
                (
                    f"--{boundary}\r\n"
                    f"Content-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                    f"{value}\r\n"
                ).encode("utf-8")
            )
        body_parts.append(
            (
                f"--{boundary}\r\n"
                f"Content-Disposition: form-data; name=\"file\"; "
                f"filename=\"{audio.name}\"\r\n"
                "Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8")
            + audio.read_bytes()
            + b"\r\n"
        )
        body_parts.append(f"--{boundary}--\r\n".encode("ascii"))
        request_body = b"".join(body_parts)
        timeout = max(60.0, (duration_seconds or 0.0) * 4.0)
        outcome: Queue[tuple[Optional[str], Optional[Exception]]] = Queue(maxsize=1)

        def send_request() -> None:
            connection = http.client.HTTPConnection(
                "127.0.0.1", port, timeout=timeout
            )
            try:
                connection.request(
                    "POST",
                    "/inference",
                    body=request_body,
                    headers={
                        "Content-Type": f"multipart/form-data; boundary={boundary}",
                        "Content-Length": str(len(request_body)),
                    },
                )
                response = connection.getresponse()
                payload = response.read()
                if response.status != 200:
                    raise RuntimeError(
                        f"whisper.cpp server returned HTTP {response.status}."
                    )
                parsed = json.loads(payload.decode("utf-8"))
                outcome.put((parse_whisper_transcript(str(parsed.get("text", ""))), None))
            except Exception as exc:
                outcome.put((None, exc))
            finally:
                connection.close()

        request_thread = threading.Thread(
            target=send_request,
            name="whis-whisper-server-request",
            daemon=True,
        )
        request_thread.start()
        deadline = time.monotonic() + timeout
        while True:
            try:
                text, error = outcome.get(timeout=0.1)
                if error is not None:
                    if cancel_event.is_set():
                        return ""
                    if process.poll() is not None:
                        raise RuntimeError(
                            "whisper.cpp server exited during transcription."
                        ) from error
                    raise error
                return text or ""
            except Empty:
                if cancel_event.is_set():
                    with self._server_lock:
                        if self._server_process is process:
                            self._stop_server_locked()
                    request_thread.join(timeout=2)
                    return ""
                if time.monotonic() >= deadline:
                    with self._server_lock:
                        if self._server_process is process:
                            self._stop_server_locked()
                    request_thread.join(timeout=2)
                    raise subprocess.TimeoutExpired("/inference", timeout)

    @staticmethod
    def _run_cancellable(
        command: list[str],
        timeout: float,
        cancel_event: threading.Event,
    ) -> Optional[subprocess.CompletedProcess[str]]:
        """Run whisper.cpp with periodic cancellation checks."""
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        deadline = time.monotonic() + timeout
        while True:
            if cancel_event.is_set():
                process.terminate()
                try:
                    process.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
                return None
            try:
                stdout, stderr = process.communicate(timeout=0.1)
                return subprocess.CompletedProcess(
                    command, process.returncode or 0, stdout, stderr
                )
            except subprocess.TimeoutExpired:
                if time.monotonic() >= deadline:
                    process.kill()
                    stdout, stderr = process.communicate()
                    raise subprocess.TimeoutExpired(
                        command, timeout, output=stdout, stderr=stderr
                    )


class _StoppableInputStream(Protocol):
    def stop(self, ignore_errors: bool = True) -> None: ...


class _LiveTranscriptionSession:
    """Capture one utterance and replace rolling hypotheses with newer text."""

    def __init__(
        self,
        backend: WhisperCppBackend,
        *,
        on_partial: Callable[[str], None],
        on_complete: Callable[[SpeechResult], None],
        on_started: Callable[[], None],
    ) -> None:
        self.backend = backend
        self.config = backend.config
        self.on_partial = on_partial
        self.on_complete = on_complete
        self.on_started = on_started
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._audio_event = threading.Event()
        self._audio_lock = threading.Lock()
        self._audio_chunks: list[bytes] = []
        self._stream_lock = threading.Lock()
        self._input_stream: Optional[_StoppableInputStream] = None
        self._stream_stop_thread: Optional[threading.Thread] = None
        self._thread = threading.Thread(
            target=self._run,
            name="whis-live-transcription",
            daemon=False,
        )
        self._running = threading.Event()

    @property
    def is_running(self) -> bool:
        return self._running.is_set()

    def start(self) -> None:
        self._running.set()
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._audio_event.set()
        with self._stream_lock:
            stream = self._input_stream
            if stream is None or self._stream_stop_thread is not None:
                return
            self._stream_stop_thread = threading.Thread(
                target=self._stop_input_stream,
                args=(stream,),
                name="whis-microphone-stop",
                daemon=False,
            )
            self._stream_stop_thread.start()

    @staticmethod
    def _stop_input_stream(stream: _StoppableInputStream) -> None:
        import sounddevice as sd

        try:
            stream.stop(ignore_errors=True)
        except (sd.PortAudioError, OSError) as exc:
            logger.warning("Could not stop the microphone stream cleanly: %s", exc)

    def cancel(self) -> None:
        self._cancel_event.set()
        self.stop()

    def join(self) -> None:
        if threading.current_thread() is not self._thread:
            self._thread.join()

    def _capture_callback(self, indata, _frames, _time_info, status) -> None:
        if status:
            logger.warning("Microphone stream reported an audio status: %s", status)
        chunk = indata.tobytes()
        with self._audio_lock:
            self._audio_chunks.append(chunk)
        self._audio_event.set()

    def _snapshot_audio(self) -> bytes:
        with self._audio_lock:
            return b"".join(self._audio_chunks)

    @staticmethod
    def _has_recent_speech(audio: bytes) -> bool:
        import numpy as np

        recent = audio[-int(_SAMPLE_RATE * 0.5) * 2:]
        if not recent:
            return False
        samples = np.frombuffer(recent, dtype="<i2").astype(np.float32)
        return float(np.sqrt(np.mean(samples * samples))) >= _LIVE_VAD_RMS_THRESHOLD

    @staticmethod
    def _has_any_speech(audio: bytes) -> bool:
        import numpy as np

        samples = np.frombuffer(audio, dtype="<i2").astype(np.float32)
        window_size = _SAMPLE_RATE // 2
        for start in range(0, len(samples), window_size):
            window = samples[start:start + window_size]
            if window.size and float(np.sqrt(np.mean(window * window))) >= _LIVE_VAD_RMS_THRESHOLD:
                return True
        return False

    def _transcribe_audio(self, audio: bytes) -> SpeechResult:
        duration = len(audio) / (_SAMPLE_RATE * 2)
        with tempfile.TemporaryDirectory(prefix="whis-live-stt-") as temp_dir:
            wav_path = Path(temp_dir) / "microphone.wav"
            with wave.open(str(wav_path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(_SAMPLE_RATE)
                wav_file.writeframes(audio)
            return self.backend.transcribe_file(
                str(wav_path),
                duration_seconds=duration,
                cancel_event=self._cancel_event,
                use_persistent_server=True,
            )

    def _run(self) -> None:
        selected_device = self.config.microphone_device
        result = SpeechResult(
            success=False,
            backend="whisper.cpp",
            error="Could not access the configured microphone or finish recording.",
        )
        try:
            import sounddevice as sd

            executable = self.config.resolve_path(
                self.config.whisper_server_executable_path
            )
            model = self.config.resolve_path(self.config.whisper_model_path)
            if not executable.is_file():
                result = SpeechResult(
                    success=False,
                    backend="whisper.cpp",
                    error=f"whisper.cpp server executable not found: {executable}",
                )
                return
            if not model.is_file():
                result = SpeechResult(
                    success=False,
                    backend="whisper.cpp",
                    error=f"Whisper model not found: {model}",
                )
                return
            input_info = sd.query_devices(selected_device, kind="input")
            if input_info["max_input_channels"] < 1:
                raise RuntimeError("Selected audio device has no microphone input.")

            last_decode_at = time.monotonic()
            last_partial = ""
            previous_words: list[str] = []
            while not self._stop_event.is_set() and not self._cancel_event.is_set():
                with sd.InputStream(
                    samplerate=_SAMPLE_RATE,
                    channels=1,
                    dtype="int16",
                    device=selected_device,
                    blocksize=1024,
                    callback=self._capture_callback,
                ) as stream:
                    with self._stream_lock:
                        self._input_stream = stream
                    try:
                        self.on_started()
                        while not self._stop_event.is_set() and not self._cancel_event.is_set():
                            if not stream.active:
                                raise RuntimeError("The microphone input stream stopped unexpectedly.")
                            self._audio_event.wait(timeout=0.1)
                            self._audio_event.clear()
                            if self._stop_event.is_set() or self._cancel_event.is_set():
                                break
                            now = time.monotonic()
                            if now - last_decode_at < _LIVE_DECODE_INTERVAL_SECONDS:
                                continue
                            last_decode_at = now
                            audio = self._snapshot_audio()
                            duration = len(audio) / (_SAMPLE_RATE * 2)
                            if duration < _LIVE_MIN_AUDIO_SECONDS or not self._has_recent_speech(audio):
                                continue
                            partial = self._transcribe_audio(audio)
                            if self._cancel_event.is_set():
                                break
                            if partial.success and partial.text and partial.text != last_partial:
                                words = partial.text.split()
                                stable_words = 0
                                while (
                                    stable_words < len(words)
                                    and stable_words < len(previous_words)
                                    and words[stable_words] == previous_words[stable_words]
                                ):
                                    stable_words += 1
                                provisional = words[stable_words:]
                                stable = words[:stable_words]
                                display_text = " ".join((*stable, *provisional))
                                self.on_partial(display_text)
                                previous_words = words
                                last_partial = partial.text
                    finally:
                        with self._stream_lock:
                            if self._input_stream is stream:
                                self._input_stream = None

            if self._cancel_event.is_set():
                result = SpeechResult(
                    success=False,
                    backend="whisper.cpp",
                    error="Speech transcription was canceled.",
                )
            else:
                audio = self._snapshot_audio()
                if not audio:
                    result = SpeechResult(
                        success=False,
                        backend="whisper.cpp",
                        error="No speech was captured.",
                        duration_seconds=0.0,
                    )
                elif not self._has_any_speech(audio):
                    result = SpeechResult(
                        success=False,
                        backend="whisper.cpp",
                        error="No speech was recognized.",
                        duration_seconds=len(audio) / (_SAMPLE_RATE * 2),
                    )
                else:
                    result = self._transcribe_audio(audio)
        except Exception as exc:
            logger.warning("Live microphone transcription failed: %s", exc)
            result = SpeechResult(
                success=False,
                backend="whisper.cpp",
                error="Could not access the configured microphone or finish recording.",
            )
        finally:
            stop_thread = self._stream_stop_thread
            if stop_thread is not None:
                stop_thread.join()
            try:
                self.on_complete(result)
            except Exception:
                logger.exception("Live transcription completion callback failed.")
            finally:
                self._running.clear()
