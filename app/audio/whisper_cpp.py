"""On-demand microphone recording and local whisper.cpp transcription."""

from __future__ import annotations

import logging
from dataclasses import replace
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
from typing import Callable, Literal, Optional, Protocol

from app.audio.speech_to_text import SpeechResult
from app.audio.voice_config import VoiceConfig

logger = logging.getLogger(__name__)
_SAMPLE_RATE = 16000
_LIVE_DECODE_INTERVAL_SECONDS = 0.75
_LIVE_MIN_AUDIO_SECONDS = 1.6
_LIVE_MIN_NEW_AUDIO_SECONDS = 0.5
_LIVE_PARTIAL_WINDOW_SECONDS = 20.0
_LIVE_VAD_RMS_THRESHOLD = 180.0
_FINAL_VAD_PADDING_SECONDS = 0.25
_WHISPER_SERVER_START_TIMEOUT_SECONDS = 60.0
_BLANK_TRANSCRIPT_MARKERS = {"[blank_audio]", "[silence]"}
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


def _speech_activity_regions(
    audio: bytes,
    *,
    minimum_duration_seconds: float = 0.25,
) -> list[tuple[int, int]]:
    import numpy as np

    samples = np.frombuffer(audio, dtype="<i2")
    if samples.size == 0:
        return []
    frame_samples = int(_SAMPLE_RATE * 0.02)
    frame_count = (samples.size + frame_samples - 1) // frame_samples
    padded = np.zeros(frame_count * frame_samples, dtype=np.float32)
    padded[:samples.size] = samples
    frames = padded.reshape(frame_count, frame_samples)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    noise_floor = min(float(np.percentile(rms, 20)), 150.0)
    threshold = max(_LIVE_VAD_RMS_THRESHOLD, noise_floor * 3.0)
    active = rms >= threshold
    active_indices = np.flatnonzero(active)
    if active_indices.size == 0:
        return []

    regions: list[tuple[int, int]] = []
    start = previous = int(active_indices[0])
    max_gap_frames = 5
    minimum_frames = max(1, int(minimum_duration_seconds / 0.02))
    for raw_index in active_indices[1:]:
        index = int(raw_index)
        if index - previous - 1 > max_gap_frames:
            if previous - start + 1 >= minimum_frames:
                regions.append((start * frame_samples, (previous + 1) * frame_samples))
            start = index
        previous = index
    if previous - start + 1 >= minimum_frames:
        regions.append((start * frame_samples, min(samples.size, (previous + 1) * frame_samples)))
    return regions


def _trim_silence(
    audio: bytes,
    *,
    padding_seconds: float = _FINAL_VAD_PADDING_SECONDS,
) -> tuple[bytes, float, float]:
    """Trim low-energy edge frames while retaining padding around speech."""
    import numpy as np

    samples = np.frombuffer(audio, dtype="<i2")
    if samples.size == 0:
        return b"", 0.0, 0.0
    regions = _speech_activity_regions(audio)
    duration = samples.size / _SAMPLE_RATE
    if not regions:
        return b"", duration, 0.0
    padding_samples = int(padding_seconds * _SAMPLE_RATE)
    start = max(0, regions[0][0] - padding_samples)
    end = min(samples.size, regions[-1][1] + padding_samples)
    trimmed = samples[start:end].tobytes()
    leading = start / _SAMPLE_RATE
    trailing = (samples.size - end) / _SAMPLE_RATE
    return trimmed, leading, trailing


class WhisperCppBackend:
    """Run short-lived whisper.cpp transcription processes."""

    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        self._live_lock = threading.Lock()
        self._live_session: Optional[_LiveTranscriptionSession] = None
        self._server_lock = threading.Lock()
        self._server_process: Optional[subprocess.Popen[bytes]] = None
        self._server_port: Optional[int] = None
        self._partial_backend_lock = threading.Lock()
        self._partial_backend: Optional["WhisperCppBackend"] = None

    def warm_up(self) -> bool:
        """Load the configured Whisper models into their persistent servers."""
        if not self.config.voice_enabled:
            return False
        try:
            self._ensure_server()

            partial_setting = self.config.whisper_partial_model_path
            if partial_setting is not None:
                final_model = self.config.resolve_path(self.config.whisper_model_path)
                partial_model = self.config.resolve_path(partial_setting)

                if partial_model != final_model:
                    partial_backend = self._get_partial_backend()
                    if partial_backend is not self and not partial_backend.warm_up():
                        return False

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
        """Cancel an active session and release all local Whisper workers."""
        self.cancel_live_session(wait=True)
        with self._server_lock:
            self._stop_server_locked()
        with self._partial_backend_lock:
            partial_backend = self._partial_backend
            self._partial_backend = None
        if partial_backend is not None:
            partial_backend.close()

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
        decode_profile: Literal["partial", "final"] = "final",
    ) -> SpeechResult:
        if decode_profile == "partial" and self.config.whisper_partial_model_path:
            final_model = self.config.resolve_path(self.config.whisper_model_path)
            partial_model = self.config.resolve_path(
                self.config.whisper_partial_model_path
            )
            if partial_model != final_model:
                partial_backend = self._get_partial_backend()
                return partial_backend.transcribe_file(
                    audio_path,
                    duration_seconds=duration_seconds,
                    cancel_event=cancel_event,
                    use_persistent_server=use_persistent_server,
                    decode_profile="partial",
                )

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
                    decode_profile=decode_profile,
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
                    "-tp", "0.0",
                    "-tpi", "0.2",
                    "-bo", "5",
                    "-bs", "5",
                    "-nth", "0.6",
                    "-sns",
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

    def _get_partial_backend(self) -> "WhisperCppBackend":
        final_model = self.config.resolve_path(self.config.whisper_model_path)
        partial_setting = self.config.whisper_partial_model_path
        if partial_setting is None:
            return self

        partial_model = self.config.resolve_path(partial_setting)
        if partial_model == final_model:
            return self

        with self._partial_backend_lock:
            if self._partial_backend is None:
                partial_config = replace(
                    self.config,
                    whisper_model_path=partial_setting,
                    whisper_partial_model_path=partial_setting,
                )
                self._partial_backend = WhisperCppBackend(partial_config)
            return self._partial_backend

    def transcribe_partial_file(
        self,
        audio_path: str,
        duration_seconds: Optional[float] = None,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> SpeechResult:
        backend = self._get_partial_backend()
        return backend.transcribe_file(
            audio_path,
            duration_seconds=duration_seconds,
            cancel_event=cancel_event,
            use_persistent_server=True,
            decode_profile="partial",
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
                    "-mc", "0",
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
        decode_profile: Literal["partial", "final"],
    ) -> str:
        process, port = self._ensure_server(cancel_event)
        if cancel_event.is_set():
            return ""
        boundary = f"----whis-{threading.get_ident()}-{time.monotonic_ns()}"
        if decode_profile == "partial":
            fields = (
                ("response_format", "json"),
                ("temperature", "0.0"),
                ("temperature_inc", "0.0"),
                ("language", "en"),
                ("best_of", "1"),
                ("beam_size", "1"),
                ("no_speech_thold", "0.6"),
                ("suppress_nst", "true"),
            )
        else:
            fields = (
                ("response_format", "json"),
                ("temperature", "0.0"),
                ("temperature_inc", "0.2"),
                ("language", "en"),
                ("best_of", "5"),
                ("beam_size", "5"),
                ("no_speech_thold", "0.6"),
                ("suppress_nst", "true"),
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
        self.final_silence_trimmed = (0.0, 0.0)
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
        recent = audio[-int(_SAMPLE_RATE * 0.5) * 2:]
        return bool(
            _speech_activity_regions(
                recent,
                minimum_duration_seconds=0.12,
            )
        )

    @staticmethod
    def _has_any_speech(audio: bytes) -> bool:
        return bool(_speech_activity_regions(audio))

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
                decode_profile="partial",
            )

    @staticmethod
    def _meaningful_partial(text: str) -> list[str]:
        cleaned = parse_whisper_transcript(text)
        if cleaned.casefold() in _BLANK_TRANSCRIPT_MARKERS:
            return []
        return cleaned.split()

    @staticmethod
    def _common_stable_prefix(
        previous: list[str],
        current: list[str],
    ) -> list[str]:
        stable: list[str] = []
        for previous_word, current_word in zip(previous, current):
            previous_key = re.sub(r"\W", "", previous_word).casefold()
            current_key = re.sub(r"\W", "", current_word).casefold()
            if not previous_key or previous_key != current_key:
                break
            stable.append(current_word)
        return stable

    @staticmethod
    def _needs_partial_decode(audio_bytes: int, last_decoded_audio_bytes: int) -> bool:
        return (
            audio_bytes - last_decoded_audio_bytes
            >= _LIVE_MIN_NEW_AUDIO_SECONDS * _SAMPLE_RATE * 2
        )

    @staticmethod
    def _partial_audio_window(audio: bytes) -> bytes:
        window_bytes = int(_LIVE_PARTIAL_WINDOW_SECONDS * _SAMPLE_RATE * 2)
        return audio[-window_bytes:]

    def _transcribe_final_audio(self, audio: bytes) -> SpeechResult:
        trimmed, leading, trailing = _trim_silence(audio)
        self.final_silence_trimmed = (leading, trailing)
        if not trimmed or not self._has_any_speech(trimmed):
            return SpeechResult(
                success=False,
                backend="whisper.cpp",
                error="No speech was recognized.",
                duration_seconds=0.0,
            )
        duration = len(trimmed) / (_SAMPLE_RATE * 2)
        with tempfile.TemporaryDirectory(prefix="whis-live-stt-final-") as temp_dir:
            wav_path = Path(temp_dir) / "microphone.wav"
            with wave.open(str(wav_path), "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(_SAMPLE_RATE)
                wav_file.writeframes(trimmed)
            return self.backend.transcribe_file(
                str(wav_path),
                duration_seconds=duration,
                cancel_event=self._cancel_event,
                use_persistent_server=False,
                decode_profile="final",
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
            last_decoded_audio_bytes = 0
            previous_words: list[str] = []
            has_published_hypothesis = False
            last_published_partial = ""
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
                            audio = self._snapshot_audio()
                            duration = len(audio) / (_SAMPLE_RATE * 2)
                            if (
                                duration < _LIVE_MIN_AUDIO_SECONDS
                                or not self._needs_partial_decode(
                                    len(audio),
                                    last_decoded_audio_bytes,
                                )
                                or not self._has_recent_speech(audio)
                            ):
                                continue
                            last_decode_at = now
                            last_decoded_audio_bytes = len(audio)
                            partial_audio = self._partial_audio_window(audio)
                            partial = self._transcribe_audio(partial_audio)
                            if self._cancel_event.is_set():
                                break
                            if partial.success and partial.text:
                                words = self._meaningful_partial(partial.text)
                                if len(words) >= 2:
                                    stable = self._common_stable_prefix(
                                        previous_words,
                                        words,
                                    )
                                    if not has_published_hypothesis:
                                        display_text = " ".join(words)
                                        has_published_hypothesis = True
                                    elif len(stable) >= 2:
                                        display_text = " ".join(stable)
                                    else:
                                        display_text = ""
                                    if (
                                        display_text
                                        and display_text != last_published_partial
                                    ):
                                        self.on_partial(display_text)
                                        last_published_partial = display_text
                                    previous_words = words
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
                else:
                    result = self._transcribe_final_audio(audio)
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

