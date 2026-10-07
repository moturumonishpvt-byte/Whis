"""Kokoro speech synthesis and the shared isolated-worker playback pipeline."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import re
import subprocess
import threading
import time
from queue import Empty, Queue
from typing import Callable, Optional
import wave

from app.audio.text_to_speech import SpeechSynthesisResult
from app.audio.voice_config import VoiceConfig

logger = logging.getLogger(__name__)
_WHIS_WORD = re.compile(r"\bWHIS\b", re.IGNORECASE)
_MAX_SPEECH_CHARS = 4096
_STREAM_QUEUE_CHUNKS = 8


@dataclass
class _PlaybackState:
    audio_queue: Queue[object]
    producer_done: threading.Event
    cancel_event: threading.Event
    playback_finished: threading.Event = field(default_factory=threading.Event)
    first_playback_time: list[float] = field(default_factory=list)
    current_chunk: Optional[object] = None
    chunk_offset: int = 0


def normalize_speech_text(text: str) -> str:
    """Normalize WHIS pronunciation only in the text sent to speech synthesis."""
    return _WHIS_WORD.sub("Whiss", text)


class KokoroTTSService:
    """Own and reuse a speech worker, serializing output and supporting stop."""

    backend_name = "kokoro"

    def __init__(self, config: Optional[VoiceConfig] = None) -> None:
        self.config = config or VoiceConfig.load()
        self._worker: Optional[subprocess.Popen[str]] = None
        self._worker_lock = threading.Lock()
        self._stream_lifecycle_lock = threading.Lock()
        self._speech_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._speaking = False
        self._synthesizing = False
        self._cancel_event: Optional[threading.Event] = None
        self._output_stream: Optional[object] = None
        self._playback_state: Optional[_PlaybackState] = None
        self._timing_observer: Optional[Callable[[str, float], None]] = None

    @property
    def sample_rate(self) -> int:
        return self.config.kokoro_sample_rate

    def _worker_command(self) -> list[str]:
        python = self.config.resolve_path(self.config.kokoro_python_executable_path)
        if not python.is_file():
            raise FileNotFoundError(f"Kokoro Python executable not found: {python}")
        worker_script = Path(__file__).with_name("kokoro_worker.py")
        return [str(python), str(worker_script)]

    def _warmup_request(self) -> dict[str, object]:
        return {
            "warmup": True,
            "language": self.config.kokoro_language,
            "voice": self.config.kokoro_voice,
        }

    def _synthesis_request(
        self,
        text: str,
        rate: int,
        volume: int,
        *,
        stream: bool,
        output_path: Optional[Path] = None,
    ) -> dict[str, object]:
        request: dict[str, object] = {
            "text": normalize_speech_text(text),
            "voice": self.config.kokoro_voice,
            "language": self.config.kokoro_language,
            "sample_rate": self.sample_rate,
            "rate": max(-10, min(10, rate)),
            "volume": max(0, min(100, volume)),
        }
        if stream:
            request["stream"] = True
        elif output_path is not None:
            request["output_path"] = str(output_path)
        return request

    @property
    def is_speaking(self) -> bool:
        with self._state_lock:
            return self._speaking

    def _start_worker(self) -> subprocess.Popen[str]:
        if self._worker is not None and self._worker.poll() is None:
            return self._worker
        self._worker = subprocess.Popen(
            self._worker_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        return self._worker

    def warm_up(self) -> bool:
        """Load and warm the configured speech pipeline before first use."""
        if not self.config.tts_enabled:
            return False
        with self._state_lock:
            cancel_event = threading.Event()
            self._synthesizing = True
            self._cancel_event = cancel_event
        try:
            with self._worker_lock:
                worker = self._start_worker()
                if worker.stdin is None or worker.stdout is None:
                    raise RuntimeError(f"{self.backend_name} worker pipes are unavailable.")
                worker.stdin.write(json.dumps(self._warmup_request()) + "\n")
                worker.stdin.flush()
                timer = threading.Timer(
                    self.config.synthesis_timeout_seconds,
                    self._timeout_worker,
                    args=(worker,),
                )
                timer.start()
                response: object = None
                try:
                    response_line = worker.stdout.readline()
                    while response_line:
                        try:
                            response = json.loads(response_line)
                        except json.JSONDecodeError:
                            logger.debug("Ignoring non-protocol output from Kokoro worker.")
                            response_line = worker.stdout.readline()
                            continue
                        if isinstance(response, dict):
                            break
                        response_line = worker.stdout.readline()
                finally:
                    timer.cancel()
                if cancel_event.is_set():
                    return False
                if not response_line or not isinstance(response, dict) or not response.get("success"):
                    error = response.get("error") if isinstance(response, dict) else None
                    raise RuntimeError(
                        str(error or f"{self.backend_name.capitalize()} pipeline warm-up failed.")
                    )
            self._ensure_output_stream()
            return True
        except Exception as exc:
            logger.warning("%s warm-up failed: %s", self.backend_name.capitalize(), exc)
            return False
        finally:
            with self._state_lock:
                if self._cancel_event is cancel_event:
                    self._synthesizing = False
                    self._cancel_event = None

    def speak(
        self,
        text: str,
        output_path: Optional[str] = None,
        rate: int = 0,
        volume: int = 100,
    ) -> SpeechSynthesisResult:
        if not self._speech_lock.acquire(blocking=False):
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error="Another speech request is already active.",
            )
        try:
            return self._speak_locked(text, output_path, rate, volume)
        finally:
            self._speech_lock.release()

    def _speak_locked(
        self,
        text: str,
        output_path: Optional[str],
        rate: int,
        volume: int,
    ) -> SpeechSynthesisResult:
        if not self.config.tts_enabled:
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error="Voice output is disabled in voice configuration.",
            )
        if not text or not text.strip():
            return SpeechSynthesisResult(
                success=False, text=text, backend=self.backend_name, error="Text cannot be empty."
            )
        if len(text) > _MAX_SPEECH_CHARS:
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error=f"Text exceeds {_MAX_SPEECH_CHARS} characters.",
            )

        audio_path: Optional[Path] = None
        if output_path is None:
            return self._stream_sentences_locked((text,), rate=rate, volume=volume)
        cancel_event = threading.Event()
        try:
            audio_path = Path(output_path)
            audio_path.parent.mkdir(parents=True, exist_ok=True)

            with self._state_lock:
                self._speaking = True
                self._cancel_event = cancel_event

            self._synthesize_audio(text, audio_path, rate, volume, cancel_event)
            if cancel_event.is_set():
                return SpeechSynthesisResult(
                    success=False,
                    text=text,
                    backend=self.backend_name,
                    error="Speech was cancelled.",
                )
            self._play_audio(audio_path, cancel_event)
            if cancel_event.is_set():
                return SpeechSynthesisResult(
                    success=False,
                    text=text,
                    backend=self.backend_name,
                    error="Speech was cancelled.",
                )
            return SpeechSynthesisResult(
                success=True,
                text=text,
                backend=self.backend_name,
                output_path=str(audio_path) if output_path is not None else None,
            )
        except Exception as exc:
            logger.warning("%s speech failed: %s", self.backend_name.capitalize(), exc)
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                output_path=str(audio_path) if output_path is not None else None,
                error=str(exc),
            )
        finally:
            with self._state_lock:
                self._speaking = False
                self._synthesizing = False
                self._cancel_event = None

    def speak_sentences(self, sentences: tuple[str, ...]) -> SpeechSynthesisResult:
        """Stream ordered speech chunks through one continuous speaker stream."""
        text = " ".join(sentences)
        if not self._speech_lock.acquire(blocking=False):
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error="Another speech request is already active.",
            )
        if not self.config.tts_enabled:
            self._speech_lock.release()
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error="Voice output is disabled in voice configuration.",
            )
        if not sentences or any(not sentence.strip() for sentence in sentences):
            self._speech_lock.release()
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error="Speech sentences cannot be empty.",
            )

        try:
            return self._stream_sentences_locked(sentences)
        finally:
            self._speech_lock.release()

    def _stream_sentences_locked(
        self,
        sentences: tuple[str, ...],
        rate: int = 0,
        volume: int = 100,
    ) -> SpeechSynthesisResult:
        text = " ".join(sentences)
        self._record_timing("tts_accepted")
        if not self.config.tts_enabled:
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error="Voice output is disabled in voice configuration.",
            )
        if not sentences or any(not sentence.strip() for sentence in sentences):
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error="Speech sentences cannot be empty.",
            )

        cancel_event = threading.Event()
        audio_queue: Queue[object] = Queue(maxsize=_STREAM_QUEUE_CHUNKS)
        producer_done = threading.Event()
        playback_state = _PlaybackState(audio_queue, producer_done, cancel_event)
        generation_started = threading.Event()
        first_chunk_available = threading.Event()
        errors: list[Exception] = []
        with self._state_lock:
            self._speaking = True
            self._cancel_event = cancel_event
            self._playback_state = playback_state

        def generate_audio() -> None:
            try:
                for sentence in sentences:
                    if cancel_event.is_set():
                        return
                    self._stream_synthesize_audio(
                        sentence,
                        audio_queue,
                        rate,
                        volume,
                        cancel_event,
                        generation_started,
                        first_chunk_available,
                    )
            except Exception as exc:
                errors.append(exc)
                cancel_event.set()
            finally:
                producer_done.set()

        producer = threading.Thread(
            target=generate_audio,
            name=f"whis-{self.backend_name}-audio-stream",
            daemon=False,
        )
        try:
            with self._worker_lock:
                self._start_worker()
            self._ensure_output_stream()
            producer.start()
            deadline = time.monotonic() + self.config.synthesis_timeout_seconds * max(
                1, len(sentences)
            )
            while not playback_state.playback_finished.wait(timeout=0.05):
                if cancel_event.is_set():
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"{self.backend_name.capitalize()} speaker playback timed out."
                    )
            producer.join()
            if playback_state.first_playback_time:
                self._record_timing(
                    "playback_started",
                    playback_state.first_playback_time[0],
                )
            if cancel_event.is_set():
                error = str(errors[0]) if errors else "Speech was cancelled."
                return SpeechSynthesisResult(
                    success=False,
                    text=text,
                    backend=self.backend_name,
                    error=error,
                )
            if errors:
                raise errors[0]
            return SpeechSynthesisResult(success=True, text=text, backend=self.backend_name)
        except Exception as exc:
            cancel_event.set()
            self.stop_speaking()
            logger.warning("%s sentence playback failed: %s", self.backend_name.capitalize(), exc)
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend=self.backend_name,
                error=str(exc),
            )
        finally:
            if cancel_event.is_set():
                self._clear_audio_queue(audio_queue)
            if producer.ident is not None:
                producer.join()
            with self._state_lock:
                self._speaking = False
                self._synthesizing = False
                self._cancel_event = None
                self._playback_state = None

    def _ensure_output_stream(self) -> None:
        with self._stream_lifecycle_lock:
            with self._state_lock:
                if self._output_stream is not None:
                    return
            import sounddevice as sd

            stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                device=self.config.audio_output_device,
                callback=self._output_callback,
            )
            with self._state_lock:
                self._output_stream = stream
            try:
                stream.start()
            except Exception:
                with self._state_lock:
                    if self._output_stream is stream:
                        self._output_stream = None
                stream.close()
                raise

    def _output_callback(self, outdata, frames, _time_info, _status) -> None:
        import numpy as np

        outdata.fill(0)
        with self._state_lock:
            state = self._playback_state
        if state is None:
            return
        if state.cancel_event.is_set():
            state.current_chunk = None
            state.playback_finished.set()
            return
        written = 0
        while written < frames:
            if (
                state.current_chunk is None
                or state.chunk_offset >= len(state.current_chunk)
            ):
                try:
                    state.current_chunk = np.asarray(
                        state.audio_queue.get_nowait(),
                        dtype=np.float32,
                    )
                    state.chunk_offset = 0
                except Empty:
                    if state.producer_done.is_set():
                        state.playback_finished.set()
                    break
            available = min(
                frames - written,
                len(state.current_chunk) - state.chunk_offset,
            )
            outdata[written:written + available, 0] = state.current_chunk[
                state.chunk_offset:state.chunk_offset + available
            ]
            written += available
            state.chunk_offset += available
        if not state.first_playback_time and np.any(outdata):
            state.first_playback_time.append(time.monotonic())

    def _record_timing(self, event: str, timestamp: Optional[float] = None) -> None:
        measured_at = time.monotonic() if timestamp is None else timestamp
        logger.debug("%s timing %s at %.6f", self.backend_name.capitalize(), event, measured_at)
        if self._timing_observer is not None:
            self._timing_observer(event, measured_at)

    @staticmethod
    def _clear_audio_queue(audio_queue: Queue[object]) -> None:
        while True:
            try:
                audio_queue.get_nowait()
            except Empty:
                return

    def _stream_synthesize_audio(
        self,
        text: str,
        audio_queue: Queue[object],
        rate: int,
        volume: int,
        cancel_event: threading.Event,
        generation_started: threading.Event,
        first_chunk_available: threading.Event,
    ) -> None:
        with self._state_lock:
            self._synthesizing = True
            self._cancel_event = cancel_event
        try:
            if cancel_event.is_set():
                raise RuntimeError("Speech was cancelled.")
            with self._worker_lock:
                worker = self._start_worker()
                if worker.stdin is None or worker.stdout is None:
                    raise RuntimeError(f"{self.backend_name} worker pipes are unavailable.")
                if not generation_started.is_set():
                    generation_started.set()
                    self._record_timing("generation_started")
                worker.stdin.write(json.dumps(self._synthesis_request(
                    text, rate, volume, stream=True
                )) + "\n")
                worker.stdin.flush()
                timer = threading.Timer(
                    self.config.synthesis_timeout_seconds,
                    self._timeout_worker,
                    args=(worker,),
                )
                timer.start()
                try:
                    while True:
                        response_line = worker.stdout.readline()
                        if not response_line:
                            if cancel_event.is_set():
                                raise RuntimeError("Speech was cancelled.")
                            raise RuntimeError(
                                f"{self.backend_name.capitalize()} worker exited without a response."
                            )
                        try:
                            response = json.loads(response_line)
                        except json.JSONDecodeError:
                            logger.debug("Ignoring non-protocol output from Kokoro worker.")
                            continue
                        if not isinstance(response, dict):
                            continue
                        if response.get("type") == "startup_error":
                            raise RuntimeError(str(response.get("error", "Speech worker failed to start.")))
                        if response.get("type") == "audio_chunk":
                            import numpy as np

                            samples = np.frombuffer(
                                base64.b64decode(str(response.get("data", ""))),
                                dtype="<f4",
                            ).copy()
                            if samples.size == 0:
                                continue
                            if cancel_event.is_set():
                                raise RuntimeError("Speech was cancelled.")
                            if not first_chunk_available.is_set():
                                first_chunk_available.set()
                                self._record_timing("first_chunk_available")
                            audio_queue.put(
                                samples,
                                timeout=self.config.synthesis_timeout_seconds,
                            )
                            continue
                        if response.get("type") == "complete":
                            if not response.get("success"):
                                raise RuntimeError(str(
                                    response.get(
                                        "error",
                                        f"{self.backend_name.capitalize()} synthesis failed.",
                                    )
                                ))
                            if not first_chunk_available.is_set():
                                raise RuntimeError(
                                    f"{self.backend_name.capitalize()} returned no audio chunks."
                                )
                            return
                finally:
                    timer.cancel()
        finally:
            with self._state_lock:
                if self._cancel_event is cancel_event:
                    self._synthesizing = False

    def _synthesize_audio(
        self,
        text: str,
        audio_path: Path,
        rate: int,
        volume: int,
        cancel_event: threading.Event,
    ) -> None:
        with self._state_lock:
            self._synthesizing = True
            self._cancel_event = cancel_event
        try:
            if cancel_event.is_set():
                raise RuntimeError("Speech was cancelled.")
            with self._worker_lock:
                worker = self._start_worker()
                if worker.stdin is None or worker.stdout is None:
                    raise RuntimeError(f"{self.backend_name} worker pipes are unavailable.")
                worker.stdin.write(json.dumps(self._synthesis_request(
                    text, rate, volume, stream=False, output_path=audio_path
                )) + "\n")
                worker.stdin.flush()
                timer = threading.Timer(
                    self.config.synthesis_timeout_seconds,
                    self._timeout_worker,
                    args=(worker,),
                )
                timer.start()
                response: Optional[dict[str, object]] = None
                try:
                    response_line = worker.stdout.readline()
                    while response_line:
                        try:
                            response = json.loads(response_line)
                        except json.JSONDecodeError:
                            logger.debug("Ignoring non-protocol output from Kokoro worker.")
                            response_line = worker.stdout.readline()
                            continue
                        if not isinstance(response, dict):
                            response_line = worker.stdout.readline()
                            continue
                        break
                finally:
                    timer.cancel()
                if cancel_event.is_set():
                    raise RuntimeError("Speech was cancelled.")
                if response is None:
                    raise RuntimeError(
                        f"{self.backend_name.capitalize()} worker exited without a response."
                    )
                if not response.get("success"):
                    raise RuntimeError(str(response.get(
                        "error", f"{self.backend_name.capitalize()} synthesis failed."
                    )))
            if not audio_path.is_file() or audio_path.stat().st_size == 0:
                raise RuntimeError(
                    f"{self.backend_name.capitalize()} did not create a WAV file."
                )
        finally:
            with self._state_lock:
                if self._cancel_event is cancel_event:
                    self._synthesizing = False

    def _timeout_worker(self, worker: subprocess.Popen[str]) -> None:
        if worker.poll() is None:
            logger.warning("Terminating Kokoro worker after synthesis timeout.")
            worker.kill()

    def _play_audio(self, path: Path, cancel_event: threading.Event) -> None:
        import numpy as np
        import sounddevice as sd

        with wave.open(str(path), "rb") as wav_file:
            if wav_file.getsampwidth() != 2:
                raise RuntimeError(
                    f"{self.backend_name.capitalize()} WAV output is not 16-bit PCM."
                )
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            audio = np.frombuffer(wav_file.readframes(wav_file.getnframes()), dtype="<i2")
            if channels > 1:
                audio = audio.reshape(-1, channels)
        if cancel_event.is_set():
            return
        sd.play(
            audio,
            samplerate=sample_rate,
            device=self.config.audio_output_device,
            blocking=True,
        )

    def stop_speaking(self) -> None:
        with self._state_lock:
            event = self._cancel_event
            worker = self._worker if self._synthesizing else None
            synthesizing = self._synthesizing
            stream = self._output_stream
            playback_state = self._playback_state
            if event is not None:
                event.set()
        if playback_state is not None:
            self._clear_audio_queue(playback_state.audio_queue)
            playback_state.playback_finished.set()
        if synthesizing and worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=2)
            with self._state_lock:
                if self._worker is worker:
                    self._worker = None
        if stream is None:
            try:
                import sounddevice as sd
            except ImportError:
                logger.debug("sounddevice unavailable while stopping speech playback.")
            else:
                try:
                    sd.stop()
                except sd.PortAudioError as exc:
                    logger.debug("No active audio stream to stop: %s", exc)

    def close(self) -> None:
        self.stop_speaking()
        with self._stream_lifecycle_lock:
            with self._state_lock:
                stream = self._output_stream
                self._output_stream = None
            if stream is not None:
                try:
                    stream.abort()
                except Exception as exc:
                    logger.debug("Could not abort %s output stream: %s", self.backend_name, exc)
                try:
                    stream.close()
                except Exception as exc:
                    logger.debug("Could not close %s output stream: %s", self.backend_name, exc)
        with self._worker_lock:
            worker = self._worker
            self._worker = None
            if worker is not None and worker.poll() is None:
                if worker.stdin is not None:
                    worker.stdin.close()
                try:
                    worker.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    worker.terminate()
                    try:
                        worker.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        worker.kill()
                        worker.wait(timeout=2)
