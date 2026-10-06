"""Kokoro-backed speech synthesis with a reusable isolated worker process."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
from typing import Optional
import wave

from app.audio.text_to_speech import SpeechSynthesisResult
from app.audio.voice_config import VoiceConfig

logger = logging.getLogger(__name__)
_WHIS_WORD = re.compile(r"\bWHIS\b", re.IGNORECASE)
_MAX_SPEECH_CHARS = 4096


def normalize_speech_text(text: str) -> str:
    """Normalize WHIS pronunciation only in the text sent to speech synthesis."""
    return _WHIS_WORD.sub("Whiss", text)


class KokoroTTSService:
    """Own and reuse a Kokoro worker, serializing output and supporting stop."""

    def __init__(self, config: Optional[VoiceConfig] = None) -> None:
        self.config = config or VoiceConfig.load()
        self._worker: Optional[subprocess.Popen[str]] = None
        self._worker_lock = threading.Lock()
        self._speech_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._speaking = False
        self._synthesizing = False
        self._cancel_event: Optional[threading.Event] = None

    @property
    def is_speaking(self) -> bool:
        with self._state_lock:
            return self._speaking

    def _start_worker(self) -> subprocess.Popen[str]:
        if self._worker is not None and self._worker.poll() is None:
            return self._worker
        python = self.config.resolve_path(self.config.kokoro_python_executable_path)
        if not python.is_file():
            raise FileNotFoundError(f"Kokoro Python executable not found: {python}")
        worker_script = Path(__file__).with_name("kokoro_worker.py")
        self._worker = subprocess.Popen(
            [str(python), str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        return self._worker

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
                backend="kokoro",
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
                backend="kokoro",
                error="Voice output is disabled in voice configuration.",
            )
        if not text or not text.strip():
            return SpeechSynthesisResult(
                success=False, text=text, backend="kokoro", error="Text cannot be empty."
            )
        if len(text) > _MAX_SPEECH_CHARS:
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend="kokoro",
                error=f"Text exceeds {_MAX_SPEECH_CHARS} characters.",
            )

        temporary_path: Optional[Path] = None
        audio_path: Optional[Path] = None
        cancel_event = threading.Event()
        try:
            if output_path is None:
                fd, name = tempfile.mkstemp(prefix="whis-kokoro-", suffix=".wav")
                os.close(fd)
                temporary_path = Path(name)
                audio_path = temporary_path
            else:
                audio_path = Path(output_path)
                audio_path.parent.mkdir(parents=True, exist_ok=True)

            with self._state_lock:
                self._speaking = True
                self._synthesizing = True
                self._cancel_event = cancel_event

            with self._worker_lock:
                worker = self._start_worker()
                if worker.stdin is None or worker.stdout is None:
                    raise RuntimeError("Kokoro worker pipes are unavailable.")
                worker.stdin.write(json.dumps({
                    "text": normalize_speech_text(text),
                    "voice": self.config.kokoro_voice,
                    "language": self.config.kokoro_language,
                    "sample_rate": self.config.kokoro_sample_rate,
                    "rate": max(-10, min(10, rate)),
                    "volume": max(0, min(100, volume)),
                    "output_path": str(audio_path),
                }) + "\n")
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
                    return SpeechSynthesisResult(
                        success=False,
                        text=text,
                        backend="kokoro",
                        error="Speech was cancelled.",
                    )
                if response is None:
                    raise RuntimeError("Kokoro worker exited without a response.")
                if not response.get("success"):
                    raise RuntimeError(str(response.get("error", "Kokoro synthesis failed.")))

            if not audio_path.is_file() or audio_path.stat().st_size == 0:
                raise RuntimeError("Kokoro did not create a WAV file.")
            with self._state_lock:
                self._synthesizing = False
            self._play_audio(audio_path, cancel_event)
            if cancel_event.is_set():
                return SpeechSynthesisResult(
                    success=False,
                    text=text,
                    backend="kokoro",
                    error="Speech was cancelled.",
                )
            return SpeechSynthesisResult(
                success=True,
                text=text,
                backend="kokoro",
                output_path=str(audio_path) if output_path is not None else None,
            )
        except Exception as exc:
            logger.warning("Kokoro speech failed: %s", exc)
            return SpeechSynthesisResult(
                success=False,
                text=text,
                backend="kokoro",
                output_path=str(audio_path) if output_path is not None else None,
                error=str(exc),
            )
        finally:
            with self._state_lock:
                self._speaking = False
                self._synthesizing = False
                self._cancel_event = None
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _timeout_worker(self, worker: subprocess.Popen[str]) -> None:
        if worker.poll() is None:
            logger.warning("Terminating Kokoro worker after synthesis timeout.")
            worker.kill()

    def _play_audio(self, path: Path, cancel_event: threading.Event) -> None:
        import numpy as np
        import sounddevice as sd

        with wave.open(str(path), "rb") as wav_file:
            if wav_file.getsampwidth() != 2:
                raise RuntimeError("Kokoro WAV output is not 16-bit PCM.")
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
            if event is not None:
                event.set()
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
