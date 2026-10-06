"""On-demand microphone recording and local whisper.cpp transcription."""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Optional

from app.audio.speech_to_text import SpeechResult
from app.audio.voice_config import VoiceConfig

logger = logging.getLogger(__name__)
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
            sample_rate = 16000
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
    ) -> SpeechResult:
        executable = self.config.resolve_path(self.config.whisper_executable_path)
        model = self.config.resolve_path(self.config.whisper_model_path)
        if not executable.is_file():
            return SpeechResult(
                success=False,
                backend="whisper.cpp",
                error=f"whisper.cpp executable not found: {executable}",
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
        try:
            with tempfile.TemporaryDirectory(prefix="whis-whisper-") as temp_dir:
                output_base = Path(temp_dir) / "transcript"
                result = subprocess.run(
                    [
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
                    ],
                    capture_output=True,
                    text=True,
                    timeout=max(60.0, (duration_seconds or 0.0) * 4.0),
                    check=False,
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
