"""Piper-backed speech synthesis using the shared continuous playback pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from app.audio.kokoro_tts import KokoroTTSService, normalize_speech_text
from app.audio.voice_config import VoiceConfig


class PiperTTSService(KokoroTTSService):
    """Own and reuse a local Piper worker, serializing output and supporting stop."""

    backend_name = "piper"

    @property
    def sample_rate(self) -> int:
        return self.config.piper_sample_rate

    def _worker_command(self) -> list[str]:
        python = self.config.resolve_path(self.config.piper_python_executable_path)
        if not python.is_file():
            raise FileNotFoundError(f"Piper Python executable not found: {python}")
        model = self.config.resolve_path(self.config.piper_model_path)
        config = self.config.resolve_path(self.config.piper_config_path)
        if not model.is_file():
            raise FileNotFoundError(f"Piper voice model not found: {model}")
        if not config.is_file():
            raise FileNotFoundError(f"Piper voice configuration not found: {config}")
        worker_script = Path(__file__).with_name("piper_worker.py")
        return [str(python), str(worker_script), str(model), str(config)]

    def _warmup_request(self) -> dict[str, object]:
        return {"warmup": True}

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
            "rate": max(-10, min(10, rate)),
            "volume": max(0, min(100, volume)),
            "sample_rate": self.sample_rate,
        }
        if stream:
            request["stream"] = True
        elif output_path is not None:
            request["output_path"] = str(output_path)
        return request
