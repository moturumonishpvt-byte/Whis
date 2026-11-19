"""Configuration for local WHIS speech input and output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import yaml

from app.ai.model_manager import PROJECT_ROOT

DEFAULT_VOICE_CONFIG_PATH = PROJECT_ROOT / "config" / "voice.yaml"
PathSetting = Union[str, Path]
DeviceSetting = Optional[Union[int, str]]


@dataclass(frozen=True)
class VoiceConfig:
    microphone_device: DeviceSetting = None
    recording_duration_seconds: float = 5.0
    whisper_executable_path: PathSetting = (
        "runtime/whisper/whisper.cpp-1.9.4/build/bin/Release/whisper-cli.exe"
    )
    whisper_server_executable_path: PathSetting = (
        "runtime/whisper/whisper.cpp-1.9.4/build/bin/Release/whisper-server.exe"
    )
    whisper_model_path: PathSetting = "models/whisper/ggml-small.en.bin"
    whisper_partial_model_path: Optional[PathSetting] = None
    whisper_threads: int = 4
    tts_provider: str = "piper"
    piper_python_executable_path: PathSetting = ".tts-venv/Scripts/python.exe"
    piper_model_path: PathSetting = "models/piper/en_GB-alan-medium.onnx"
    piper_config_path: PathSetting = "models/piper/en_GB-alan-medium.onnx.json"
    piper_voice: str = "en_GB-alan-medium"
    piper_language: str = "en_GB"
    piper_sample_rate: int = 22050
    kokoro_python_executable_path: PathSetting = ".tts-venv/Scripts/python.exe"
    kokoro_voice: str = "bm_george"
    kokoro_language: str = "b"
    kokoro_sample_rate: int = 24000
    audio_output_device: DeviceSetting = None
    voice_enabled: bool = True
    tts_enabled: bool = True
    synthesis_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        if self.recording_duration_seconds <= 0:
            raise ValueError("recording_duration_seconds must be positive.")
        if self.kokoro_sample_rate <= 0:
            raise ValueError("kokoro_sample_rate must be positive.")
        if self.piper_sample_rate <= 0:
            raise ValueError("piper_sample_rate must be positive.")
        if self.synthesis_timeout_seconds <= 0:
            raise ValueError("synthesis_timeout_seconds must be positive.")
        if self.whisper_threads < 1:
            raise ValueError("whisper_threads must be at least 1.")
        if not self.kokoro_voice.strip() or not self.kokoro_language.strip():
            raise ValueError("Kokoro voice and language must not be empty.")
        if self.tts_provider not in {"piper", "kokoro"}:
            raise ValueError("tts_provider must be either 'piper' or 'kokoro'.")
        if not self.piper_voice.strip() or not self.piper_language.strip():
            raise ValueError("Piper voice and language must not be empty.")
        if not isinstance(self.voice_enabled, bool) or not isinstance(self.tts_enabled, bool):
            raise ValueError("voice_enabled and tts_enabled must be booleans.")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> VoiceConfig:
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: values[key] for key in allowed if key in values})

    @classmethod
    def load(cls, path: PathSetting = DEFAULT_VOICE_CONFIG_PATH) -> VoiceConfig:
        config_path = Path(path)
        if not config_path.is_absolute():
            config_path = PROJECT_ROOT / config_path
        if not config_path.exists():
            return cls()
        try:
            values = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Could not load WHIS voice configuration: {exc}") from exc
        if values is None:
            return cls()
        if not isinstance(values, dict):
            raise ValueError("WHIS voice configuration must be a YAML mapping.")
        try:
            return cls.from_mapping(values)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid WHIS voice configuration: {exc}") from exc

    def resolve_path(self, value: PathSetting) -> Path:
        path = Path(value)
        return path if path.is_absolute() else PROJECT_ROOT / path

