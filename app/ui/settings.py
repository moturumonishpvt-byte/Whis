"""Small persisted settings for the WHIS desktop interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from app.ai.model_manager import PROJECT_ROOT
from app.ai.router import RoutingPolicy
from app.audio.voice_config import VoiceConfig

DEFAULT_UI_SETTINGS_PATH = PROJECT_ROOT / "config" / "ui.yaml"
_ROUTING_MODES = {policy.value for policy in RoutingPolicy}


@dataclass(frozen=True)
class UISettings:
    routing_mode: str = RoutingPolicy.AUTO.value
    manual_model_id: str = ""
    voice_enabled: bool = True
    tts_enabled: bool = False
    confirm_agent_actions: bool = True
    cloud_enabled: bool = True
    use_server: bool = False

    def __post_init__(self) -> None:
        mode = self.routing_mode.strip().lower()
        if mode not in _ROUTING_MODES:
            raise ValueError(f"Unsupported routing mode: {self.routing_mode}")
        object.__setattr__(self, "routing_mode", mode)
        for name in ("voice_enabled", "tts_enabled", "confirm_agent_actions", "cloud_enabled", "use_server"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> UISettings:
        allowed = cls.__dataclass_fields__.keys()
        return cls(**{key: values[key] for key in allowed if key in values})


class UISettingsStore:
    """Load and save UI preferences without storing credentials."""

    def __init__(self, path: Path | str = DEFAULT_UI_SETTINGS_PATH) -> None:
        self.path = Path(path)

    def load(self) -> UISettings:
        voice_config = VoiceConfig.load()
        if not self.path.exists():
            return UISettings(
                voice_enabled=voice_config.voice_enabled,
                tts_enabled=voice_config.tts_enabled,
            )
        try:
            with self.path.open("r", encoding="utf-8") as settings_file:
                values = yaml.safe_load(settings_file)
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Could not load WHIS UI settings: {exc}") from exc
        if values is None:
            return UISettings(
                voice_enabled=voice_config.voice_enabled,
                tts_enabled=voice_config.tts_enabled,
            )
        if not isinstance(values, dict):
            raise ValueError("WHIS UI settings must be a YAML mapping.")
        try:
            voice_defaults = {
                "voice_enabled": voice_config.voice_enabled,
                "tts_enabled": voice_config.tts_enabled,
            }
            return UISettings.from_mapping({**voice_defaults, **values})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid WHIS UI settings: {exc}") from exc

    def save(self, settings: UISettings) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                yaml.safe_dump(asdict(settings), sort_keys=True),
                encoding="utf-8",
            )
        except OSError as exc:
            raise ValueError(f"Could not save WHIS UI settings: {exc}") from exc
