"""WHIS audio package.

Exports:
    AudioManager  — unified STT/TTS API
    transcribe    — function shortcut for STT
    speak         — function shortcut for TTS
"""

from app.audio.audio_manager import AudioManager
from app.audio.kokoro_tts import KokoroTTSService, normalize_speech_text
from app.audio.piper_tts import PiperTTSService
from app.audio.speech_to_text import SpeechResult, transcribe
from app.audio.text_to_speech import SpeechSynthesisResult, speak
from app.audio.voice_config import VoiceConfig
from app.audio.whisper_cpp import WhisperCppBackend, parse_whisper_transcript

__all__ = [
    "AudioManager",
    "KokoroTTSService",
    "PiperTTSService",
    "SpeechResult",
    "SpeechSynthesisResult",
    "VoiceConfig",
    "WhisperCppBackend",
    "normalize_speech_text",
    "parse_whisper_transcript",
    "speak",
    "transcribe",
]
