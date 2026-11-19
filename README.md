# WHIS

### Personal AI Assistant for Windows

WHIS is a modular, local-first AI assistant designed to act as an intelligent operating layer for Windows.

It combines local AI models, tool execution, memory, automation, vision, and intelligent model routing to understand requests and perform tasks instead of simply generating responses.

## Desktop interface

Launch WHIS with `.venv\Scripts\python.exe -m app.main`. The Tkinter desktop
window connects to the existing router, agent, memory, and audio services.
The Voice button explicitly records from the configured microphone and
transcribes locally with whisper.cpp. Kokoro speech output runs in the
isolated `.tts-venv`; voice paths and devices are configured in
`config/voice.yaml`. WHIS does not listen in the background. UI preferences
are stored in `config/ui.yaml` and do not contain cloud credentials.

## Core Architecture

```text
User
 ↓
WHIS
 ↓
Understand → Plan → Route → Execute → Observe → Verify → Respond
 ↓
AI Models + Tools + Memory + Automation
