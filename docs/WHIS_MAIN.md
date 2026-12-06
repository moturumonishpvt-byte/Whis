# WHIS Project Vision and Architecture

## 1. Project Identity

WHIS (Windows Host Intelligent System) is a modular, local-first personal AI assistant for Windows. It combines local `llama.cpp` models, speech, memory/RAG, vision/OCR, tools, automation, MCP, and an autonomous software-engineering engine to act as an operating-layer assistant rather than a text-only chatbot.

The project is Windows-oriented, loops the user through natural conversation and controlled execution, and is designed to preserve the user's data and system control. Existing integration includes a Tkinter desktop application and a VSCodium/VS Code extension.

## 2. Ultimate Goal

The long-term goal is to operate the laptop and perform everyday activities through natural voice communication, with minimal or no physical interaction. Intended outcomes include:

- Opening applications and websites.
- Issuing system and application commands.
- Performing everyday computer and file activities.
- Maintaining natural voice or text conversation.
- Coordinating coding, analysis, testing, and reporting tasks.
- Using vision, OCR, memory, scheduling, and automation as those capabilities mature.

Detailed requirements for additional real-world domains have not yet been supplied; do not invent them.

## 3. Functional Vision

WHIS is intended to:

- Understand a request and conversation context.
- Select or allow manual selection of an appropriate local model.
- Plan and execute bounded actions.
- Use read-only or mutating tools only under the permission model.
- Observe and verify outcomes.
- Report success or failure honestly.
- Preserve conversation and task history.
- Provide spoken and written responses.

## 4. Architecture

### Core Layers

- `app/ai/`: model registry, inference, routing, HTTP clients, RAM/lifecycle management, and cloud adapters.
- `core/model_manager/`: centralized `llama-server` process lifecycle and model registry coordination.
- `app/memory/`: memory records, vector storage, embeddings, retrieval, reranking, and SQLite-backed persistence.
- `app/audio/`: Whisper.cpp STT and Piper/Kokoro TTS integrations.
- `app/vision/` and `app/models/`: screen capture, camera, image understanding, and OCR engines.
- `app/tools/`: filesystem, terminal, Git, test, application, browser, and engineering tools.
- `app/agents/`: assistant planning/execution/observation/verification and specialist agents.
- `app/engineering/`: project intelligence, dependency-aware plans, task persistence, browser automation, and the autonomous engine.
- `app/mcp/`: stdio JSON-RPC MCP client/server lifecycle and dynamic tool wrapping.
- `app/api/`: loopback HTTP REST and SSE API.
- `app/ui/`: Tkinter desktop facade/window/settings and notification/tray integration.
- `whis-agent/`: VS Code/VSCodium TypeScript extension and webview.
- `config/`: model registries, model/voice/UI settings, permissions, logging, and automation configuration.

### Execution Principles

- Local one-shot CLI inference remains available.
- Persistent `llama-server` execution is explicit opt-in through `use_server=True`.
- One heavy model should remain active at a time.
- External model processes are not owned or terminated by WHIS unless positively launched and tracked by WHIS.
- Server/HTTP failures must be explicit; server mode must not silently fall back to CLI.
- Engineering writes and destructive actions require workspace containment and appropriate confirmation.

## 5. Current Capabilities and Future Vision

### Implemented

- Desktop and API entry points.
- Local model registry and model lifecycle coordination.
- Auto and strict manual model selection.
- Local text chat, routing, fallback metadata, and conversation context.
- Engineering planning and specialist orchestration.
- Workspace-aware tools and SQLite task persistence.
- VS Code/VSCodium task interface with live task state/report views.
- Permission-aware HTTP tool execution and task cancellation.
- STT/TTS modules and desktop voice controls, subject to local runtime availability.
- HTTP vision, OCR, embeddings, reranking, and memory integration in source.

### Partially Implemented

- Real vision/OCR hardware verification.
- Desktop UI and voice baseline stability.
- Release hardening and full-suite verification.
- External browser/application and operating-system integrations.
- Voice-first everyday laptop control.
- Coordinate-based mouse/keyboard automation.

### Planned or Not Established

- Natural voice control of the full Windows desktop.
- Browser form/application workflow automation.
- Email, messaging, calendar, and external-service integrations with real credentials.
- Document/audio attachment workflows beyond the current image and microphone flows.
- Continuous or always-on listening.
- Additional future requirements are pending user specification.

## 6. Important Principles

- Local-first and user-controlled.
- Do not claim real model or hardware success from mock/unit tests alone.
- No silent fallback when strict manual or server-mode execution is requested.
- Protect RAM and avoid concurrent heavy model loading.
- Keep loopback services local unless an explicitly approved cloud/backend policy applies.
- Preserve external processes and existing project work.
- Keep read-only tasks read-only.
- Require explicit approval for destructive or high-risk operations.
- Keep claims tied to evidence, test logs, and hardware verification.
