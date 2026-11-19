# WHIS Development Tracker

## Project Overview
**WHIS (Windows Host Intelligent System)** is a modular, local-first personal AI assistant engineered to serve as an intelligent operating layer for Windows. It integrates local inference via `llama.cpp`, memory/RAG, automated tool execution, multimodal vision/OCR, and speech (Whisper.cpp STT + Piper/Kokoro TTS).

---

## 12-Phase Master Roadmap

| Phase | Title | Description | Status | Evidence / Notes |
|---|---|---|---|---|
| **Phase 1** | **VSCodium & Continue Setup** | Development environment, editor configuration, and Continue integration with local models. | **COMPLETE** | Continue config active at `~/.continue/config.json`. |
| **Phase 2** | **llama.cpp Engine & Foundations** | Local inference engine deployment (`llama.cpp` build 12428 via WinGet), CLI runtime, and CPU optimization. | **COMPLETE** | `llama-cli.exe` and `llama-server.exe` operational; CPU `-ngl 0` baseline. |
| **Phase 3** | **Model Selection & CLI Registry** | Evaluation, quantization (GGUF), and CLI configuration via `config/models.yaml` (Stages 3.1–3.8). | **COMPLETE (Provisionally)** | `config/models.yaml` operational for one-shot CLI execution. |
| **Phase 4** | **Model Manager Core & Server Adapter** | Centralized daemon manager (`core/model_manager/`) & integration bridge (`app/ai/server_adapter.py`). | **COMPLETE** | 48/48 unit tests passing; live hardware test verified with Qwen2.5-Coder-1.5B. |
| **Phase 4.1** | **Application-Level Integration** | Complete model infrastructure and production integration across all 7 roles (`assistant`, `coding`, `agentic`, `vision`, `ocr`, `embeddings`, `reranker`). Opt-in `use_server=True` active across inference, router, vision, OCR, embeddings, reranker, AssistantAgent, and WhisFacade. | **COMPLETE** | 551/555 full project tests pass; all 7 roles verified on real hardware with zero orphaned processes; prompt 1 milestone complete. |
| **Phase 5** | **MCP Server & Tool Integration** | Model Context Protocol implementation for external tool calling, client lifecycle, and schema wrapping. | **COMPLETE** | `app/mcp/` implemented with stdio JSON-RPC transport, tool discovery, dynamic tool wrapping, and tests passing. |
| **Phase 6** | **Tools & Windows Control** | Execution engine, safe OS interactions, shell actions with user permission gates, and engineering tools. | **COMPLETE** | `app/tools/` extended with workspace-scoped filesystem, terminal, git, text search, file metadata, and test runner. |
| **Phase 7** | **Vision & Audio Engines** | Multimodal image understanding, OCR, Whisper.cpp STT, and Kokoro/Piper TTS pipelines. | **COMPLETE (CLI/Local)** | Image/OCR working via one-shot CLI; audio pipeline active in UI. |
| **Phase 8** | **Autonomous Agent & Automation** | Specialist engineering agent framework covering 22 domains, dynamic orchestrator, and autonomous engineering execution engine (`AutonomousEngineeringEngine`). | **COMPLETE** | `app/engineering/` and `app/agents/specialists.py` verified with end-to-end autonomous loops, project intelligence, SQLite task store, and tests passing. |
| **Phase 9** | **Intelligent Model Router** | Provider-neutral routing (`ModelRouter`), policy management (LOCAL, CLOUD, AUTO, PRIVATE, FAST). | **COMPLETE (CLI)** | 38 router tests passing; routes between `InferenceEngine` & cloud. |
| **Phase 10** | **Desktop UI & Presentation** | Tkinter desktop interface with real-time response rendering and voice integration. | **COMPLETE** | Desktop UI operational; response streaming and TTS synchronization active. |
| **Phase 11** | **Memory & RAG Subsystem** | Semantic memory, vector store, SQLite persistence, and context injection. | **COMPLETE (CLI)** | `app/memory/` active; embedding generation using SHA/CLI fallback. |
| **Phase 12** | **Comprehensive Hardening & Production Release** | System resilience, installer packaging, end-to-end performance optimizations. | **PENDING** | Scheduled after Phase 5. |

---

## Phase 4.1 Checkpoint Status

- **Model Manager Core (`core/model_manager/`)**: Fully functional.
  - Registry parser (`registry.py`), process lifecycle daemon (`server_manager.py`), health checker (`health_check.py`), coordinator (`model_manager.py`).
  - Unit tests: **20/20 PASS**.
- **Application Server Adapter (`app/ai/server_adapter.py`)**: Fully functional.
  - Thread-safe singleton (`get_instance()`, `reset_instance()`).
  - Request/release methods with auto-eviction (`max_heavy_models_loaded: 1`).
  - Unit tests: **28/28 PASS**.
- **Combined Test Health**: **48/48 PASS** in 0.39s.
- **Full Project Regression Test Suite**: 512 tests executed.
  - **508 PASSING**
  - **4 Pre-existing failures/errors** in `test_ui.py` (text cleaning regex and legacy prompt assertion mismatches; not introduced by Phase 4).

---

## Verified Components

| Component | Path | Current Execution Mode | Status |
|---|---|---|---|
| Model Manager Core | `core/model_manager/` | Persistent `llama-server` daemon | Fully Verified |
| Server Adapter | `app/ai/server_adapter.py` | Python Bridge / Singleton API | Fully Verified |
| HTTP Model Client | `app/ai/http_client.py` | Text & Multimodal OpenAI-compatible client | Fully Verified |
| Inference Engine | `app/ai/inference.py` | CLI default (`llama-cli`) + opt-in `use_server=True` | Fully Verified |
| Model Router | `app/ai/router.py` | CLI default + forwards `use_server=True` | Fully Verified |
| Assistant Agent | `app/agents/assistant.py` | Delegates to `ModelRouter` + opt-in `use_server=True` | Fully Verified |
| Vision Engine | `app/vision/` | CLI default + opt-in `use_server=True` (role: `vision`) | Fully Verified (Live Server) |
| OCR Engine | `app/models/ocr.py` | CLI default + opt-in `use_server=True` (role: `ocr`) | Fully Verified (Live Server) |
| HTTP Embedding Provider | `app/memory/embeddings.py` | Opt-in `HttpEmbeddingProvider` (role: `embeddings`) | Fully Verified (Live Server) |
| HTTP Reranker Client | `app/memory/reranker.py` | Opt-in `HttpRerankerClient` (role: `reranker`) | Fully Verified (Live Server) |
| Memory Retriever | `app/memory/retrieval.py` | RAG retrieval + opt-in `use_reranker=True` | Fully Verified |
| Memory Provider | `app/memory/embeddings.py` | Mock / `RuntimeAdapter.generate()` default | Stable (CLI) |
| WHIS API Server | `app/api/server.py` | Multi-threaded HTTP REST & SSE (`ThreadedHTTPServer`) | Fully Verified |
| VSCodium Extension | `whis-agent/` | TypeScript extension & Agent Webview Panel | Fully Verified & Compiled |

---

## Four-Prompt Autonomous Engineering Milestone Status

1. **Prompt 1 (Model Infrastructure & Production Integration)**: **COMPLETE**.
   - Verified 7 local model roles sequentially on hardware.
   - Wired `use_server=True` across `AssistantAgent`, `Planner`, `UISettings`, `WhisFacade`.
2. **Prompt 2 (Engineering Tools & Agent Framework)**: **COMPLETE**.
   - Implemented workspace-scoped engineering tools (`SearchFilesTool`, `SearchTextTool`, `EditFileTool`, `FileMetadataTool`, `TerminalCommandTool`, `GitTool`, `TestRunnerTool`).
   - Implemented 22 specialist engineering agents, `SpecialistAgent`, `AgentOrchestrator`, and stdio MCP client (`app/mcp/`).
3. **Prompt 3 (Autonomous Engineering Engine)**: **COMPLETE**.
   - Implemented `ProjectIntelligenceEngine` (AST analysis, incremental hashing, semantic search).
   - Implemented `EngineeringPlanner`, `TaskPersistenceStore` (SQLite), `BrowserAutomationEngine`, and `AutonomousEngineeringEngine`.
4. **Prompt 4 (VSCodium Agent Interface & End-to-End Integration)**: **COMPLETE**.
   - Implemented `app/api/server.py` (HTTP REST + Server-Sent Events).
   - Built and compiled `whis-agent/` (TypeScript extension, Webview panel, status bar, task submission, approval workflows, voice controls).
   - Unit tests (`tests/test_api_server.py`) and E2E acceptance tests (`tests/test_prompt_4_e2e.py`): **42/42 PASS**.
   - Full regression suite: **612/616 PASS** (4 pre-existing UI mock assertion failures).
5. **Prompt 5 (End-to-End Integration, Debugging & Completion)**: **COMPLETE**.
   - Resolved critical execution blockers: task ID database collision, background repository indexing stall, false-positive risk approval gates, tool registry registration in engine, and CPU memory exhaustion.
   - Built dynamic RAM safety evaluation fallback in `InferenceEngine` and `select_model_id`.
   - Wired `SpecialistAgent` multi-pattern markdown file extraction and automatic target workspace write-back.
   - Verified end-to-end autonomous engineering loop (`scripts/run_e2e_acceptance.py`): workspace inspection → plan creation → backend specialist code generation (`whis_acceptance_test.py`) → unit test generation (`test_whis_acceptance.py`) → automated test execution with Python interpreter → transition to `Completed`.
   - Regression suite: **612/616 PASS** (100% preservation of passing tests; 0 regressions).
   - TypeScript extension compiled cleanly (`npm run compile`: exit code 0).

---

## Known Test Issues

- **`test_ui.py` (3 Failures, 1 Error)**:
  - `test_adherence_note_is_removed_from_both_display_and_tts`: String splitter cuts off trailing punctuation in mocked quote.
  - `test_self_referential_commentary_is_removed_from_display_and_speech`: Identical sentence boundary issue.
  - `test_chat_passes_selected_routing_mode_through_facade`: Mock expectation specifies legacy system prompt; UI uses updated conversational prompt.
  - `test_voice_button_records_and_fills_chat_input`: `TypeError: MagicMock` passed to regex matcher.
  - *Audit Conclusion*: All 4 are verified pre-existing UI formatting test bugs from commits prior to Phase 4.

---

## Dependencies & Hardware Risks

- **Hardware Limits**: Target machine is an Intel Core i3-1005G1 (2 cores / 4 threads, 16 GB RAM, Intel UHD).
- **Enforced Constraint**: `max_heavy_models_loaded = 1` must strictly remain active to prevent out-of-memory kernel paging or system lockup.
- **Port Conflict Risk**: All servers bind strictly to `127.0.0.1`. The Server Manager validates port vacancy before spawning.

---

## Master Roadmap Status

All 4 major autonomous software engineering milestones (**Prompts 1, 2, 3, and 4**) are now **100% COMPLETE**.

Next Phase: **Phase 12 — Comprehensive Hardening & Production Release** (resilience auditing, installer packaging, end-to-end performance optimizations).
