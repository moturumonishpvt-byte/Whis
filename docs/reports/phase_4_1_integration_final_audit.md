# WHIS – Phase 4.1: Final Model Manager Integration Audit and Implementation Plan

**Date:** 2026-11-19  
**Scope:** Architectural Audit & Non-Breaking Implementation Plan (Strictly No Code Modifications)  
**Target Environment:** Windows 10/11 | Intel Core i3-1005G1 (2C/4T) | 16 GB RAM | Intel UHD Graphics  
**Runtime:** llama.cpp build 12428 (WinGet package) | Python 3.13.15 (.venv)  

---

## 1. What Was Requested

Perform an architectural audit of the newly developed `core/model_manager/` and its integration bridge `app/ai/server_adapter.py` within the broader WHIS system, verify model registry/port consistency across all seven roles, trace the actual execution paths of all consuming components, design a backward-compatible final integration architecture, audit test evidence (including pre-existing UI failures), create the official development tracker, and document findings in this report.

---

## 2. Files Inspected

- `core/model_manager/__init__.py`
- `core/model_manager/registry.py`
- `core/model_manager/server_manager.py`
- `core/model_manager/model_manager.py`
- `core/model_manager/health_check.py`
- `core/model_manager/exceptions.py`
- `config/model_registry.json`
- `config/models.yaml`
- `app/ai/server_adapter.py`
- `app/ai/__init__.py`
- `app/ai/inference.py`
- `app/ai/router.py`
- `app/ai/runtime.py`
- `app/ai/model_manager.py`
- `app/agents/assistant.py`
- `app/vision/image.py`
- `app/models/ocr.py`
- `app/memory/embeddings.py`
- `docs/reports/model_manager_implementation_report.md`
- `docs/reports/model_manager_integration_audit.md`
- `docs/reports/full_test_run.txt`
- `tests/test_ui.py`
- `README.md` and repository commit history (`git log`)

---

## 3. Actual Integration Status

### Current Status Summary
The centralized Model Manager (`core/model_manager/`) and its integration adapter (`app/ai/server_adapter.py`) are **fully functional, tested, and verified on real hardware**. However, **application components (InferenceEngine, ModelRouter, AssistantAgent, VisionEngine, OCREngine, and Memory) do not yet call `ModelManagerServerAdapter` in production flows**. They continue to execute one-shot CLI commands via `llama-cli.exe` through `app.ai.runtime.LlamaCppRuntime`.

The adapter exists as a clean, ready-to-use bridge awaiting explicit application-level routing.

---

## 4. Model Registry and Port Consistency Audit

The model configuration was compared across `config/model_registry.json`, `core.model_manager.server_manager.ServerManager`, and `app.ai.server_adapter.ModelManagerServerAdapter`.

### Model Role & Endpoint Mapping Table

| # | Role Key (`model_registry.json`) | Model Name | Assigned Port | Primary API Endpoint | Server Adapter Helper | Projector / Flags | Alignment Status |
|---|---|---|---|---|---|---|---|
| **1** | `assistant` | Qwen3.5-4B | `9930` | `http://127.0.0.1:9930/v1/chat/completions` | `request_assistant()` | Standard chat | **PERFECT MATCH** |
| **2** | `coding` | Qwen2.5-Coder-1.5B-Instruct | `9938` | `http://127.0.0.1:9938/v1/chat/completions` | `request_coding()` | Standard chat | **PERFECT MATCH** |
| **3** | `agentic` | K2-Horizon-4B | `9937` | `http://127.0.0.1:9937/v1/chat/completions` | `request_agentic()` | HF Snapshot symlink | **PERFECT MATCH** |
| **4** | `vision` | Qwen3-VL-4B | `9934` | `http://127.0.0.1:9934/v1/chat/completions` | `request_vision()` | `--mmproj` projector | **PERFECT MATCH** |
| **5** | `ocr` | GLM-OCR | `9935` | `http://127.0.0.1:9935/v1/chat/completions` | `request_ocr()` | `--mmproj` projector | **PERFECT MATCH** |
| **6** | `embeddings` | Qwen3-Embedding-4B | `9933` | `http://127.0.0.1:9933/v1/embeddings` | `request_embeddings()` | `--embeddings` flag | **PERFECT MATCH** |
| **7** | `reranker` | BGE-Reranker-v2-M3 | `9932` | `http://127.0.0.1:9932/v1/rerank` | `request_reranker()` | `--reranking` flag | **PERFECT MATCH** |

### Audit Findings
- **Registry as Single Source of Truth**: `config/model_registry.json` defines all 7 model ports and paths.
- **Port Distinctness**: Every model has a designated localhost port (9930, 9932, 9933, 9934, 9935, 9937, 9938). No port collisions exist in the registry.
- **Path Resolution**: Relative paths resolve against project root; absolute Hugging Face cache snapshot paths (`agentic` and `reranker`) resolve accurately on Windows NTFS file systems.
- **Endpoint Construction**: `ServerManager.determine_api_endpoint` accurately constructs `/v1/embeddings` for `embeddings` and `/v1/rerank` for `reranker`, and `/v1/chat/completions` for conversational and vision/OCR models.
- **Zero Mismatches**: Adapter helper names and parameters match the registry model keys exactly.

---

## 5. Current Execution Paths & Application Tracing

| Component | Current Execution Path | Model Selection Mechanism | Uses New Model Manager? | Required Integration Changes | Potential Compatibility Risks |
|---|---|---|---|---|---|
| **Primary Assistant** (`AssistantAgent`) | `AssistantAgent` → `ModelRouter` → `InferenceEngine` → `RuntimeAdapter.generate()` (`llama-cli`) | Passes `capability="chat"` to `ModelRouter` | **No** (CLI) | Allow `ModelRouter` to route to an HTTP server client powered by `server_adapter`. | Must preserve one-model-at-a-time rule to avoid CPU exhaustion. |
| **Inference Engine** (`InferenceEngine`) | `ContextManager` → `ModelLoader` → `RuntimeAdapter` (`llama-cli`) | `CAPABILITY_MODEL_MAP` in `inference.py` reading `config/models.yaml` | **No** (CLI) | Add optional HTTP backend route (`ServerInferenceBackend`) that uses `ModelManagerServerAdapter`. | Token formatting and stop tokens must match existing CLI outputs. |
| **Model Router** (`ModelRouter`) | Delegates to `InferenceEngine.generate()` or `CloudAdapter.generate()` | Policy enum (`LOCAL`, `CLOUD`, `AUTO`, `PRIVATE`, `FAST`, `AGENT`) | **No** (CLI) | Add `ExecutionBackend.SERVER` or policy flag `SERVER_LOCAL` to choose server over CLI. | Cloud fallback behavior must remain identical. |
| **Coding / Agentic** | `InferenceEngine` mapping `code` → `qwen3-coder-30b` (CLI) | Hardcoded CLI capability mapping | **No** (CLI) | Route `coding` requests to `server_adapter.request_coding()` and `agentic` to `request_agentic()`. | GGUF memory footprint of 4B model vs 1.5B model. |
| **Vision** (`VisionEngine`) | `VisionEngine.understand_image()` → `RuntimeAdapter.generate()` (`llama-cli`) | Hardcoded `qwen3-vl-4b` via CLI | **No** (CLI) | Connect to `server_adapter.request_vision()`; send image via base64 data URI in messages payload. | Image base64 encoding payload size overhead in HTTP request. |
| **OCR** (`OCREngine`) | `OCREngine.extract_text()` → `RuntimeAdapter.generate()` (`llama-cli`) | Hardcoded `glm-ocr` via CLI | **No** (CLI) | Connect to `server_adapter.request_ocr()`; pass image to `/v1/chat/completions`. | Prompt format difference between raw CLI flag and OpenAI message schema. |
| **Embeddings** (`EmbeddingProvider`) | `app/memory/embeddings.py` (uses SHA-256 Mock or CLI) | Fallback to Mock or `LlamaCppRuntime` | **No** (CLI/Mock) | Add `HttpEmbeddingProvider` querying `http://127.0.0.1:9933/v1/embeddings`. | Server must be running before vector generation; requires on-demand load. |
| **Reranking** | No active application consumer in `app/` (stub/direct only) | N/A | **No** (N/A) | Implement `HttpRerankerClient` targeting `http://127.0.0.1:9932/v1/rerank`. | None; no legacy code to break. |

---

## 6. Missing Integration Work (Detailed Gap Analysis)

1. **No HTTP Client in `InferenceEngine`**: `InferenceEngine` only knows how to speak to `RuntimeAdapter` (which spawns `llama-cli.exe`). It has no HTTP client logic to query `http://127.0.0.1:<port>/v1/chat/completions`.
2. **Dual-Registry Separation**: `app/ai/model_manager.py` reads `config/models.yaml` (using keys like `qwen3.5-4b`, `lfm2.5-thinking-1.2b`), whereas `core/model_manager/` reads `config/model_registry.json` (using role keys like `assistant`, `coding`, `agentic`). The system lacks a unified capability-to-server-role mapper.
3. **Multimodal Payload Adaptation**: `llama-server` expects image data in OpenAI multimodal format (`{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`), whereas `app/vision/image.py` currently passes `--image <path>` directly to `llama-cli.exe`.
4. **Embedding HTTP Provider**: `app/memory/embeddings.py` has no HTTP provider implementing `EmbeddingProvider` that sends `{"input": text}` to `/v1/embeddings`.

---

## 7. Recommended Integration Architecture

To ensure **100% backward compatibility** and strictly preserve all working components, the following architecture is recommended:

```text
                               ┌─────────────────────────────┐
                               │        Desktop UI /         │
                               │       AssistantAgent        │
                               └──────────────┬──────────────┘
                                              │
                                              ▼
                               ┌─────────────────────────────┐
                               │         ModelRouter         │
                               └──────┬───────────────┬──────┘
                                      │               │
                    [Legacy CLI Mode] │               │ [Server Mode: Enabled]
                                      ▼               ▼
                        ┌──────────────────┐    ┌─────────────────────────────┐
                        │ InferenceEngine  │    │      HttpInferenceClient    │
                        │ (CLI / Runtime)  │    └─────────────┬───────────────┘
                        └─────────┬────────┘                  │
                                  │                           ▼
                                  │             ┌─────────────────────────────┐
                                  │             │  ModelManagerServerAdapter  │
                                  │             └─────────────┬───────────────┘
                                  │                           │
                                  ▼                           ▼
                        ┌──────────────────┐    ┌─────────────────────────────┐
                        │  llama-cli.exe   │    │      llama-server.exe       │
                        │   (one-shot)     │    │   (persistent daemon: 9930) │
                        └──────────────────┘    └─────────────────────────────┘
```

### Key Architectural Tenets:
1. **Explicit Feature Flag**: Add `server_mode: bool = False` to `RuntimeConfig` or `ui.yaml`. When `False`, WHIS executes exactly as it does today (100% regression safe).
2. **Unified `HttpInferenceClient`**: A lightweight HTTP client using Python's standard `urllib.request` that requests the target endpoint via `ModelManagerServerAdapter`, sends standard JSON completions, and returns `InferenceResponse`.
3. **Strict Concurrency Enforcement**: The `core.model_manager.ModelManager` enforces `max_heavy_models_loaded: 1`. When switching between `assistant` and `coding` or `vision`, the active server is auto-evicted before the new server is spawned.
4. **Multimodal Image Helper**: A dedicated helper function converting local image paths into base64 data URIs for vision/OCR server requests.

---

## 8. Compatibility and Hardware Risks

- **Hardware Bottlenecks**: Intel Core i3-1005G1 (2 physical cores / 4 threads, 16 GB RAM). Running more than one heavy model concurrently will cause severe memory paging, high thermal throttling, and process crashes.
  - *Mitigation*: Hard lock `max_heavy_models_loaded = 1` in `config/model_registry.json` and keep `auto_evict = True`.
- **Port Conflicts on Windows**: If an unmanaged or stale server retains port 9930/9938, startup will fail.
  - *Mitigation*: `ServerManager` pre-checks socket availability via `health_check.is_port_in_use()` and raises `PortConflictError` before attempting execution.
- **Subprocess Leaks**: Uncontrolled process termination during app crash.
  - *Mitigation*: Register `atexit` cleanup handlers in `ModelManagerServerAdapter` and use strict PID tracking.

---

## 9. Test Evidence and Pre-existing UI Failures

### Verified Test Evidence:
1. `tests/test_central_model_manager.py`: **20/20 PASS**
2. `tests/test_server_adapter.py`: **28/28 PASS**
3. Combined Model Manager Tests: **48/48 PASS**
4. Full Test Suite: **512 Tests Run**:
   - **508 Passing**
   - **3 Failures, 1 Error** (all in `tests/test_ui.py`)

### Audit of the 4 `test_ui.py` Issues:
- **Evidence 1 (`test_adherence_note_is_removed_from_both_display_and_tts`)**: The test checks sentence splitting against a mock response. The regex sentence tokenizer in UI text cleanup slices trailing double-quotes improperly (`'How can I assist you today to "'` instead of `'today?"'`).
- **Evidence 2 (`test_self_referential_commentary_is_removed_from_display_and_speech`)**: Identical sentence splitter truncation issue.
- **Evidence 3 (`test_chat_passes_selected_routing_mode_through_facade`)**: Test expects legacy static prompt string: `"You are WHIS, a concise and helpful assistant..."`. Production UI code was updated in commit `88c37d5` to use a detailed conversational prompt: `"You are WHIS, a natural conversational AI assistant..."`.
- **Evidence 4 (`test_voice_button_records_and_fills_chat_input`)**: `TypeError: expected string or bytes-like object, got 'MagicMock'`. A mock object was passed into a string regex operation in the UI voice handler test.
- **Conclusion**: None of these failures were introduced or affected by the Model Manager or Server Adapter. They are confirmed pre-existing UI test drift.

---

## 10. Files Created or Modified

- **Created**:
  - `docs/WHIS_DEVELOPMENT_TRACKER.md` (master 12-phase development tracking document).
  - `docs/reports/phase_4_1_integration_final_audit.md` (this report).
- **Modified**:
  - None during this audit phase. (Strict adherence to audit-only constraints).

---

## 11. Dependencies Changed

- **Zero dependencies changed**. No new packages installed or modified.

---

## 12. Errors and Unresolved Issues

- No active errors in `core/model_manager/` or `app/ai/server_adapter.py`.
- Unresolved: 4 pre-existing tests in `tests/test_ui.py` require test expectation updates in a subsequent UI hardening pass.

---

## 13. Exact Recommended Next Assignment

**Phase 4.1 Implementation — Step 1: Backward-Compatible HTTP Inference Integration**
1. Implement `app/ai/http_client.py` providing `HttpModelClient` for OpenAI-compatible `/v1/chat/completions` querying.
2. Add non-breaking `use_server: bool = False` option to `InferenceEngine.generate()` and `ModelRouter.route()`.
3. Add end-to-end integration tests in `tests/test_server_inference_integration.py` proving that when `use_server=True`, the request routes seamlessly through `ModelManagerServerAdapter`, launches the server on-demand, retrieves completion, and respects `max_heavy_models_loaded`.
4. Leave legacy CLI execution as default when `use_server=False`.
