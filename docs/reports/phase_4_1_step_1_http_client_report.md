# WHIS – Phase 4.1 Step 1 Implementation Report: HTTP Model Client

**Date:** 2026-11-19  
**Scope:** Phase 4.1 Step 1 – Shared HTTP Model Client & InferenceEngine/ModelRouter Integration  
**Hardware Baseline:** Windows 10/11 | Intel Core i3-1005G1 (2C/4T) | 16 GB RAM | Intel UHD Graphics  
**Runtime:** llama.cpp build 12428 (WinGet package) | Python 3.13.15 (.venv)  

---

## 1. What Was Requested

1. Implement `app/ai/http_client.py` providing `HttpModelClient` communicating with llama.cpp servers via OpenAI-compatible `/v1/chat/completions`.
2. Resolve server endpoints dynamically via `ModelManagerServerAdapter`, never hardcoding model ports.
3. Integrate an explicit, backward-compatible opt-in parameter (`use_server: bool = False`) into `InferenceEngine.generate()` and `ask()`.
4. Ensure default behavior (`use_server=False`) preserves 100% of existing CLI execution behavior.
5. In server mode, fail clearly with structured `InferenceError` on errors (never silently falling back to CLI).
6. Enable `ModelRouter.route()` to forward `use_server` transparently to `InferenceEngine.generate()`.
7. Add focused unit tests covering request construction, response parsing, error handling, timeouts, model role selection, and fallback prevention.
8. Update documentation in `docs/model_manager.md` and `docs/WHIS_DEVELOPMENT_TRACKER.md`.

---

## 2. What Was Implemented

### A. Shared HTTP Model Client (`app/ai/http_client.py`)
- **Class `HttpModelClient`**:
  - Dynamically resolves endpoint by model role (`assistant`, `coding`, `agentic`, `vision`, etc.) through `ModelManagerServerAdapter.request(model_role)`.
  - Sends OpenAI-compatible chat completion payload: `{"model": model_role, "messages": messages, "temperature": temp, "max_tokens": max_tokens}`.
  - Returns `HttpChatResponse` dataclass with `text`, `model_role`, `endpoint`, `elapsed_seconds`, `prompt_tokens`, `completion_tokens`, `total_tokens`, and `raw_response`.
  - Structured exceptions:
    - `HttpClientError(WHISError)`: Base exception.
    - `HttpClientConnectionError`: Unreachable or refused server connection.
    - `HttpClientTimeoutError`: Network request timeout.
    - `HttpClientResponseError`: Non-200 HTTP code or malformed JSON payload.
  - Implements `release_model(model_role)` and `release_all()`.
  - Uses only standard library `urllib.request`, `json`, `time`, and `logging`.
  - Never exposes secrets in logs; never invokes shell commands.

### B. `InferenceEngine` Server Integration (`app/ai/inference.py`)
- Added optional `use_server: bool = False` parameter to `generate()` and `ask()`.
- Default (`use_server=False`):
  - Preserves 100% of the existing one-shot `llama-cli.exe` pipeline via `ContextManager` and `RuntimeAdapter`.
- Opt-In (`use_server=True`):
  - Routes directly to `_generate_via_server()`.
  - Maps model hints and capabilities (`chat` → `assistant`, `code` → `coding`, `reasoning` → `agentic`) to registered `config/model_registry.json` roles.
  - Invokes `HttpModelClient.chat_completion()`.
  - Cleans responses via existing `extract_final_answer()` utility.
  - Returns standard, structured `InferenceResponse`.
  - **No silent CLI fallback**: If the server fails or is unreachable, raises `InferenceError` immediately so calling agents/diagnostics are aware of server issues.

### C. `ModelRouter` Integration (`app/ai/router.py`)
- Because `ModelRouter.route()` forwards `**kwargs` to `self.engine.generate()`, callers can pass `use_server=True` directly through `route(prompt, use_server=True)`.
- Router default remains legacy CLI execution.

### D. Package Exports (`app/ai/__init__.py`)
- Exported `HttpModelClient`, `HttpChatResponse`, `HttpClientError`, `HttpClientConnectionError`, `HttpClientTimeoutError`, and `HttpClientResponseError`.

---

## 3. Files Created, Modified, or Deleted

| File | Status | Description |
|---|---|---|
| `app/ai/http_client.py` | **Created** | Shared OpenAI-compatible HTTP client for llama.cpp servers. |
| `tests/test_http_client.py` | **Created** | 16 focused unit tests for client and inference engine integration. |
| `app/ai/inference.py` | **Modified** | Added `use_server: bool = False` to `generate()` and `ask()`, server role mapping, and `_generate_via_server()`. |
| `app/ai/__init__.py` | **Modified** | Exported HTTP client classes and exception hierarchy. |
| `docs/model_manager.md` | **Modified** | Added section 7 documenting `HttpModelClient` and `use_server` usage. |
| `docs/WHIS_DEVELOPMENT_TRACKER.md` | **Modified** | Updated Phase 4.1 status, verified components, and next assignment. |
| `docs/reports/phase_4_1_step_1_http_client_report.md` | **Created** | This comprehensive completion report. |

---

## 4. Dependencies Changed

- **Zero dependencies changed**. No new packages were installed. Standard library `urllib` and existing project modules were utilized exclusively.

---

## 5. Commands Executed

1. `.\.venv\Scripts\python.exe -c "from app.ai.http_client import HttpModelClient, HttpChatResponse, HttpClientError; print('OK')"`
2. `.\.venv\Scripts\python.exe -c "import app.ai.inference; print('InferenceEngine imported and parsed OK')"`
3. `.\.venv\Scripts\python.exe -c "import app.ai; print('app.ai has HttpModelClient:', hasattr(app.ai, 'HttpModelClient'))"`
4. `.\.venv\Scripts\python.exe -m unittest tests\test_http_client.py -v`
5. `.\.venv\Scripts\python.exe -m unittest tests\test_central_model_manager.py tests\test_server_adapter.py tests\test_http_client.py`
6. `.\.venv\Scripts\python.exe -m unittest tests\test_inference.py tests\test_router.py`

---

## 6. Exact Test Results

### 1. New HTTP Client & Server Integration Tests (`tests/test_http_client.py`)
- `Ran 16 tests in 0.077s -- OK (100% PASS)`
  - `test_endpoint_resolution_calls_adapter`: PASS
  - `test_endpoint_resolution_failure_raises_connection_error`: PASS
  - `test_successful_chat_completion`: PASS
  - `test_http_error_response_raises_response_error`: PASS
  - `test_connection_error_raises_client_connection_error`: PASS
  - `test_timeout_raises_client_timeout_error`: PASS
  - `test_malformed_json_raises_response_error`: PASS
  - `test_missing_choices_raises_response_error`: PASS
  - `test_release_methods_delegate_to_adapter`: PASS
  - `test_generate_default_cli_mode_unchanged`: PASS
  - `test_generate_server_mode_routes_to_http_client`: PASS
  - `test_generate_server_mode_passes_system_prompt_and_config`: PASS
  - `test_generate_server_mode_failure_raises_inference_error_no_cli_fallback`: PASS
  - `test_ask_forwards_use_server`: PASS
  - `test_router_forwards_use_server_to_engine`: PASS
  - `test_router_cli_default_unchanged`: PASS

### 2. Combined Model Manager + Server Adapter + HTTP Client Tests
- `tests/test_central_model_manager.py` (20 tests) + `tests/test_server_adapter.py` (28 tests) + `tests/test_http_client.py` (16 tests):
- `Ran 64 tests in 0.231s -- OK (100% PASS)`

### 3. Existing Inference & Router Regression Tests
- `tests/test_inference.py` + `tests/test_router.py`:
- `Ran 69 tests in 2.445s -- OK (100% PASS)`

---

## 7. Errors and Their Causes

1. **Initial Unit Test Mock Setup Error**:
   - `TypeError: InferenceResult.__init__() missing 3 required positional arguments: 'model_id', 'success', and 'elapsed_seconds'`.
   - *Cause*: In `test_generate_default_cli_mode_unchanged`, the mocked `InferenceResult` was initialized without positional fields required by its dataclass.
   - *Fix*: Provided valid mock values (`model_id="qwen3.5-4b"`, `success=True`, `elapsed_seconds=0.5`). Resolved on first retry.

---

## 8. Retries and Timeouts

- **Total Retries**: 1 (mock parameter correction above).
- **Timeouts**: 0.
- **Orphaned Processes**: 0.

---

## 9. Total Execution Time

- Total active turn time: ~10 minutes.
- Subprocess execution times: all command runs executed well within the 60-second execution limit (test suites took 0.08s to 2.45s).

---

## 10. Implementation Status Classification

- **Completed**:
  - `app/ai/http_client.py` implementation with structured chat completions and error handling.
  - Non-breaking `use_server: bool = False` integration in `InferenceEngine.generate()` and `ask()`.
  - Transparent forward of `use_server` in `ModelRouter.route()`.
  - Exports in `app/ai/__init__.py`.
  - 16 new unit tests passing.
  - 64/64 combined Model Manager suite passing.
  - 69/69 inference and router regression tests passing.
  - Documentation updated in `docs/model_manager.md` and `docs/WHIS_DEVELOPMENT_TRACKER.md`.
- **Untested / Blocked / Out of Scope for Step 1**:
  - Vision/OCR/Embedding/Reranking HTTP payloads (reserved for Step 2 and Step 3).
  - MCP integration (strictly blocked until Phase 5).

---

## 11. Exact Next Recommended Assignment

**Phase 4.1 Execution (Step 2)**: Multimodal Vision & OCR server integration.
- Connect `app/vision/image.py` and `app/models/ocr.py` to `llama-server` via `ModelManagerServerAdapter.request("vision")` and `request("ocr")`.
- Format image data into base64 data URIs within OpenAI-compatible messages schema (`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`).
- Maintain existing CLI pipeline as default fallback when server mode is not enabled.
