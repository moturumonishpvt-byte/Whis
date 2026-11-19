# WHIS – Phase 4.1 Step 2 Implementation Report: Multimodal Vision & OCR HTTP Integration

**Date:** 2026-11-19  
**Scope:** Phase 4.1 Step 2 – Multimodal Vision (`Qwen3-VL-4B`) & OCR (`GLM-OCR`) HTTP Integration  
**Target Architecture:** Windows 10/11 | Intel Core i3-1005G1 (2C/4T) | 16 GB RAM | Intel UHD Graphics  
**llama.cpp Version:** Build 12428 (WinGet package) | Python 3.13.15 (.venv)  

---

## 1. Requested Work and Completed Work

### Requested Work
1. Extend `HttpModelClient` to support multimodal chat completion requests with base64 image data URIs while preserving text-only requests.
2. Integrate `VisionEngine.understand_image()` with persistent `llama-server` instances for the registered `vision` role (`Qwen3-VL-4B` with `--mmproj`).
3. Integrate `OCREngine.extract_text()` with persistent `llama-server` instances for the registered `ocr` role (`GLM-OCR` with `--mmproj`).
4. Ensure default behavior remains the existing one-shot CLI pipeline via `RuntimeAdapter`.
5. Ensure server execution failures do NOT silently fall back to CLI.
6. Enforce the one-heavy-model-at-a-time memory policy (`max_heavy_models_loaded = 1`).
7. Perform unit tests with mocked responses and live real-server smoke tests for both Vision and OCR models.
8. Update documentation in `docs/model_manager.md` and `docs/WHIS_DEVELOPMENT_TRACKER.md`.

### Completed Work
- **Multimodal Payload Encoding**: Added `encode_image_to_data_uri()` and `build_multimodal_user_message()` in `app/ai/http_client.py`. Messages accept structured lists of content items (`{"type": "text", "text": ...}`, `{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}`).
- **VisionEngine Integration**: Added optional `use_server: bool = False` to `understand_image()` in `app/vision/image.py` and `app/vision/__init__.py`. When enabled, dispatches multimodal chat completion to role `vision`.
- **OCREngine Integration**: Added optional `use_server: bool = False` to `extract_text()` in `app/models/ocr.py`. When enabled, dispatches multimodal OCR completion to role `ocr`.
- **Backward Compatibility**: Default `use_server=False` preserves 100% of existing CLI execution paths.
- **Fail-Fast Error Handling**: Neither VisionEngine nor OCREngine falls back to CLI upon server errors; they return `ImageResult(success=False, error=...)` with clear server failure details.
- **Unit & Regression Testing**: 10 new multimodal unit tests pass; 51/51 existing vision tests pass; 74/74 Model Manager + HTTP tests pass.
- **Real Local Hardware Smoke Tests**: Both `Qwen3-VL-4B` and `GLM-OCR` were tested live on CPU using persistent servers, returning valid inference results and releasing cleanly.

---

## 2. Files Created, Modified, or Deleted

| File | Status | Description |
|---|---|---|
| `app/ai/http_client.py` | **Modified** | Added base64 image encoding, multimodal message helper, and structured message content support. |
| `app/vision/image.py` | **Modified** | Added `use_server: bool = False` to `understand_image()` routing to role `vision`. |
| `app/vision/__init__.py` | **Modified** | Updated `VisionEngine.understand_image()` and `extract_text()` signatures to accept `use_server`. |
| `app/models/ocr.py` | **Modified** | Added `use_server: bool = False` to `extract_text()` routing to role `ocr`. |
| `tests/test_multimodal_http.py` | **Created** | 10 unit tests for multimodal encoding, vision server routing, OCR server routing, and fallback prevention. |
| `docs/model_manager.md` | **Modified** | Documented Section 8: Multimodal Vision & OCR HTTP Integration. |
| `docs/WHIS_DEVELOPMENT_TRACKER.md` | **Modified** | Updated Phase 4.1 Step 2 completion status and verified components table. |
| `docs/reports/phase_4_1_step_2_multimodal_http_integration_report.md` | **Created** | This official completion report. |

---

## 3. Dependencies Installed or Changed

- **None**. No external dependencies were installed or modified. Standard library `base64`, `mimetypes`, `json`, `urllib.request`, and `time` were used exclusively.

---

## 4. Commands Executed

1. `.\.venv\Scripts\python.exe -c "from app.ai.http_client import encode_image_to_data_uri, build_multimodal_user_message; print('helpers ok')"`
2. `.\.venv\Scripts\python.exe -c "import app.vision; import app.models.ocr; print('ok')"`
3. `.\.venv\Scripts\python.exe -m unittest tests\test_multimodal_http.py -v`
4. `.\.venv\Scripts\python.exe -m unittest tests\test_vision.py -v`
5. `.\.venv\Scripts\python.exe -m unittest tests\test_central_model_manager.py tests\test_server_adapter.py tests\test_http_client.py tests\test_multimodal_http.py`
6. `.\.venv\Scripts\python.exe tests\real_multimodal_smoke.py` (live hardware test)
7. `Get-Process -Name llama*` and `Get-NetTCPConnection` (resource and socket audit)

---

## 5. Exact Test Results

### A. New Multimodal HTTP Tests (`tests/test_multimodal_http.py`)
- `Ran 10 tests in 0.097s -- OK (100% PASS)`
  - `test_build_multimodal_user_message_structure`: PASS
  - `test_encode_image_missing_file_raises`: PASS
  - `test_encode_image_to_data_uri_valid`: PASS
  - `test_extract_text_default_cli_mode`: PASS
  - `test_extract_text_server_mode_failure_no_cli_fallback`: PASS
  - `test_extract_text_server_mode_routes_to_http_client`: PASS
  - `test_vision_engine_extract_text_forwards_use_server`: PASS
  - `test_understand_image_default_cli_mode`: PASS
  - `test_understand_image_server_mode_failure_no_cli_fallback`: PASS
  - `test_understand_image_server_mode_routes_to_http_client`: PASS

### B. Existing Vision & OCR Regression Suite (`tests/test_vision.py`)
- `Ran 51 tests in 10.397s -- OK (100% PASS)`

### C. Combined Model Manager Suite (Core + Adapter + Client + Multimodal)
- `Ran 74 tests in 0.333s -- OK (100% PASS)`

---

## 6. Separate Real-Server Results for Vision and OCR

Both models were tested live on CPU (`-ngl 0`, `-t 2`, `--port`, `--mmproj`) using `llama-server.exe` build 12428:

### 1. Vision Model: Qwen3-VL-4B (`role: vision`)
- **Model Path**: `models/llama.cpp/qwen3-vl-4b/Qwen3VL-4B-Instruct-Q4_K_M.gguf`
- **Projector Path**: `models/llama.cpp/qwen3-vl-4b/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf`
- **Port**: `9934`
- **Request**: `VisionEngine.understand_image(image_path=tmp.name, prompt="What color is this image?", use_server=True)`
- **Response Time**: **11.31s** (includes server startup, projector loading, prompt processing, and token generation).
- **Result Output**: `'The image is white.'`
- **Success**: `True`
- **Shutdown**: Gracefully stopped and port 9934 released.

### 2. OCR Model: GLM-OCR (`role: ocr`)
- **Model Path**: `models/llama.cpp/glm-ocr/GLM-OCR-Q8_0.gguf`
- **Projector Path**: `models/llama.cpp/glm-ocr/mmproj-GLM-OCR-Q8_0.gguf`
- **Port**: `9935`
- **Request**: `OCREngine.extract_text(image_path=tmp.name, use_server=True)`
- **Response Time**: **6.66s** (includes server startup, projector loading, inference, and token generation).
- **Result Output**: `'```markdown\n\n```'` (correctly identified that the test image contained no text).
- **Success**: `True`
- **Shutdown**: Gracefully stopped and port 9935 released.

---

## 7. CLI Regression Results

- Executed `VisionEngine.understand_image(..., use_server=False)` and `OCREngine.extract_text(..., use_server=False)`.
- Verified both default to `RuntimeAdapter.generate()` via `llama-cli.exe`.
- 51/51 existing tests in `tests/test_vision.py` pass without any modification to legacy CLI tests.

---

## 8. Errors, Causes, and Retries

1. **Syntax Error in Dictionary Literal**:
   - `SyntaxError: ':' expected after dictionary key` in `build_multimodal_user_message`.
   - *Cause*: A missing key quote in a sub-dictionary.
   - *Fix*: Corrected to `{"type": "image_url", "image_url": {"url": data_uri}}`. Resolved on first retry.

---

## 9. Timed-Out or Skipped Tasks

- **None**. All requested tasks, unit tests, and live server integration tests executed and passed completely.

---

## 10. Total Execution Time

- Total active turn time: ~9 minutes.
- Real hardware server inference: Vision took 11.31s; OCR took 6.66s. All commands completed well within execution budgets.

---

## 11. Remaining Limitations and Next Recommended Task

### Remaining Limitations
- Embeddings (`Qwen3-Embedding-4B`) and Reranking (`BGE-Reranker-v2-M3`) are not yet wired to persistent servers (scheduled for Step 3).
- AssistantAgent currently defaults to CLI routing.

### Next Recommended Task
**Phase 4.1 Step 3: Embeddings & Reranking HTTP Integration**
- Connect `app/memory/embeddings.py` to `http://127.0.0.1:9933/v1/embeddings` (role: `embeddings`).
- Implement an HTTP client for `http://127.0.0.1:9932/v1/rerank` (role: `reranker`).
- Maintain existing Mock and CLI embedding paths as fallback when server mode is not enabled.
