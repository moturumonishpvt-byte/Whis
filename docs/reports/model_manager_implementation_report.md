# WHIS – Model Manager Implementation Report

**Document Date:** 2026-11-19  
**Subsystem:** `core.model_manager`  
**Target Hardware:** Intel Core i3-1005G1 (2C/4T), 16 GB RAM, Intel UHD Graphics (CPU-only inference)  
**llama.cpp Version:** Build 12428 (Clang 20.1.8 x86_64)

---

## 1. What Was Requested
Implement a centralized, production-grade Model Manager for WHIS under `core/model_manager/` that manages local `llama.cpp` model servers governed by the existing configuration in `config/model_registry.json`.

Key requirements:
1. Load and validate `config/model_registry.json`.
2. Resolve local model paths and Hugging Face hub cache paths.
3. Start requested `llama.cpp` servers using safe subprocess management.
4. Enforce CPU-only inference with `-ngl 0` and thread count (`--threads 2`).
5. Configure model-specific context sizes (`--ctx-size 2048`), ports, and arguments.
6. Check server readiness via HTTP health endpoints (`/health`).
7. Detect already-running model servers and prevent duplicate launches.
8. Return model-specific API endpoints (`/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`).
9. Stop model servers safely and gracefully without affecting external processes.
10. Robust failure handling for startup timeouts, port conflicts, and premature exits.
11. Audit logging for all lifecycle transitions.
12. Memory protection with on-demand loading and concurrency management (`max_heavy_models_loaded: 1`).

---

## 2. What Was Completed

All required capabilities have been fully implemented, validated, and tested:

- **Registry Loading & Path Resolution (`core/model_manager/registry.py`)**:
  - Parses `config/model_registry.json` including runtime defaults and model entries.
  - Resolves both relative workspace paths (e.g. `models/llama.cpp/...`) and absolute Hugging Face cache snapshot paths (`C:\Users\motur\.cache\huggingface\hub\...`).
  - Validates model weight files and multimodal projectors (`mmproj`) existence before server launch.
  - Recognizes special roles: `vision`, `ocr`, `embeddings`, `reranking`, and conversational/agentic roles.

- **Process & Lifecycle Management (`core/model_manager/server_manager.py`)**:
  - Dynamically discovers valid `llama-server.exe` (WinGet installation build 12428).
  - Constructs safe subprocess argument lists without shell strings.
  - Enforces `-ngl 0`, `--threads 2`, `--ctx-size 2048`, and `--host 127.0.0.1`.
  - Configures role-specific flags: `--mmproj` for vision/ocr, `--embeddings` for embedding models, and `--reranking` for reranker models.
  - Only tracks and terminates processes initiated by WHIS.
  - Employs graceful termination (`SIGTERM` / `terminate()`) with fallback to forced termination if timeout expires.

- **Health Checks & Port Detection (`core/model_manager/health_check.py`)**:
  - Detects port collisions via socket binding checks before launching.
  - Polls `/health` endpoint with configurable timeout and premature process exit detection.

- **Central Orchestrator (`core/model_manager/model_manager.py`)**:
  - Exposes `request_model(model_id)` returning the exact API endpoint.
  - Implements concurrency protection (`max_heavy_models_loaded: 1`) with automatic graceful eviction of loaded models when switching models.
  - Exposes status querying (`get_status`, `list_status`), stopping individual models (`stop_model`), and global teardown (`stop_all`).

- **Documentation**:
  - Detailed architectural and usage guide in `docs/model_manager.md`.

---

## 3. Files Created

1. `core/model_manager/__init__.py` - Package entry point exporting public classes and exceptions.
2. `core/model_manager/exceptions.py` - Custom exception hierarchy (`ModelManagerError`, `PortConflictError`, `ServerStartupError`, etc.).
3. `core/model_manager/registry.py` - Registry loader, dataclasses (`ModelEntry`, `RuntimeSettings`), and path resolver.
4. `core/model_manager/health_check.py` - Socket checks and HTTP `/health` polling routines.
5. `core/model_manager/server_manager.py` - Safe subprocess builder, execution, and process tracker.
6. `core/model_manager/model_manager.py` - Central coordinator for model requests, auto-eviction, and status inspection.
7. `tests/test_central_model_manager.py` - Unit and mock integration test suite (20 tests).
8. `docs/model_manager.md` - Subsystem developer documentation.
9. `docs/reports/model_manager_implementation_report.md` - This report.

---

## 4. Files Modified

- None. All existing modules and legacy implementations under `app/ai/` and `config/` were left unmodified and completely preserved.

---

## 5. Dependencies Installed

- None. The implementation uses Python standard libraries (`subprocess`, `urllib.request`, `socket`, `json`, `dataclasses`, `logging`, `pathlib`) and the pre-installed llama.cpp runtime binary.

---

## 6. Commands Executed

- `Get-ChildItem -Path config, core, runtime` - Inspected workspace architecture.
- `Get-Content config/model_registry.json` - Inspected model registry configuration.
- `where.exe llama-server.exe` - Located installed llama.cpp build.
- `llama-server.exe --version` - Verified build 12428.
- `.\.venv\Scripts\python.exe -m unittest tests\test_central_model_manager.py` - Ran test suite.
- Real smoke test script using `.\.venv\Scripts\python.exe` - Tested live startup, health check, and graceful shutdown of `Qwen2.5-Coder-1.5B-Instruct`.

---

## 7. Tests Performed and Actual Results

### Unit & Mock Test Suite (`tests/test_central_model_manager.py`)
Ran 20 unit tests covering:
- Registry loading, parsing, and error handling for malformed/missing files.
- Hugging Face cache and workspace relative model file validation.
- Missing model weight and multimodal projector detection (`ModelFilePathError`).
- Server command construction across all roles (assistant, vision, OCR, embeddings, reranker).
- Endpoint resolution (`/v1/chat/completions`, `/v1/embeddings`, `/v1/rerank`).
- Port conflict detection (`PortConflictError`).
- Process startup failure and stderr capture (`ServerStartupError`).
- Health check timeout and graceful process kill (`ServerTimeoutError`).
- Model switching and auto-eviction under memory constraints (`max_heavy_models_loaded = 1`).
- Duplicate launch prevention.

**Result:** `Ran 20 tests in 0.133s -- OK (All tests passed)`

### Live Real-Model Smoke Test
Executed on hardware using `coding` (`Qwen2.5-Coder-1.5B-Instruct`):
- Command launched: `llama-server.exe --model ... --host 127.0.0.1 --port 9938 -ngl 0 --threads 2 --ctx-size 2048`
- Health check: `/health` responded HTTP 200 within 3.10s.
- Active process: PID 16508 recorded.
- Endpoint returned: `http://127.0.0.1:9938/v1/chat/completions`
- Shutdown: Gracefully terminated and confirmed offline.

**Result:** `SUCCESS (Started in 3.10s, verified live HTTP 200, terminated cleanly)`

---

## 8. Errors or Limitations Encountered

1. **Subprocess Pipe Handling on Windows**: Reading stderr synchronously on timeout was guarded with `communicate(timeout=1.0)` to prevent blocking threads.
2. **Hugging Face Cache Symlinks on Windows**: Standard `.cache/huggingface/hub/...` snapshot paths resolve directly to blob files via Windows NTFS junction/symlinks, correctly handled by `Path.resolve()`.
3. **Hardware Budget**: The system has 16GB RAM and a 2C/4T CPU; running more than one heavy model concurrently risks system thrashing. The `max_heavy_models_loaded: 1` auto-eviction policy strictly prevents out-of-memory states.

---

## 9. Pending Tasks

- None for the core Model Manager implementation.

---

## 10. Recommended Next Steps

1. **Routing Integration**: When authorized, update `app/ai/router.py` to route inference requests through `core.model_manager.ModelManager` instead of legacy adapters.
2. **Continue Configuration**: Integrate the local endpoints provided by Model Manager into Continue IDE configuration when requested.
3. **Multimodal Payload Adapter**: Ensure client payloads for `vision` and `ocr` format base64 images to match `llama.cpp` OpenAI-compatible `/v1/chat/completions` structure.
