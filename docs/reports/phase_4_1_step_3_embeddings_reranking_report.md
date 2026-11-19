# Phase 4.1 Step 3 Implementation Report: Embeddings & Reranking HTTP Integration

**Date:** 2026-11-19  
**Status:** COMPLETE  
**Target Roles:**
- `embeddings`: Qwen3-Embedding-4B (`models/llama.cpp/qwen3-embedding-4b/Qwen3-Embedding-4B-Q4_K_M.gguf`), Port 9933, Endpoint `/v1/embeddings`
- `reranker`: BGE-Reranker-v2-M3 (HF snapshot cache path), Port 9932, Endpoint `/v1/rerank`

---

## 1. Executive Summary

Phase 4.1 Step 3 integrated the WHIS memory and retrieval subsystem with persistent `llama-server` endpoints via the centralized Model Manager architecture:
- Added `HttpEmbeddingProvider` to `app/memory/embeddings.py`, conforming to `EmbeddingProvider` ABC and querying `/v1/embeddings`.
- Created `app/memory/reranker.py` with `HttpRerankerClient`, `RerankerError`, `RerankResult`, and `RerankResponse`, implementing queries to `/v1/rerank`.
- Updated `app/memory/__init__.py` to export these classes.
- Added comprehensive unit tests in `tests/test_embeddings_reranking.py` (17 tests passing).
- Verified regression safety with all 25 `tests/test_memory.py` tests passing without regression.
- Executed full live hardware smoke tests: Qwen3-Embedding-4B generated a 2560-dimensional vector and BGE-Reranker-v2-M3 correctly ranked query-document pairs on CPU.
- Maintained strict single-heavy-model lifecycle management and verified zero orphaned processes upon test completion.

---

## 2. Scope and Constraints

- **Hardware Limits**: Target machine is an Intel Core i3-1005G1 (2 cores / 4 threads, 16 GB RAM). Concurrency limit `max_heavy_models_loaded = 1` maintained.
- **Port Stability**: Strictly adhered to registry ports (9933 for `embeddings`, 9932 for `reranker`).
- **No Silent Fallback**: Persistent server failures raise structured exceptions (`EmbeddingError`, `RerankerError`) without silent degradation.
- **Backward Compatibility**: Default retrieval mechanisms continue using `MockEmbeddingProvider` or CLI paths.
- **Zero New Dependencies**: Implemented using standard library `urllib.request` and existing project exceptions.

---

## 3. Files Inspected

- `app/memory/embeddings.py`
- `app/memory/retrieval.py`
- `app/memory/__init__.py`
- `config/model_registry.json`
- `tests/test_memory.py`
- `app/ai/server_adapter.py`

---

## 4. Files Modified / Created

- **Created**:
  - `app/memory/reranker.py`: HTTP reranking client and dataclasses.
  - `tests/test_embeddings_reranking.py`: Unit test suite for embeddings and reranking.
- **Modified**:
  - `app/memory/embeddings.py`: Appended `HttpEmbeddingProvider` implementing `EmbeddingProvider`.
  - `app/memory/__init__.py`: Exported new HTTP provider and reranker client classes.
  - `docs/model_manager.md`: Added Section 9 with usage documentation and API schemas.
  - `docs/WHIS_DEVELOPMENT_TRACKER.md`: Updated Phase 4.1 Step 3 status to complete.

---

## 5. Implementation Details

### `HttpEmbeddingProvider` (`app/memory/embeddings.py`)
- Extends `EmbeddingProvider`.
- Dynamically resolves endpoint via `ModelManagerServerAdapter.get_instance().request("embeddings")`.
- `embed(text: str) -> List[float]`: Generates a single vector.
- `embed_batch(texts: List[str]) -> List[List[float]]`: Formats OpenAI-compatible batch payload `{"model": "embeddings", "input": [...]}` and posts to `/v1/embeddings`.
- Sorts response by item `index` to ensure strict alignment with input order.
- Validates empty strings, HTTP errors, URL errors, malformed responses, raising `EmbeddingError`.

### `HttpRerankerClient` (`app/memory/reranker.py`)
- Dynamically resolves endpoint via `ModelManagerServerAdapter.get_instance().request("reranker")`.
- `rerank(query: str, documents: List[str], top_n: Optional[int] = None) -> RerankResponse`:
  - Formats payload `{"model": "reranker", "query": query, "documents": documents, "top_n": top_n}` and posts to `/v1/rerank`.
  - Parses response `results` into `RerankResult(index=..., relevance_score=..., document=...)`.
  - Sorts results descending by `relevance_score`.
- Validates empty queries, empty document candidate lists, HTTP status errors, and malformed JSON, raising `RerankerError`.

---

## 6. Test Results

### Unit Test Suite
- `tests/test_embeddings_reranking.py`: **17/17 PASS** (0.019s)
  - `HttpEmbeddingProvider`: Single embed, batch embed with index ordering, empty string validation, HTTP error handling, malformed JSON handling, missing data key handling.
  - `HttpRerankerClient`: Rerank output structure, score descending sort order, `top_n` filtering, empty query validation, empty document list validation, HTTP error handling, missing results handling.

### Combined Model Manager & HTTP Suite
- Command: `python -m unittest tests\test_central_model_manager.py tests\test_server_adapter.py tests\test_http_client.py tests\test_multimodal_http.py tests\test_embeddings_reranking.py`
- Result: **91/91 PASS** (0.772s)

---

## 7. Regression Results

- Command: `python -m unittest tests\test_memory.py`
- Result: **25/25 PASS** (0.861s)
- Confirmed zero regression in `MemoryManager`, `VectorStore`, `MemoryRetriever`, and SQLite persistence hydration.

---

## 8. Live Server Smoke Test (Hardware Execution)

A live sequential execution test was performed on the host machine:
1. **Qwen3-Embedding-4B Server (Port 9933)**:
   - Requested role `embeddings`. Server spawned and reported ready at `http://127.0.0.1:9933/v1/embeddings`.
   - `provider.embed("Hello WHIS")` executed successfully.
   - Vector returned with dimension **2560**.
   - Server released cleanly.
2. **BGE-Reranker-v2-M3 Server (Port 9932)**:
   - Requested role `reranker`. Server spawned and reported ready at `http://127.0.0.1:9932/v1/rerank`.
   - `client.rerank("WHIS assistant", ["WHIS is an AI assistant", "Python is a programming language", "Local models run on CPU"])` executed successfully.
   - Returned 3 ranked results sorted by relevance:
     - Rank 1 (Index 0, Score: +4.9845): *"WHIS is an AI assistant"*
     - Rank 2 (Index 2, Score: -10.7206): *"Local models run on CPU"*
     - Rank 3 (Index 1, Score: -10.9958): *"Python is a programming language"*
   - Server released cleanly.
3. **Process Verification**: `Get-Process | Where-Object { $_.ProcessName -like "*llama*" }` verified 0 running processes post-execution.

---

## 9. Registry and Port Verification

| Role | Model ID | Registry Port | Verified Endpoint | Server Flags Verified |
|---|---|---|---|---|
| `embeddings` | `qwen3-embedding-4b` | 9933 | `http://127.0.0.1:9933/v1/embeddings` | `--embeddings` |
| `reranker` | `bge-reranker-v2-m3` | 9932 | `http://127.0.0.1:9932/v1/rerank` | `--reranking` |

---

## 10. Next Steps

- **Phase 4.1 Step 4**: Assistant Agent Server Policy — Enable `AssistantAgent` to opt into server execution for fast conversational multi-turn flows while preserving default CLI execution.
