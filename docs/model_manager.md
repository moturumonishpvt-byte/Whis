# WHIS Model Manager Documentation

The Centralized Model Manager (`core.model_manager`) coordinates the lifecycle of local `llama.cpp` model servers based on `config/model_registry.json`.

---

## 1. Initializing the Model Manager

```python
from core.model_manager import ModelManager

# Initialize with default settings (automatically resolves config/model_registry.json)
mm = ModelManager()

# Alternatively, customize paths or eviction behavior
mm = ModelManager(
    registry_path="config/model_registry.json",
    auto_evict=True, # Automatically unloads currently running models when memory limit is reached
)
```

---

## 2. Requesting a Model

Requesting a model ensures its server is started, ready, and returns the appropriate OpenAI-compatible API endpoint:

```python
# Starts the model if not running, waits for /health to return HTTP 200, returns endpoint
endpoint = mm.request_model("assistant")
print("Ready at:", endpoint)
# Outputs: http://127.0.0.1:9930/v1/chat/completions
```

### Endpoints by Role
- **Chat / Code / Agentic:** `http://127.0.0.1:<port>/v1/chat/completions`
- **Vision / OCR:** `http://127.0.0.1:<port>/v1/chat/completions` (uses `--mmproj`)
- **Embeddings:** `http://127.0.0.1:<port>/v1/embeddings` (uses `--embeddings`)
- **Reranker:** `http://127.0.0.1:<port>/v1/rerank` (uses `--reranking`)

---

## 3. Checking Model Status

You can check real-time health and process state for a single model or all registered models:

```python
# Check single model
status = mm.get_status("assistant")
print(f"Running: {status.is_running}, Ready: {status.is_ready}, PID: {status.pid}")

# Check all models
for s in mm.list_status():
    print(f"{s.id} ({s.name}): {s.health_status} on port {s.port}")
```

---

## 4. Stopping a Model

```python
# Stop a specific model server
mm.stop_model("assistant")

# Stop all running servers
mm.stop_all()
```

---

## 5. Model Switching & Memory Management

To respect the target hardware (16 GB RAM, 2 CPU threads), `config/model_registry.json` specifies:
```json
"max_heavy_models_loaded": 1
```

When `auto_evict=True` (default):
- If `assistant` is running and `agentic` is requested, `assistant` is gracefully terminated before `agentic` starts.
- If `auto_evict=False`, attempting to load beyond `max_heavy_models_loaded` raises `ConcurrencyLimitError`.

---

## 6. Adding Another Model to the Registry

To register a new model, edit `config/model_registry.json` under `"models"`:

```json
"my_new_model": {
  "name": "My-Custom-Model",
  "path": "models/llama.cpp/custom/my_model.gguf",
  "port": 9940,
  "role": "code_generation",
  "context_size": 4096,
  "threads": 2
}
```

- `path`: Workspace-relative or absolute path (supports Hugging Face cache snapshot directories).
- `projector`: (Optional) Path to multimodal projector file (for vision/OCR).
- `port`: A unique local port (must not conflict with existing services).
- `role`: One of `primary_assistant`, `agentic_reasoning`, `code_generation`, `vision`, `ocr`, `embeddings`, or `reranking`.

---

## 7. Application-Level HTTP Model Client (`app.ai.http_client`)

Application components consume persistent servers via `HttpModelClient`:

```python
from app.ai.http_client import HttpModelClient

client = HttpModelClient()

# Request chat completion via OpenAI-compatible endpoint
resp = client.chat_completion(
    messages=[
        {"role": "system", "content": "You are WHIS."},
        {"role": "user", "content": "Explain binary search."}
    ],
    model_role="assistant",  # Resolves port dynamically from ModelManagerServerAdapter
    temperature=0.7,
    max_tokens=256,
)
print(resp.text)
```

### Opt-In Server Execution in `InferenceEngine` & `ModelRouter`

The `InferenceEngine` and `ModelRouter` accept an explicit `use_server: bool = False` parameter:

```python
from app.ai.inference import InferenceEngine

engine = InferenceEngine()

# 1. Default CLI mode (llama-cli.exe one-shot)
resp_cli = engine.ask("What is Python?")

# 2. Persistent server mode (llama-server.exe HTTP daemon)
resp_server = engine.ask("What is Python?", use_server=True)
```

---

## 8. Multimodal Vision & OCR HTTP Integration

`VisionEngine` and `OCREngine` support persistent server execution via `use_server: bool = False`:

```python
from app.vision import VisionEngine
from app.models.ocr import OCREngine

vision = VisionEngine()
ocr = OCREngine()

# 1. Vision via persistent Qwen3-VL-4B server (port 9934)
vision_res = vision.understand_image(
    image_path="screen.png",
    prompt="What is on the screen?",
    use_server=True,
)
print("Vision text:", vision_res.text)

# 2. OCR via persistent GLM-OCR server (port 9935)
ocr_res = ocr.extract_text(
    image_path="document.png",
    use_server=True,
)
print("OCR text:", ocr_res.text)
```

Images are converted to base64 data URIs and transmitted inside OpenAI-compatible structured user messages:
```json
{
  "role": "user",
  "content": [
    {"type": "text", "text": "Extract all text"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
  ]
}
```

---

## 9. HTTP Embeddings & Reranking Integration

The memory and retrieval subsystem (`app.memory`) supports persistent llama-server endpoints for semantic embeddings and candidate reranking.

### Opt-In HTTP Embeddings (`HttpEmbeddingProvider`)

Implements the standard `EmbeddingProvider` interface. Resolves port dynamically through `ModelManagerServerAdapter` using model role `embeddings` (Qwen3-Embedding-4B, port 9933) and queries `/v1/embeddings`:

```python
from app.memory.embeddings import HttpEmbeddingProvider

# Uses ModelManagerServerAdapter singleton by default
provider = HttpEmbeddingProvider()

# Single string embedding
vector = provider.embed("User preference: prefers dark mode")
print(f"Dimension: {len(vector)}")  # 2560

# Batch embedding
vectors = provider.embed_batch([
    "Query candidate 1",
    "Query candidate 2"
])
```

### Opt-In HTTP Reranking (`HttpRerankerClient`)

Queries persistent llama-server reranker endpoints via `/v1/rerank`. Resolves port dynamically using model role `reranker` (BGE-Reranker-v2-M3, port 9932):

```python
from app.memory.reranker import HttpRerankerClient

client = HttpRerankerClient()

response = client.rerank(
    query="WHIS assistant",
    documents=[
        "WHIS is an AI assistant",
        "Python is a programming language",
        "Local models run on CPU"
    ],
    top_n=2  # Optional limit
)

for item in response.results:
    print(f"[{item.relevance_score:.4f}] Index {item.index}: {item.document}")
```

### Strict Error Handling & Safety
- **No silent fallbacks**: In case of HTTP/server errors or timeouts, `HttpEmbeddingProvider` raises `EmbeddingError` and `HttpRerankerClient` raises `RerankerError`.
- **Default preservation**: Existing retrieval components default to `MockEmbeddingProvider` or CLI paths unless explicitly configured to use `HttpEmbeddingProvider`.

---

## 10. Agent & UI Facade Production Integration

Both the autonomous agent (`AssistantAgent`) and the user desktop facade (`WhisFacade`) support persistent server mode:

### AssistantAgent Server Policy
`AssistantAgent` and `Planner` support `use_server: bool = False` during initialization and per invocation (`run(..., use_server=True)`).
- When `use_server=True`, model-assisted planning delegates to persistent servers via `ModelRouter.ask_agent(..., capability="reasoning", use_server=True)`.
- When `use_server=False` (default), deterministic rule-based planning or one-shot CLI execution remains active.

### WHIS Desktop Interface (`UISettings` & `WhisFacade`)
- The UI configuration (`config/ui.yaml`) supports the `use_server: bool` setting (default `False`).
- When `use_server: True` is configured, chat turns and agent invocations route through persistent llama-server daemons for fast, low-latency multi-turn conversations without process re-spawn overhead.




