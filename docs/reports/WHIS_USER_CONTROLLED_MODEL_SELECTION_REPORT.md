# WHIS User-Controlled Model Selection Report

## 1. Architecture Reused

- `app.ai.model_manager.ModelRegistry`
- `app.ai.router.ModelRouter`
- `app.ai.inference.InferenceEngine`
- `app.ai.server_adapter.ModelManagerServerAdapter`
- `app.ui.facade.WHISApplication`
- Desktop Tkinter composer
- VS Code webview and `WhisClient`
- Existing vision/OCR engines

No duplicate model manager or selector architecture was created.

## 2. Files Changed

- `app/ai/model_manager.py`
- `app/ai/router.py`
- `app/ui/settings.py`
- `app/ui/facade.py`
- `app/ui/window.py`
- `app/api/server.py`
- `app/agents/specialists.py`
- `app/engineering/engine.py`
- `whis-agent/src/api/whisClient.ts`
- `whis-agent/src/panels/AgentPanel.ts`
- `whis-agent/src/panels/AgentViewProvider.ts`
- `whis-agent/media/panel.html`
- `tests/test_api_server.py`
- `tests/test_router.py`
- `tests/test_ui.py`
- `docs/WHIS_DEVELOPMENT_TRACKER.md`

## 3. Implemented Functionality

### Auto mode

- Uses the existing model router.
- Preserves automatic routing, policies, escalation, and conversation history.
- Returns actual selected model metadata where available.

### Manual mode

- Validates model ID against the authoritative YAML registry.
- Rejects unknown models.
- Rejects disabled or missing model files.
- Sends direct inference to the exact selected model.
- Uses no automatic fallback.
- Reports the failure or unavailable model explicitly.

### Model catalog

`GET /api/models` returns verified registry metadata, availability, category, input/output modalities, context, size, and server status.

### Exact chat dispatch

`POST /api/chat` accepts:

```json
{"prompt":"Hello","mode":"auto"}
```

or:

```json
{"prompt":"Explain this image","mode":"manual","model_id":"qwen3-vl-4b"}
```

Manual requests are validated and sent directly to `InferenceEngine.generate()`.

## 4. Verified Registry Capabilities

- 230M / 350M / 0.6B: text chat and generation.
- Qwen3.5-4B: text chat/generation.
- LFM2.5 Thinking: text/reasoning.
- Qwen3-VL-4B: text and image/vision input through existing vision pipeline.
- Qwen3-Coder-30B: text/code.
- GLM-OCR: image/OCR input through existing OCR pipeline.
- DeepSeek-OCR: experimental OCR.
- Embedding/reranker models are specialized retrieval components, not chat models.

## 5. Dynamic Desktop Input

- Auto/Manual selector in the Tkinter composer.
- Manual model combobox populated only from registered files.
- Attachment button enabled only for vision/OCR-capable manual models.
- Image formats limited to BMP, PNG, JPEG, GIF, WebP, TIFF.
- Image size limited to 20 MB.
- Text-only selections do not expose supported image attachment behavior.

## 6. VS Code Integration

- Model and mode selectors added to the existing webview panel.
- Models are grouped by category.
- Manual selection is persisted in webview state.
- Model metadata is loaded through `/api/models`.
- Task submission carries `mode` and `model_id`.
- WhisClient now exposes `getModels()` and `chat()`.

## 7. Conversation Quality

The existing short-term UI history remains preserved across model switching.

No duplicate user message is added to manual exact dispatch.

Manual dispatch uses the selected model system prompt and current conversation context.

No invalid response is claimed as success.

The 0.6B remains unsuitable for some sustained factual explanations and exposes reasoning; it should be escalated or replaced by a more capable installed model.

## 8. Security

- Manual model IDs are validated server-side.
- Unknown, disabled, and missing model files are rejected.
- Manual requests cannot silently fallback.
- The VS Code model selector is informational; the API remains authoritative.
- Attachment paths are validated and size-limited.
- Existing workspace, approval, terminal, and process safeguards remain preserved.

## 9. Tests

- Model catalog API tests: PASS.
- Unknown/manual model validation tests: PASS.
- Strict manual no-fallback test: PASS.
- 134 model/API/router/inference/UI tests: PASS.
- Desktop UI construction and routing compatibility tests: PASS.
- VS Code TypeScript compilation: PASS.

## 10. Real Hardware

The existing 230M and 9938 external server processes were preserved.

No additional model server was started or killed.

Real vision/OCR inference remains manually unverified.

## 11. Remaining Limitations

- The VS Code webview is currently task-oriented; a dedicated chat transcript endpoint is not embedded in it.
- Document attachments beyond existing OCR/image validation are not implemented.
- Audio attachment selection remains unavailable outside the existing microphone workflow.
- The 0.6B's response quality remains unsuitable for some factual and sustained conversations.
