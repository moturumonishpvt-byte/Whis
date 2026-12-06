# WHIS Living Development Context

## A. CURRENT STATE

- **Current development phase:** Post-implementation release hardening and documentation/SDD setup.
- **Current stage:** Central project documentation established.
- **Current task:** Audit complete and `docs/WHIS_MAIN.md` plus `docs/WHIS_CONTEXT_UPDATE.md` created.
- **Completed in this stage:**
  - Inventory of project-owned source, documentation, tests, reports, generated artifacts, runtimes, caches, and bundled dependencies.
  - Full audit of WHIS-authored Markdown under `docs/` and `docs/reports/`.
  - Cross-check of reports against current source entry points and configuration.
- **Remaining:**
  - Reverify real vision/OCR inference.
  - Clean the desktop UI/voice baseline.
  - Re-run a fresh, environment-compatible full test suite.
  - Continue release hardening.
- **Immediate next action:** Start with a fresh relevant verification pass for UI, voice dependencies, vision/OCR, and the full suite; do not begin application feature work until requirements are explicit.

## B. DEVELOPMENT CHECKLIST

| Status | Task or prompt | Requested work | Actual implementation | Verification evidence | Remaining issues |
|---|---|---|---|---|---|
| VERIFIED | Model Manager core | Centralized lifecycle, registry, health checks, CPU/port/memory safety | `core/model_manager/` and `app/ai/server_adapter.py` | Core/adapter unit suites and earlier real hardware smoke tests | Reverify against current worktree/config |
| VERIFIED | HTTP model integration | Shared HTTP chat client and opt-in server paths | `app/ai/http_client.py`, inference/router integration | Focused unit suites and live coding smoke test | No separate live retest in this audit |
| VERIFIED | Multimodal HTTP integration | Vision/OCR HTTP payloads | Base64 image support and vision/OCR server routing | 10 multimodal tests, vision regression suite, earlier smoke tests | Real current hardware remains unverified |
| VERIFIED | Embeddings/reranking | Persistent embedding/reranker endpoints | HTTP provider and reranker client | 17 focused tests and live earlier smoke tests | Reverify current environment |
| VERIFIED | Prompts 1-4 | Model, tools/MCP, autonomous engine, and VSCodium interface | Integrated source under `app/` and `whis-agent/` | Reported focused suites and acceptance logs | Historical reports require current rerun |
| VERIFIED | Prompt 5 E2E repair | Stable autonomous task execution and UI report flow | Engine, API, persistence, and webview repairs | Acceptance run and 5.1-5.6 focused suites | Full current suite not rerun in this audit |
| VERIFIED | Security/release audit fixes | Confirmation, terminal, path, overwrite, cancellation hardening | API/tool/engineering security fixes | Targeted 95-test security suite and 210-test relevant suite reported | Full production readiness remains blocked |
| NEEDS VERIFICATION | User-controlled model selection | Auto/manual exact model selection and attachment controls | `/api/models`, `/api/chat`, desktop and VS Code selectors | Catalog/strict-validation suites and TypeScript compilation reported | Real 230M/350M/0.6B and 4B behavior varies; vision/OCR needs hardware |
| NEEDS VERIFICATION | Desktop UI and voice | Stable Tkinter UI, STT/TTS, voice controls | `app/ui/window.py`, `app/audio/` | Some 37-test UI/voice work is reported | 4 UI assertion mismatches and environment-dependent voice dependencies remain |
| NEEDS VERIFICATION | Vision and OCR | Real screen capture, image understanding, and OCR | `app/vision/` and `app/models/ocr.py` | Unit and mock coverage exists | No successful current real vision/OCR smoke test |
| REVERIFY | Full test suite | Fresh complete regression verification | Existing 38-test module set | Earlier report: 670 tests, 652 passed/completed, 3 failures, 15 errors | Missing dependencies, RAM, stale mocks, UI, screen, and voice issues |
| DONE | SDD central documentation | Add only the two central project documents | This pair of documents | File creation and source/report cross-check | Future agents must keep these concise and current |

## C. COMPLETED DEVELOPMENT HISTORY

1. **Project foundation and roadmap:** Model infrastructure, CLI registry, local llama.cpp runtime, Tkinter, memory, and 12-phase tracker established.
2. **Central Model Manager:** `core/model_manager/` added for lifecycle, health, ports, and one-heavy-model concurrency.
3. **Application integration:** Server adapter and HTTP client added with opt-in server mode and backward-compatible CLI defaults.
4. **Multimodal and memory integration:** Vision/OCR, embeddings, reranking, and RAG reranking wired.
5. **Prompt 1:** All seven model roles were reported live-verified historically; later evidence does not independently reverify every role.
6. **Prompt 2:** Engineering tools, permission tiers, MCP, and 22 specialist definitions implemented.
7. **Prompt 3:** Project intelligence, planning, persistence, browser capture, and autonomous correction engine implemented.
8. **Prompt 4:** HTTP/SSE API and VSCodium extension UI integrated.
9. **Prompt 5:** Task ID, indexing, RAM, approval, file extraction, test execution, monitor, report, and state consistency repaired.
10. **Prompts 6-7.1:** Local model tiers, deterministic routing, external-server reuse, quality escalation, and strict manual model behavior added.
11. **December 1 intelligence repair:** Conversation prompts, exact manual model dispatch, image validation, and desktop/extension stability addressed.
12. **Security and release audit:** Critical confirmation bypass, terminal execution, path escape, overwrite, checkpoint, cancellation, and request-size issues hardened.
13. **Unified Windows tools and vision/OCR:** Tool metadata, window discovery/activation, permission-aware APIs, screen/OCR/vision endpoints, and task lifecycle aliases added.
14. **Current context update:** This SDD documentation audit added the two central documents.

## D. PENDING WORK

- Live GLM-OCR and Qwen3-VL verification.
- Live desktop screen-capture verification.
- Coordinate mouse/keyboard automation.
- Camera and continuous-device integration, only as authorized.
- Email, messaging, calendar, and external-account integrations.
- Document and audio attachment pipelines.
- Dedicated VS Code conversational transcript UI.
- Full UI assertion cleanup.
- Voice dependency and local worker verification.
- A fresh complete test run without relying on historical pass claims.
- Production installer/package validation and Phase 12 release work.

## E. VERIFICATION REQUIRED

1. Re-run registry validation and relevant model/API/router suites on the current worktree.
2. Re-run 230M, 350M, 0.6B, 4B, vision, and OCR live hardware smoke tests individually.
3. Verify external PIDs 11608/9939 and 18976/9938 are preserved or document their absence.
4. Re-run desktop UI and voice tests after installing/locating required runtime dependencies.
5. Re-run native Windows screen capture.
6. Re-run targeted security suites after current source changes.
7. Re-run full test discovery and classify each failure as environment, stale test, or implementation defect.

## F. REJECTED AND SUPERSEDED WORK

- Do not silently fall back from strict manual or opt-in server mode to CLI execution.
- Do not replace or terminate positively identified external llama-server processes.
- Do not use always-on microphone/screen monitoring.
- Do not create model servers independently from the centralized manager.
- Do not use caller-controlled HTTP `confirmed=true` tool execution.
- Do not run arbitrary PowerShell text/shell commands or automatic whole-workspace Git checkpoints.
- Do not rely on the old 612/616-style claims after later source changes; the latest reported 670-test run remains the relevant cautionary baseline.

## G. TECHNICAL DECISIONS AND BLOCKERS

- Target: Windows, Intel Core i3-1005G1, 16 GB RAM, CPU-only `-ngl 0`, two threads.
- Runtime policy: `max_heavy_models_loaded = 1`.
- Default inference is CLI; persistent-server mode is opt-in.
- External server reuse is allowed only after canonical model-path and `/health` identity verification.
- Known conflicts:
  - `config/model_registry.json` currently defines 10 server role entries, while `config/models.yaml` defines user-facing chat/model entries separately.
  - Real 4B loading may exceed currently available RAM.
  - Small 230M/350M/0.6B tiers can be truncated or expose internal reasoning.
  - Vision/OCR are source-integrated but not independently verified on the current host.
  - Voice dependencies, UI assertions, and screen capture are environment-sensitive.

## H. ACTIVE TASK SPECIFICATION

- **Objective:** Establish reliable Spec-Driven Development context for future WHIS work.
- **Requirements:** Preserve existing application implementation and reports; create/update only the two central docs.
- **Scope:** Read all project-owned docs, reports, test evidence, and actual relevant source/configuration.
- **Affected files:** `docs/WHIS_MAIN.md`, `docs/WHIS_CONTEXT_UPDATE.md`.
- **Acceptance criteria:**
  - Exactly these two central documentation files exist or are updated.
  - Claims are evidence-based and historical reports are reconciled with current source.
  - Application source, configuration, tests, dependencies, and existing reports remain untouched.
- **Verification:** Confirm Markdown inventory and git diff show only the two requested documentation additions.
- **Current status:** COMPLETED for the central-documentation task. No feature implementation task is active.

### Session checkpoint - 2026-12-03

- **Task:** Apply the WHIS Development Session Instructions for every new session.
- **User instructions received:** Read `docs/WHIS_MAIN.md` first, then `docs/WHIS_CONTEXT_UPDATE.md`; record each new task before implementation; investigate and verify before coding; preserve history; update this file throughout and before session completion.
- **Agent actions:** Mandatory project context was read in full. No application source, configuration, test, or report files were modified.
- **Files changed:** `docs/WHIS_CONTEXT_UPDATE.md` only for this checkpoint.
- **Completed work:** Session governance requirements were recorded and the previous active work state was preserved.
- **Verification:** Both central documents were read successfully; no implementation was attempted.
- **Unverified work:** No implementation work was requested or started.
- **Issues/blockers:** None; awaiting the user's next feature, correction, debugging, or implementation instruction.
- **Rejected/superseded work:** None.
- **Current development stage:** Post-implementation release hardening/documentation setup; no active implementation task.
- **Next action:** Interpret and record the next explicit WHIS task before changing implementation.

## SDD Workflow

For future tasks:

1. Read `WHIS_MAIN.md` and `WHIS_CONTEXT_UPDATE.md`.
2. Inspect relevant source, tests, and existing reports.
3. Convert the request into explicit requirements and acceptance criteria.
4. Plan affected components, implementation steps, and risks.
5. Implement only approved scope.
6. Run relevant tests and inspect actual output.
7. Update this context file with implementation outcome and evidence.

Do not invent requirements or claim success without evidence. Ask when important requirements are ambiguous.
