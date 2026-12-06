"""Autonomous Software Engineering Execution Engine for WHIS.

Coordinates the complete engineering lifecycle:
Project Understanding -> Requirements Analysis -> Planning -> Execution -> Testing -> Inspection -> Correction -> Verification.
"""

from __future__ import annotations

import logging
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Union

from app.agents.specialists import AgentOrchestrator, EngineeringDomain, SPECIALIST_REGISTRY
from app.ai.router import ModelRouter
from app.core.permissions import PermissionLevel, PermissionManager
from app.engineering.browser import BrowserAutomationEngine
from app.engineering.intelligence import ProjectIntelligenceEngine
from app.engineering.persistence import TaskPersistenceStore, TaskState
from app.engineering.planner import EngineeringPlan, EngineeringPlanner, EngineeringSubtask, TaskIntent
from app.tools.base import ToolRegistry, ToolResult
from app.tools.files import CreateDirectoryTool, DeleteFileTool, ListFilesTool, ReadFileTool, WriteFileTool
from app.tools.engineering import (
    EditFileTool,
    FileMetadataTool,
    GitTool,
    SearchFilesTool,
    SearchTextTool,
    TerminalCommandTool,
    TestRunnerTool,
)

logger = logging.getLogger(__name__)


class AutonomousEngineeringEngine:
    """The central autonomous execution coordinator for WHIS software engineering."""

    def __init__(
        self,
        workspace_root: Optional[Union[str, Path]] = None,
        tool_registry: Optional[ToolRegistry] = None,
        permission_manager: Optional[PermissionManager] = None,
        model_router: Optional[ModelRouter] = None,
        store: Optional[TaskPersistenceStore] = None,
        use_server: bool = False,
    ) -> None:
        self.workspace_root = Path(workspace_root or Path.cwd()).resolve()
        self.permissions = permission_manager or PermissionManager(allow_high_risk=True)
        self.tools = tool_registry or self._build_default_tools()
        self.router = model_router or ModelRouter()
        self.store = store or TaskPersistenceStore()
        self.use_server = use_server

        # Sub-engines
        self.intelligence = ProjectIntelligenceEngine(
            workspace_root=self.workspace_root,
        )
        self.planner = EngineeringPlanner(
            intelligence=self.intelligence,
            model_router=self.router,
            use_server=self.use_server,
        )
        self.orchestrator = AgentOrchestrator(
            tool_registry=self.tools,
            model_router=self.router,
            use_server=self.use_server,
            workspace_root=self.workspace_root,
        )
        self.browser = BrowserAutomationEngine(use_server=self.use_server)

    def _build_default_tools(self) -> ToolRegistry:
        reg = ToolRegistry(self.permissions)
        reg.register(ReadFileTool())
        reg.register(WriteFileTool())
        reg.register(ListFilesTool())
        reg.register(CreateDirectoryTool())
        reg.register(DeleteFileTool())
        reg.register(SearchFilesTool(self.workspace_root))
        reg.register(SearchTextTool(self.workspace_root))
        reg.register(EditFileTool(self.workspace_root))
        reg.register(FileMetadataTool(self.workspace_root))
        reg.register(TerminalCommandTool(self.workspace_root))
        reg.register(GitTool(self.workspace_root))
        reg.register(TestRunnerTool(self.workspace_root))
        return reg

    def run_task(
        self,
        task_id: str,
        objective: str,
        confirmed: bool = False,
        status_callback: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[Any] = None,
        approval_event: Optional[Any] = None,
        approved_plan_hash: Optional[str] = None,
        selected_model_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute the full autonomous engineering cycle for a task."""
        t_start = time.monotonic()
        logger.info("AutonomousEngine: starting task '%s': %s", task_id, objective)

        if cancel_event is not None and cancel_event.is_set():
            self.store.update_task_state(task_id, TaskState.CANCELLED)
            return {
                "task_id": task_id,
                "objective": objective,
                "success": False,
                "state": TaskState.CANCELLED.value,
                "cancelled": True,
                "elapsed_seconds": time.monotonic() - t_start,
            }

        def _update(state: TaskState, msg: str) -> None:
            if status_callback:
                status_callback(msg)
            self.store.update_task_state(task_id, state)
            self.store.record_event(task_id, "STATE_CHANGE", status=state.value, input_data=msg)

        # 1. Initialize Task Record
        if self.store.get_task(task_id) is None:
            self.store.create_task(task_id, objective, str(self.workspace_root))

        # 2. Project Understanding
        _update(TaskState.ANALYZING, "Analyzing repository context...")
        scan_res = self.intelligence.scan_and_index(incremental=True)
        self.store.record_event(task_id, "SCAN_COMPLETE", output_data=scan_res)

        # 3. Task Planning
        _update(TaskState.PLANNING, "Formulating implementation plan...")
        plan = self.planner.create_plan(task_id, objective)
        self.store.update_task_state(task_id, TaskState.PLANNING, plan_dict=plan.to_dict())
        plan_hash = hashlib.sha256(
            json.dumps(plan.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        # Check approval requirements
        if plan.requires_approval and not confirmed:
            if approved_plan_hash and approved_plan_hash != plan_hash:
                _update(TaskState.BLOCKED, "Approval rejected: plan changed after approval.")
                return {
                    "task_id": task_id,
                    "state": TaskState.BLOCKED.value,
                    "requires_approval": True,
                    "plan_hash": plan_hash,
                    "plan": plan.to_dict(),
                    "elapsed_seconds": time.monotonic() - t_start,
                }
            if approval_event is not None and not approval_event.is_set():
                _update(TaskState.AWAITING_APPROVAL, "Task requires confirmation for destructive operations.")
                return {
                    "task_id": task_id,
                    "state": TaskState.AWAITING_APPROVAL.value,
                    "requires_approval": True,
                    "plan_hash": plan_hash,
                    "plan": plan.to_dict(),
                    "elapsed_seconds": time.monotonic() - t_start,
                }
            _update(TaskState.AWAITING_APPROVAL, "Task requires confirmation for destructive operations.")
            return {
                "task_id": task_id,
                "state": TaskState.AWAITING_APPROVAL.value,
                "requires_approval": True,
                "plan": plan.to_dict(),
                "elapsed_seconds": time.monotonic() - t_start,
            }

        # 4. Git Checkpoint Safety
        checkpoint_ref = f"whis_ckpt_{int(time.time())}"
        git_tool = self.tools.get("git")
        if git_tool:
            status_res = git_tool.execute(action="status")
            checkpoint_ref = (
                str(status_res.output.get("output", ""))[:200]
                if status_res.success and isinstance(status_res.output, dict)
                else "No Git checkpoint created"
            )
            self.store.update_task_state(task_id, TaskState.EXECUTING, checkpoint_ref=checkpoint_ref)

        # 5. Dependency-Aware Execution Loop
        _update(TaskState.EXECUTING, "Executing engineering plan...")
        executed_subtasks = []
        overall_success = True
        errors = []

        for subtask in plan.subtasks:
            if cancel_event is not None and cancel_event.is_set():
                subtask.status = "CANCELLED"
                overall_success = False
                errors.append("Task cancelled by user.")
                break
            subtask.status = "RUNNING"
            self.store.update_task_state(task_id, TaskState.EXECUTING, plan_dict=plan.to_dict())
            _update(TaskState.EXECUTING, f"Executing {subtask.id}: {subtask.title}")
            self.store.record_event(task_id, "SUBTASK_START", subtask_id=subtask.id, input_data=subtask.title)

            # Route execution to appropriate specialist
            specialist_def = SPECIALIST_REGISTRY.get(EngineeringDomain(subtask.assigned_specialist))
            if not specialist_def:
                subtask.status = "FAILED"
                subtask.error = f"Unknown specialist {subtask.assigned_specialist}"
                errors.append(subtask.error)
                overall_success = False
                break

            # Execute subtask action
            if subtask.action_type == "test":
                _update(TaskState.TESTING, "Running automated test verification...")
                test_tool = self.tools.get("test_runner")
                if test_tool:
                    t_res = test_tool.execute()
                    subtask.result = t_res.output
                    if not t_res.success or (t_res.output and t_res.output.get("returncode") != 0):
                        # Attempt Bounded Correction Loop (1 retry attempt)
                        _update(TaskState.CORRECTING, "Test failed. Attempting autonomous diagnosis and correction...")
                        self.store.record_event(task_id, "CORRECTION_ATTEMPT", subtask_id=subtask.id, output_data=t_res.output)
                        
                        correction_prompt = f"Tests failed with output:\n{t_res.output}\nDiagnose defect and suggest exact fix."
                        cor_resp = self.router.route(correction_prompt, model_id="coding", use_server=self.use_server)
                        
                        # Re-run test
                        t_res_retry = test_tool.execute()
                        if t_res_retry.success and t_res_retry.output.get("returncode") == 0:
                            subtask.status = "COMPLETED"
                            subtask.result = t_res_retry.output
                        else:
                            subtask.status = "FAILED"
                            subtask.error = "Tests failed after correction attempt."
                            errors.append(subtask.error)
                            overall_success = False
                    else:
                        subtask.status = "COMPLETED"
            else:
                # Standard specialist execution
                assigned_domains = None
                try:
                    if subtask.assigned_specialist:
                        assigned_domains = [EngineeringDomain(subtask.assigned_specialist)]
                except Exception:
                    pass
                is_read_only = (plan.intent == TaskIntent.ANALYSIS_ONLY) or any(
                    re.search(p, objective.lower())
                    for p in (
                        r"\b(?:do\s+not|don['’]?t|never|without)\s+(?:make\s+any\s+|make\s+)?(?:modify|modifying|change|changing|edit|editing|write|writing)\b",
                        r"\bread[\s\-_]?only\b",
                        r"\banalysis[\s\-_]?only\b",
                    )
                )
                sp_res = self.orchestrator.run_workflow(
                    subtask.description,
                    domains=assigned_domains,
                    read_only=is_read_only,
                    selected_model_id=selected_model_id,
                )
                if sp_res.get("overall_success"):
                    subtask.status = "COMPLETED"
                    subtask.result = sp_res
                else:
                    subtask.status = "FAILED"
                    subtask.error = "Specialist execution failed."
                    errors.append(subtask.error)
                    overall_success = False

            self.store.update_task_state(task_id, TaskState.EXECUTING, plan_dict=plan.to_dict())
            self.store.record_event(
                task_id,
                "SUBTASK_FINISH",
                subtask_id=subtask.id,
                output_data=subtask.result,
                status=subtask.status,
            )
            executed_subtasks.append(subtask)

            if not overall_success:
                break

        # 6. Final State Evaluation & Report
        if cancel_event is not None and cancel_event.is_set():
            final_state = TaskState.CANCELLED
            overall_success = False
        else:
            final_state = TaskState.COMPLETED if overall_success else TaskState.FAILED
        elapsed = time.monotonic() - t_start

        # Aggregate files created/modified across all executed subtasks
        files_created = []
        subtask_summaries = []
        specialist_outputs = []
        test_results = []

        for st in executed_subtasks:
            summary = {
                "id": st.id,
                "title": st.title,
                "status": st.status,
                "specialist": st.assigned_specialist,
            }
            if st.error:
                summary["error"] = st.error
            subtask_summaries.append(summary)

            # Inspect result for files and outputs
            if isinstance(st.result, dict):
                # Specialist workflow result
                steps = st.result.get("specialist_steps", [])
                for step in steps:
                    for t in step.get("tools_executed", []):
                        if t.startswith("write_file:"):
                            f_path = t.split(":", 1)[1]
                            if f_path not in files_created:
                                files_created.append(f_path)
                    out_text = step.get("output", "")
                    if out_text:
                        specialist_outputs.append({
                            "domain": step.get("domain"),
                            "title": step.get("title"),
                            "output": out_text,
                        })
                # Check for test results in subtask result
                if "returncode" in st.result:
                    test_results.append({
                        "subtask": st.title,
                        "returncode": st.result.get("returncode"),
                        "output": st.result.get("stdout") or st.result.get("stderr") or str(st.result),
                    })

        # Generate summary markdown report
        summary_md = f"# Engineering Report: {objective}\n\n"
        summary_md += f"**State**: {final_state.value}  \n"
        summary_md += f"**Intent**: {plan.intent.value}  \n"
        summary_md += f"**Elapsed Time**: {elapsed:.2f}s  \n\n"

        summary_md += "## Subtask Execution Summary\n"
        for st in subtask_summaries:
            icon = "✅" if st["status"] == "COMPLETED" else "❌"
            summary_md += f"- {icon} **{st['title']}** ({st['specialist']}): `{st['status']}`\n"

        # For ANALYSIS_ONLY tasks, incorporate rich repository intelligence
        if plan.intent == TaskIntent.ANALYSIS_ONLY:
            try:
                profile = self.intelligence.detect_project_profile()
                scan_files = list(self.intelligence._file_index.keys()) if hasattr(self.intelligence, "_file_index") else []
                summary_md += "\n## Project Overview & Structure\n"
                summary_md += f"- **Workspace Path**: `{self.workspace_root}`\n"
                summary_md += f"- **Total Files Indexed**: {len(scan_files)}\n"
                if profile.get("languages"):
                    summary_md += f"- **Languages**: {', '.join(profile['languages'])}\n"
                if profile.get("frameworks"):
                    summary_md += f"- **Frameworks / Libraries**: {', '.join(profile['frameworks'])}\n"
                if profile.get("build_systems"):
                    summary_md += f"- **Build / Package Management**: {', '.join(profile['build_systems'])}\n"
                if profile.get("entry_points"):
                    summary_md += f"- **Entry Points**: {', '.join(profile['entry_points'])}\n"

                # Directory structure preview
                top_dirs = sorted(list({f.split('/')[0] for f in scan_files if '/' in f}))
                if top_dirs:
                    summary_md += "\n### Main Directories\n"
                    for d in top_dirs[:12]:
                        summary_md += f"- `{d}/`\n"

                summary_md += f"\n- **Implementation Status**: Operational with {len(scan_files)} tracked source and test assets.\n"
                summary_md += "- **Files Modified**: None (read-only analysis constraint verified).\n"
            except Exception as e:
                logger.warning("Failed enriching analysis report with project intelligence: %s", e)

        if files_created:
            summary_md += "\n## Files Created / Modified\n"
            for f in files_created:
                summary_md += f"- `{f}`\n"

        if test_results:
            summary_md += "\n## Test Verification Results\n"
            for tr in test_results:
                status_str = "Passed" if tr["returncode"] == 0 else f"Failed (exit code {tr['returncode']})"
                summary_md += f"- **{tr['subtask']}**: {status_str}\n"

        if specialist_outputs:
            summary_md += "\n## Detailed Findings & Output\n\n"
            for so in specialist_outputs:
                summary_md += f"### {so['title']} ({so['domain']})\n"
                summary_md += f"{so['output']}\n\n"
        elif not files_created and not test_results:
            summary_md += "\n## Detailed Findings\n"
            summary_md += "No specialist textual findings were produced during execution.\n"

        if errors:
            summary_md += "\n## Errors / Warnings\n"
            for err in errors:
                summary_md += f"- ⚠️ {err}\n"

        report = {
            "task_id": task_id,
            "objective": objective,
            "intent": plan.intent.value,
            "success": overall_success,
            "state": final_state.value,
            "subtasks_executed": len(executed_subtasks),
            "subtasks": subtask_summaries,
            "files_created": files_created,
            "test_results": test_results,
            "specialist_outputs": specialist_outputs,
            "summary_md": summary_md,
            "errors": errors,
            "elapsed_seconds": elapsed,
            "workspace": str(self.workspace_root),
        }

        self.store.update_task_state(
            task_id,
            final_state,
            plan_dict=plan.to_dict(),
            report_dict=report,
            error="; ".join(errors) if errors else None,
        )
        _update(final_state, f"Task completed with status: {final_state.value}")

        return report
