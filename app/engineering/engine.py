"""Autonomous Software Engineering Execution Engine for WHIS.

Coordinates the complete engineering lifecycle:
Project Understanding -> Requirements Analysis -> Planning -> Execution -> Testing -> Inspection -> Correction -> Verification.
"""

from __future__ import annotations

import logging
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
    ) -> Dict[str, Any]:
        """Execute the full autonomous engineering cycle for a task."""
        t_start = time.monotonic()
        logger.info("AutonomousEngine: starting task '%s': %s", task_id, objective)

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

        # Check approval requirements
        if plan.requires_approval and not confirmed:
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
            git_res = git_tool.execute(action="checkpoint", message=f"Task {task_id}: {objective[:60]}")
            self.store.update_task_state(task_id, TaskState.EXECUTING, checkpoint_ref=checkpoint_ref)

        # 5. Dependency-Aware Execution Loop
        _update(TaskState.EXECUTING, "Executing engineering plan...")
        executed_subtasks = []
        overall_success = True
        errors = []

        for subtask in plan.subtasks:
            subtask.status = "RUNNING"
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
                )
                if sp_res.get("overall_success"):
                    subtask.status = "COMPLETED"
                    subtask.result = sp_res
                else:
                    subtask.status = "FAILED"
                    subtask.error = "Specialist execution failed."
                    errors.append(subtask.error)
                    overall_success = False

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
        final_state = TaskState.COMPLETED if overall_success else TaskState.FAILED
        elapsed = time.monotonic() - t_start

        report = {
            "task_id": task_id,
            "objective": objective,
            "intent": plan.intent.value,
            "success": overall_success,
            "state": final_state.value,
            "subtasks_executed": len(executed_subtasks),
            "errors": errors,
            "elapsed_seconds": elapsed,
            "workspace": str(self.workspace_root),
        }

        self.store.update_task_state(
            task_id,
            final_state,
            report_dict=report,
            error="; ".join(errors) if errors else None,
        )
        _update(final_state, f"Task completed with status: {final_state.value}")

        return report
