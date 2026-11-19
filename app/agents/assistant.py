"""Assistant Agent for WHIS.

Coordinates the complete agent lifecycle:
UNDERSTAND -> PLAN -> EXECUTE -> OBSERVE -> VERIFY -> CORRECT / FINISH.

Enforces strict safety boundaries, tool registry permissions, and timeout controls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import time
import threading
from typing import Any, Callable, Dict, List, Optional

from app.ai.router import ModelRouter
from app.agents.executor import ExecutionResult, Executor
from app.agents.observer import Observation, Observer
from app.agents.planner import ActionType, Plan, Planner, PlanStep
from app.agents.verifier import VerificationResult, Verifier
from app.core.permissions import PermissionManager
from app.tools import create_default_registry
from app.tools.base import ToolRegistry

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_SECONDS = 60.0


@dataclass
class AgentResult:
    """Comprehensive outcome of an agent.run() invocation."""

    success: bool
    final_response: str
    steps_executed: List[PlanStep] = field(default_factory=list)
    tools_used: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    requires_confirmation: bool = False
    confirmation_reason: Optional[str] = None
    plan: Optional[Plan] = None
    elapsed_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "final_response": self.final_response,
            "steps_executed": [s.to_dict() for s in self.steps_executed],
            "tools_used": self.tools_used,
            "errors": self.errors,
            "requires_confirmation": self.requires_confirmation,
            "confirmation_reason": self.confirmation_reason,
            "elapsed_seconds": self.elapsed_seconds,
        }


class AssistantAgent:
    """The central agent coordinating planning, execution, observation, and verification."""

    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        permission_manager: Optional[PermissionManager] = None,
        memory_manager: Optional[Any] = None,
        vision_engine: Optional[Any] = None,
        inference_engine: Optional[Any] = None,
        max_plan_steps: int = 8,
        max_retries_per_step: int = 1,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        model_router: Optional[ModelRouter] = None,
        use_server: bool = False,
    ) -> None:
        self.permissions: PermissionManager = (
            permission_manager if permission_manager is not None else PermissionManager()
        )
        self.tools: ToolRegistry = (
            tool_registry
            if tool_registry is not None
            else create_default_registry()
        )
        # Ensure registry shares permissions
        if tool_registry is None:
            self.tools.permissions = self.permissions

        self.memory_manager = memory_manager
        self.vision_engine = vision_engine
        self.inference_engine = inference_engine
        self.timeout = max(1.0, timeout)
        self.use_server = use_server

        # Subsystems
        self.planner = Planner(
            inference_engine=inference_engine,
            memory_manager=memory_manager,
            max_steps=max_plan_steps,
            model_router=model_router,
            use_server=use_server,
        )
        self.executor = Executor(
            tool_registry=self.tools,
            permission_manager=self.permissions,
            vision_engine=vision_engine,
        )
        self.observer = Observer()
        self.verifier = Verifier(max_retries_per_step=max_retries_per_step)

    def run(
        self,
        task: str,
        confirmed: bool = False,
        cancel_event: Optional[threading.Event] = None,
        activity_callback: Optional[Callable[[str], None]] = None,
        use_server: Optional[bool] = None,
    ) -> AgentResult:
        """Run an agent task from start to finish.

        Args:
            task: Natural-language user instruction.
            confirmed: User confirmation for CONFIRM / HIGH_RISK actions.
            cancel_event: Optional threading.Event to cancel execution.
            activity_callback: Optional callback receiving human-readable status.
            use_server: If specified, overrides instance use_server policy for planning/vision.

        Returns:
            AgentResult detailing execution success, tools used, errors, and responses.
        """
        t_start = time.monotonic()
        active_use_server = self.use_server if use_server is None else use_server

        if not task or not task.strip():
            return AgentResult(
                success=False,
                final_response="Task cannot be empty.",
                errors=["Task cannot be empty."],
                elapsed_seconds=0.0,
            )

        task_clean = task.strip()
        logger.info("AssistantAgent: starting task '%s' (confirmed=%s, use_server=%s)", task_clean, confirmed, active_use_server)
        if activity_callback is not None:
            activity_callback("Planning...")

        # 1. UNDERSTAND & PLAN
        try:
            plan = self.planner.create_plan(task_clean, use_server=active_use_server)
        except Exception as exc:
            logger.error("Planning failed: %s", exc)
            return AgentResult(
                success=False,
                final_response=f"Failed to create execution plan: {exc}",
                errors=[str(exc)],
                elapsed_seconds=time.monotonic() - t_start,
            )

        executed_steps: List[PlanStep] = []
        tools_used: List[str] = []
        errors: List[str] = []
        step_outputs: List[str] = []
        if activity_callback is not None:
            activity_callback("Plan ready")

        # 2. EXECUTE -> OBSERVE -> VERIFY loop
        for step in plan.steps:
            # Check timeout boundary
            if (time.monotonic() - t_start) > self.timeout:
                timeout_err = f"Execution timed out after {self.timeout}s."
                errors.append(timeout_err)
                step.status = "CANCELLED"
                step.error = timeout_err
                executed_steps.append(step)
                if activity_callback is not None:
                    activity_callback("Timed out")
                break

            if step.tool_name and step.tool_name not in tools_used:
                tools_used.append(step.tool_name)
            if activity_callback is not None:
                activity_callback(step.tool_name or step.action_type.value)

            # Execution attempt with bounded retry
            step_success = False
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    step.status = "CANCELLED"
                    step.error = "Execution canceled by user."
                    errors.append(step.error)
                    if activity_callback is not None:
                        activity_callback("Canceled")
                    break
                # Check timeout before executing attempt
                if (time.monotonic() - t_start) > self.timeout:
                    errors.append(f"Execution timed out during step '{step.id}'.")
                    step.status = "CANCELLED"
                    break

                exec_res: ExecutionResult = self.executor.execute_step(step, confirmed=confirmed)

                # Check if confirmation is required
                if exec_res.requires_confirmation:
                    executed_steps.append(step)
                    if activity_callback is not None:
                        activity_callback("Confirmation required")
                    return AgentResult(
                        success=False,
                        final_response=f"Confirmation required for action '{step.tool_name}': {exec_res.confirmation_reason}",
                        steps_executed=executed_steps,
                        tools_used=tools_used,
                        errors=[exec_res.confirmation_reason or "Confirmation required."],
                        requires_confirmation=True,
                        confirmation_reason=exec_res.confirmation_reason,
                        plan=plan,
                        elapsed_seconds=time.monotonic() - t_start,
                    )

                # OBSERVE
                if activity_callback is not None:
                    activity_callback("Verifying...")
                obs: Observation = self.observer.observe(step, exec_res)

                # VERIFY
                ver: VerificationResult = self.verifier.verify(step, exec_res, obs)

                if ver.verified:
                    step.status = "COMPLETED"
                    step_success = True
                    if activity_callback is not None:
                        activity_callback("Completed")
                    if exec_res.output is not None:
                        step_outputs.append(str(exec_res.output))
                    break

                # Verification failed: check if bounded retry is allowed
                if ver.retry_recommended and step.retries < self.verifier.max_retries:
                    step.retries += 1
                    step.status = "RETRIED"
                    logger.warning(
                        "Step '%s' failed verification (%s). Retrying (attempt %d)...",
                        step.id,
                        ver.reason,
                        step.retries,
                    )
                    continue
                else:
                    # Final step failure
                    step.status = "FAILED"
                    step.error = ver.reason
                    errors.append(ver.reason)
                    if activity_callback is not None:
                        activity_callback("Failed")
                    break

            executed_steps.append(step)

            # If a critical step failed, halt remaining steps
            if not step_success:
                logger.warning("Step '%s' failed. Halting plan execution.", step.id)
                break

        elapsed = time.monotonic() - t_start
        all_success = len(errors) == 0 and all(s.status == "COMPLETED" for s in executed_steps)

        # 3. FINISH / SYNTHESIZE RESPONSE
        if all_success:
            if step_outputs:
                final_response = step_outputs[-1]
                if len(step_outputs) > 1 and not any(k in final_response.lower() for k in ("file", "created", "path", "items")):
                    final_response = "\n".join(step_outputs)
            else:
                final_response = f"Successfully completed: {task_clean}"

            # Memory integration: optionally record meaningful successful task
            if self.memory_manager is not None:
                try:
                    # Avoid recording noisy/trivial single-word queries
                    if len(task_clean.split()) >= 3:
                        mem_content = f"Completed task: {task_clean}. Result: {final_response[:200]}"
                        self.memory_manager.remember(
                            content=mem_content,
                            category="working",
                            metadata={"agent_task": True, "tools": tools_used},
                        )
                except Exception as exc:
                    logger.debug("Memory recording skipped: %s", exc)

        else:
            final_response = f"Task failed: {'; '.join(errors)}"

        return AgentResult(
            success=all_success,
            final_response=final_response,
            steps_executed=executed_steps,
            tools_used=tools_used,
            errors=errors,
            plan=plan,
            elapsed_seconds=elapsed,
        )
