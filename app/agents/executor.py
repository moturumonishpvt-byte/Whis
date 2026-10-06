"""Executor component for WHIS agent plan execution.

Executes planned actions strictly through ToolRegistry and PermissionManager.
Never executes shell commands directly or bypasses security policies.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Dict, Optional

from app.agents.planner import ActionType, PlanStep
from app.core.permissions import PermissionManager
from app.tools.base import ToolRegistry, ToolResult

logger = logging.getLogger(__name__)


@dataclass
class ExecutionResult:
    """Outcome of executing a single PlanStep."""

    success: bool
    step_id: str
    action_type: ActionType
    tool_name: Optional[str]
    output: Any = None
    error: Optional[str] = None
    requires_confirmation: bool = False
    confirmation_reason: Optional[str] = None


class Executor:
    """Executes PlanSteps with strict permission enforcement."""

    def __init__(
        self,
        tool_registry: Optional[ToolRegistry] = None,
        permission_manager: Optional[PermissionManager] = None,
        vision_engine: Optional[Any] = None,
    ) -> None:
        self.permissions: PermissionManager = (
            permission_manager if permission_manager is not None else PermissionManager()
        )
        self.tools: ToolRegistry = (
            tool_registry if tool_registry is not None else ToolRegistry(self.permissions)
        )
        self.vision_engine = vision_engine

    def execute_step(self, step: PlanStep, confirmed: bool = False) -> ExecutionResult:
        """Execute a single PlanStep.

        Args:
            step: PlanStep to execute.
            confirmed: Explicit confirmation flag for CONFIRM / HIGH_RISK actions.

        Returns:
            ExecutionResult with success status, output, and error/confirmation info.
        """
        step.status = "RUNNING"

        if step.action_type == ActionType.TOOL:
            return self._execute_tool(step, confirmed=confirmed)
        elif step.action_type == ActionType.VISION:
            return self._execute_vision(step)
        elif step.action_type == ActionType.AUDIO:
            return self._execute_audio(step)
        elif step.action_type == ActionType.RESPOND:
            return self._execute_respond(step)
        else:
            err = f"Unknown action type: {step.action_type}"
            step.status = "FAILED"
            step.error = err
            return ExecutionResult(
                success=False,
                step_id=step.id,
                action_type=step.action_type,
                tool_name=step.tool_name,
                error=err,
            )

    def _execute_tool(self, step: PlanStep, confirmed: bool = False) -> ExecutionResult:
        """Execute a tool action through ToolRegistry with permission check."""
        if not step.tool_name:
            err = "Tool step missing tool_name."
            step.status = "FAILED"
            step.error = err
            return ExecutionResult(
                success=False,
                step_id=step.id,
                action_type=ActionType.TOOL,
                tool_name=None,
                error=err,
            )

        # Delegate execution strictly through ToolRegistry
        tool_res: ToolResult = self.tools.execute(
            step.tool_name,
            confirmed=confirmed,
            **step.arguments,
        )

        if tool_res.requires_confirmation:
            step.status = "CONFIRMATION_REQUIRED"
            step.error = tool_res.error
            return ExecutionResult(
                success=False,
                step_id=step.id,
                action_type=ActionType.TOOL,
                tool_name=step.tool_name,
                error=tool_res.error,
                requires_confirmation=True,
                confirmation_reason=tool_res.error,
            )

        if not tool_res.success:
            step.status = "FAILED"
            step.error = tool_res.error
            return ExecutionResult(
                success=False,
                step_id=step.id,
                action_type=ActionType.TOOL,
                tool_name=step.tool_name,
                output=tool_res.output,
                error=tool_res.error,
            )

        step.status = "COMPLETED"
        step.result = tool_res.output
        return ExecutionResult(
            success=True,
            step_id=step.id,
            action_type=ActionType.TOOL,
            tool_name=step.tool_name,
            output=tool_res.output,
        )

    def _execute_vision(self, step: PlanStep) -> ExecutionResult:
        """Route vision operations through VisionEngine."""
        if self.vision_engine is None:
            # Fall back to lazy-importing VisionEngine
            try:
                from app.vision import VisionEngine
                self.vision_engine = VisionEngine()
            except Exception as exc:
                err = f"VisionEngine not available: {exc}"
                step.status = "FAILED"
                step.error = err
                return ExecutionResult(
                    success=False,
                    step_id=step.id,
                    action_type=ActionType.VISION,
                    tool_name=step.tool_name,
                    error=err,
                )

        tool = step.tool_name
        try:
            if tool == "screenshot":
                out_path = step.arguments.get("output_path")
                res = self.vision_engine.capture_screen(output_path=out_path)
                if res.success:
                    step.status = "COMPLETED"
                    step.result = res.image_path
                    return ExecutionResult(
                        success=True,
                        step_id=step.id,
                        action_type=ActionType.VISION,
                        tool_name=tool,
                        output=res.image_path,
                    )
                else:
                    step.status = "FAILED"
                    step.error = res.error
                    return ExecutionResult(
                        success=False,
                        step_id=step.id,
                        action_type=ActionType.VISION,
                        tool_name=tool,
                        error=res.error,
                    )

            elif tool == "understand_image":
                img = step.arguments.get("image_path", "")
                prm = step.arguments.get("prompt", "Describe this image.")
                res = self.vision_engine.understand_image(image_path=img, prompt=prm)
                if res.success:
                    step.status = "COMPLETED"
                    step.result = res.text
                    return ExecutionResult(
                        success=True,
                        step_id=step.id,
                        action_type=ActionType.VISION,
                        tool_name=tool,
                        output=res.text,
                    )
                else:
                    step.status = "FAILED"
                    step.error = res.error
                    return ExecutionResult(
                        success=False,
                        step_id=step.id,
                        action_type=ActionType.VISION,
                        tool_name=tool,
                        error=res.error,
                    )

            elif tool == "ocr":
                img = step.arguments.get("image_path", "")
                eng = step.arguments.get("engine", "auto")
                res = self.vision_engine.extract_text(image_path=img, engine=eng)
                if res.success:
                    step.status = "COMPLETED"
                    step.result = res.text
                    return ExecutionResult(
                        success=True,
                        step_id=step.id,
                        action_type=ActionType.VISION,
                        tool_name=tool,
                        output=res.text,
                    )
                else:
                    step.status = "FAILED"
                    step.error = res.error
                    return ExecutionResult(
                        success=False,
                        step_id=step.id,
                        action_type=ActionType.VISION,
                        tool_name=tool,
                        error=res.error,
                    )

            else:
                err = f"Unsupported vision tool '{tool}'"
                step.status = "FAILED"
                step.error = err
                return ExecutionResult(
                    success=False,
                    step_id=step.id,
                    action_type=ActionType.VISION,
                    tool_name=tool,
                    error=err,
                )

        except Exception as exc:
            err = f"Vision execution failed: {exc}"
            step.status = "FAILED"
            step.error = err
            return ExecutionResult(
                success=False,
                step_id=step.id,
                action_type=ActionType.VISION,
                tool_name=tool,
                error=err,
            )

    def _execute_audio(self, step: PlanStep) -> ExecutionResult:
        """Route audio operations through text_to_speech."""
        tool = step.tool_name
        try:
            if tool in ("speak", "tts"):
                from app.audio.text_to_speech import speak
                text = step.arguments.get("text", "")
                res = speak(text)
                if res.success:
                    step.status = "COMPLETED"
                    step.result = f"Spoken: {text}"
                    return ExecutionResult(
                        success=True,
                        step_id=step.id,
                        action_type=ActionType.AUDIO,
                        tool_name=tool,
                        output=step.result,
                    )
                else:
                    step.status = "FAILED"
                    step.error = res.error
                    return ExecutionResult(
                        success=False,
                        step_id=step.id,
                        action_type=ActionType.AUDIO,
                        tool_name=tool,
                        error=res.error,
                    )
            else:
                err = f"Unsupported audio tool '{tool}'"
                step.status = "FAILED"
                step.error = err
                return ExecutionResult(
                    success=False,
                    step_id=step.id,
                    action_type=ActionType.AUDIO,
                    tool_name=tool,
                    error=err,
                )
        except Exception as exc:
            err = f"Audio execution failed: {exc}"
            step.status = "FAILED"
            step.error = err
            return ExecutionResult(
                success=False,
                step_id=step.id,
                action_type=ActionType.AUDIO,
                tool_name=tool,
                error=err,
            )

    def _execute_respond(self, step: PlanStep) -> ExecutionResult:
        """Direct conversational response."""
        resp = step.arguments.get("model_response") or step.arguments.get("prompt") or step.description
        step.status = "COMPLETED"
        step.result = resp
        return ExecutionResult(
            success=True,
            step_id=step.id,
            action_type=ActionType.RESPOND,
            tool_name=None,
            output=resp,
        )
