"""Observer component for WHIS agent plan execution.

Performs lightweight, immediate post-execution observation of system state
and tool outputs. Does not run continuous background monitoring loops.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from app.agents.executor import ExecutionResult
from app.agents.planner import ActionType, PlanStep

logger = logging.getLogger(__name__)


@dataclass
class Observation:
    """Structured observation of tool outcome and relevant system state."""

    step_id: str
    success: bool
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


class Observer:
    """Observes tool execution outputs and relevant filesystem/process states."""

    def observe(self, step: PlanStep, execution_result: ExecutionResult) -> Observation:
        """Observe results and system state following a step execution.

        Args:
            step: The PlanStep that was executed.
            execution_result: The result returned by Executor.

        Returns:
            Observation summarizing the immediate outcome.
        """
        if not execution_result.success:
            return Observation(
                step_id=step.id,
                success=False,
                summary=f"Step '{step.id}' execution failed: {execution_result.error or 'Unknown error'}",
                details={"execution_error": execution_result.error},
                error=execution_result.error,
            )

        details: Dict[str, Any] = {}

        # 1. File tool observation
        if step.action_type == ActionType.TOOL and step.tool_name in (
            "write_file",
            "move_file",
            "delete_file",
            "create_directory",
            "read_file",
            "list_files",
        ):
            details = self._observe_file_system(step, execution_result)

        # 2. Application / Browser observation
        elif step.action_type == ActionType.TOOL and step.tool_name in ("launch_application", "open_url"):
            details = {
                "launched": True,
                "tool_output": execution_result.output,
            }

        # 3. Vision observation
        elif step.action_type == ActionType.VISION:
            details = {
                "vision_tool": step.tool_name,
                "has_output": execution_result.output is not None,
                "output_preview": str(execution_result.output)[:100] if execution_result.output else None,
            }

        # 4. Audio observation
        elif step.action_type == ActionType.AUDIO:
            details = {
                "audio_tool": step.tool_name,
                "output": execution_result.output,
            }

        # Default tool output observation
        else:
            details = {
                "has_output": execution_result.output is not None,
                "output": execution_result.output,
            }

        summary = f"Step '{step.id}' ({step.tool_name or step.action_type.value}) executed successfully."
        return Observation(
            step_id=step.id,
            success=True,
            summary=summary,
            details=details,
        )

    def _observe_file_system(self, step: PlanStep, execution_result: ExecutionResult) -> Dict[str, Any]:
        """Inspect relevant file system paths after a file operation."""
        details: Dict[str, Any] = {"tool_output": execution_result.output}
        args = step.arguments

        tool = step.tool_name
        if tool == "write_file":
            path_str = args.get("path")
            if path_str:
                p = Path(path_str)
                exists = p.exists()
                size = p.stat().st_size if exists else 0
                details["file_exists"] = exists
                details["file_size_bytes"] = size

        elif tool == "move_file":
            src = args.get("source")
            dst = args.get("destination")
            if src and dst:
                p_src = Path(src)
                p_dst = Path(dst)
                details["source_exists"] = p_src.exists()
                details["destination_exists"] = p_dst.exists()

        elif tool == "delete_file":
            path_str = args.get("path")
            if path_str:
                p = Path(path_str)
                details["file_exists"] = p.exists()

        elif tool == "create_directory":
            path_str = args.get("path")
            if path_str:
                p = Path(path_str)
                details["directory_exists"] = p.exists()
                details["is_directory"] = p.is_dir() if p.exists() else False

        elif tool == "list_files":
            items = execution_result.output if isinstance(execution_result.output, (list, dict)) else []
            details["item_count"] = len(items) if isinstance(items, list) else len(items.get("items", []))

        return details
