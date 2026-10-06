"""Verifier component for WHIS agent step validation.

Verifies whether the expected result of a step actually occurred on the system.
Supports a single bounded correction/retry when safe. Never retries indefinitely.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from app.agents.executor import ExecutionResult
from app.agents.observer import Observation
from app.agents.planner import ActionType, PlanStep

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES = 1


@dataclass
class VerificationResult:
    """Outcome of verifying step execution against expected state."""

    verified: bool
    step_id: str
    reason: str
    retry_recommended: bool = False
    suggested_correction: Optional[Dict[str, Any]] = None


class Verifier:
    """Verifies that the expected outcome of a step actually occurred."""

    def __init__(self, max_retries_per_step: int = DEFAULT_MAX_RETRIES) -> None:
        self.max_retries = max(0, min(max_retries_per_step, 2))

    def verify(
        self,
        step: PlanStep,
        execution: ExecutionResult,
        observation: Observation,
    ) -> VerificationResult:
        """Verify whether the step outcome matches expectation.

        Args:
            step: PlanStep that was executed.
            execution: Outcome from Executor.
            observation: State observation from Observer.

        Returns:
            VerificationResult detailing verification status and retry advice.
        """
        # 1. Immediate failure if execution itself failed or required confirmation
        if not execution.success:
            can_retry = step.retries < self.max_retries and not execution.requires_confirmation
            return VerificationResult(
                verified=False,
                step_id=step.id,
                reason=f"Execution error: {execution.error or 'Failed execution'}",
                retry_recommended=can_retry,
            )

        # 2. File tool verification
        if step.action_type == ActionType.TOOL:
            return self._verify_tool(step, execution, observation)

        # 3. Vision tool verification
        elif step.action_type == ActionType.VISION:
            return self._verify_vision(step, execution, observation)

        # 4. Audio tool verification
        elif step.action_type == ActionType.AUDIO:
            return VerificationResult(
                verified=True,
                step_id=step.id,
                reason="Audio operation completed successfully.",
            )

        # 5. Direct response
        return VerificationResult(
            verified=True,
            step_id=step.id,
            reason="Response generated successfully.",
        )

    def _verify_tool(
        self,
        step: PlanStep,
        execution: ExecutionResult,
        observation: Observation,
    ) -> VerificationResult:
        """Verify tool action state changes."""
        tool = step.tool_name
        args = step.arguments
        obs_details = observation.details

        # A. write_file: verify file exists on disk
        if tool == "write_file":
            path_str = args.get("path")
            if not path_str:
                return VerificationResult(
                    verified=False,
                    step_id=step.id,
                    reason="write_file missing target path.",
                )
            p = Path(path_str)
            exists = p.exists() if "file_exists" not in obs_details else obs_details["file_exists"]
            if not exists:
                can_retry = step.retries < self.max_retries
                return VerificationResult(
                    verified=False,
                    step_id=step.id,
                    reason=f"Target file '{path_str}' was not found on disk after write_file.",
                    retry_recommended=can_retry,
                )
            return VerificationResult(
                verified=True,
                step_id=step.id,
                reason=f"File '{path_str}' verified to exist on disk.",
            )

        # B. move_file: verify source does not exist and destination exists
        elif tool == "move_file":
            src = args.get("source")
            dst = args.get("destination")
            if src and dst:
                p_src = Path(src)
                p_dst = Path(dst)
                src_exists = p_src.exists() if "source_exists" not in obs_details else obs_details["source_exists"]
                dst_exists = p_dst.exists() if "destination_exists" not in obs_details else obs_details["destination_exists"]
                if src_exists:
                    return VerificationResult(
                        verified=False,
                        step_id=step.id,
                        reason=f"Source file '{src}' still exists after move_file.",
                        retry_recommended=step.retries < self.max_retries,
                    )
                if not dst_exists:
                    return VerificationResult(
                        verified=False,
                        step_id=step.id,
                        reason=f"Destination file '{dst}' does not exist after move_file.",
                        retry_recommended=step.retries < self.max_retries,
                    )
                return VerificationResult(
                    verified=True,
                    step_id=step.id,
                    reason=f"Move verified: source '{src}' absent and destination '{dst}' present.",
                )

        # C. delete_file: verify file does not exist
        elif tool == "delete_file":
            path_str = args.get("path")
            if path_str:
                p = Path(path_str)
                exists = p.exists() if "file_exists" not in obs_details else obs_details["file_exists"]
                if exists:
                    return VerificationResult(
                        verified=False,
                        step_id=step.id,
                        reason=f"File '{path_str}' still exists after delete_file.",
                        retry_recommended=step.retries < self.max_retries,
                    )
                return VerificationResult(
                    verified=True,
                    step_id=step.id,
                    reason=f"Deletion verified: file '{path_str}' no longer exists.",
                )

        # D. create_directory: verify directory exists
        elif tool == "create_directory":
            path_str = args.get("path")
            if path_str:
                p = Path(path_str)
                exists = p.is_dir() if "directory_exists" not in obs_details else (obs_details["directory_exists"] and obs_details.get("is_directory", True))
                if not exists:
                    return VerificationResult(
                        verified=False,
                        step_id=step.id,
                        reason=f"Directory '{path_str}' does not exist after create_directory.",
                        retry_recommended=step.retries < self.max_retries,
                    )
                return VerificationResult(
                    verified=True,
                    step_id=step.id,
                    reason=f"Directory '{path_str}' verified to exist.",
                )

        # E. read_file & list_files: verify non-null output
        elif tool in ("read_file", "list_files", "get_system_info", "get_current_time", "get_running_applications"):
            if execution.output is None:
                return VerificationResult(
                    verified=False,
                    step_id=step.id,
                    reason=f"Tool '{tool}' returned empty or missing output.",
                    retry_recommended=step.retries < self.max_retries,
                )
            return VerificationResult(
                verified=True,
                step_id=step.id,
                reason=f"Tool '{tool}' output verified.",
            )

        # F. launch_application & open_url: execution success is sufficient
        elif tool in ("launch_application", "open_url", "execute_command"):
            return VerificationResult(
                verified=True,
                step_id=step.id,
                reason=f"Tool '{tool}' execution succeeded.",
            )

        return VerificationResult(
            verified=True,
            step_id=step.id,
            reason="Step outcome verified.",
        )

    def _verify_vision(
        self,
        step: PlanStep,
        execution: ExecutionResult,
        observation: Observation,
    ) -> VerificationResult:
        """Verify vision action results."""
        tool = step.tool_name
        if tool == "screenshot":
            out_path = execution.output
            if not out_path or not Path(out_path).exists():
                return VerificationResult(
                    verified=False,
                    step_id=step.id,
                    reason="Screenshot image file not found on disk.",
                    retry_recommended=step.retries < self.max_retries,
                )
            return VerificationResult(
                verified=True,
                step_id=step.id,
                reason=f"Screenshot file verified at '{out_path}'.",
            )
        elif tool in ("understand_image", "ocr"):
            if not execution.output or not str(execution.output).strip():
                return VerificationResult(
                    verified=False,
                    step_id=step.id,
                    reason=f"Vision operation '{tool}' returned empty text.",
                    retry_recommended=step.retries < self.max_retries,
                )
            return VerificationResult(
                verified=True,
                step_id=step.id,
                reason=f"Vision operation '{tool}' text output verified.",
            )

        return VerificationResult(
            verified=True,
            step_id=step.id,
            reason="Vision step verified.",
        )
