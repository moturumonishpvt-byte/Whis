"""Planner component for WHIS agent task decomposition.

Converts high-level user tasks into bounded, structured execution plans.
Supports deterministic parsing for common tool tasks and model-assisted
planning via InferenceEngine or ModelRouter when available.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import re
import time
from typing import Any, Dict, List, Optional

from app.ai.router import ModelRouter

logger = logging.getLogger(__name__)

DEFAULT_MAX_PLAN_STEPS = 8


class ActionType(str, Enum):
    """Categorization of agent plan actions."""

    TOOL = "tool"
    VISION = "vision"
    AUDIO = "audio"
    RESPOND = "respond"


@dataclass
class PlanStep:
    """A single discrete step within an agent execution plan."""

    id: str
    description: str
    action_type: ActionType
    tool_name: Optional[str] = None
    arguments: Dict[str, Any] = field(default_factory=dict)
    expected_result: str = ""
    status: str = "PENDING"  # PENDING, RUNNING, COMPLETED, FAILED, RETRIED, CANCELLED
    result: Any = None
    error: Optional[str] = None
    retries: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "description": self.description,
            "action_type": self.action_type.value,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "expected_result": self.expected_result,
            "status": self.status,
            "error": self.error,
            "retries": self.retries,
        }


@dataclass
class Plan:
    """A complete structured execution plan for an agent task."""

    task: str
    steps: List[PlanStep] = field(default_factory=list)
    max_steps: int = DEFAULT_MAX_PLAN_STEPS
    created_at: float = field(default_factory=time.time)
    context: Optional[str] = None

    def __post_init__(self) -> None:
        if len(self.steps) > self.max_steps:
            self.steps = self.steps[: self.max_steps]


class PlanningError(Exception):
    """Raised when plan generation fails or exceeds safety constraints."""


class Planner:
    """Generates structured, bounded execution plans for incoming tasks."""

    def __init__(
        self,
        inference_engine: Optional[Any] = None,
        memory_manager: Optional[Any] = None,
        max_steps: int = DEFAULT_MAX_PLAN_STEPS,
        model_router: Optional[ModelRouter] = None,
        use_server: bool = False,
    ) -> None:
        self.inference_engine = inference_engine
        self.memory_manager = memory_manager
        self.model_router = model_router
        self.use_server = use_server
        self.max_steps = max(1, min(max_steps, 15))

    def create_plan(
        self,
        task: str,
        context: Optional[str] = None,
        use_server: Optional[bool] = None,
    ) -> Plan:
        """Create a bounded execution plan for the given task.

        Args:
            task: Natural-language user prompt or instruction.
            context: Optional contextual information.
            use_server: Optional override for persistent server mode during model planning.

        Returns:
            Plan containing structured steps.

        Raises:
            ValueError: If task is empty.
            PlanningError: If planning fails or exceeds boundaries.
        """
        if not task or not task.strip():
            raise ValueError("Task cannot be empty.")

        task_clean = task.strip()
        active_use_server = self.use_server if use_server is None else use_server

        # Step 1: Memory recall for relevant contextual hints
        recalled_context: List[str] = []
        if self.memory_manager is not None:
            try:
                memories = self.memory_manager.recall(task_clean, top_k=2)
                for m in memories:
                    if hasattr(m, "record") and m.record.content:
                        recalled_context.append(m.record.content)
            except Exception as exc:
                logger.debug("Memory recall skipped during planning: %s", exc)

        full_context = context or ""
        if recalled_context:
            memory_block = "Relevant memories:\n" + "\n".join(f"- {c}" for c in recalled_context)
            full_context = f"{full_context}\n{memory_block}".strip()

        # Step 2: Try deterministic / rule-based planning for common system and file tasks
        steps = self._plan_deterministic(task_clean)
        if not steps and (self.model_router is not None or self.inference_engine is not None):
            steps = self._plan_with_model(task_clean, full_context, use_server=active_use_server)

        # Fallback to direct conversational response step if no tool needed
        if not steps:
            steps = [
                PlanStep(
                    id="step_1",
                    description=f"Respond to task: {task_clean}",
                    action_type=ActionType.RESPOND,
                    arguments={"prompt": task_clean},
                    expected_result="Helpful response returned to the user.",
                )
            ]

        # Enforce maximum steps constraint
        if len(steps) > self.max_steps:
            steps = steps[: self.max_steps]

        return Plan(
            task=task_clean,
            steps=steps,
            max_steps=self.max_steps,
            context=full_context if full_context else None,
        )

    def _plan_deterministic(self, task: str) -> List[PlanStep]:
        """Parse common productivity, file, vision, and system intents into PlanSteps."""
        lower = task.lower().strip()
        steps: List[PlanStep] = []

        # 1. Create / write file
        if "file" in lower and ("create" in lower or "write" in lower or "make" in lower):
            path = "temp_output.txt"
            content = "Hello WHIS"

            # Check explicit path e.g. at 'path/to/file.txt' or into 'path'
            path_match = re.search(
                r"(?:at|named|into|path)\s+['\"]?([a-zA-Z0-9_\-\\\/\.:]+\.[a-zA-Z0-9_]+)['\"]?",
                task,
                re.IGNORECASE,
            )
            if path_match:
                path = path_match.group(1)

            # Check content
            content_match = re.search(
                r"(?:containing|with content|with text|content)\s+['\"]([^'\"]+)['\"]",
                task,
                re.IGNORECASE,
            )
            if content_match:
                content = content_match.group(1)
            else:
                no_quote_content = re.search(
                    r"(?:containing|with content|with text)\s+([^.]+)",
                    task,
                    re.IGNORECASE,
                )
                if no_quote_content:
                    c = no_quote_content.group(1).strip()
                    c = re.split(r"\s+and\s+verify", c, flags=re.IGNORECASE)[0].strip()
                    if c:
                        content = c

            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"Write content to file '{path}'",
                    action_type=ActionType.TOOL,
                    tool_name="write_file",
                    arguments={"path": path, "content": content},
                    expected_result=f"File '{path}' is created with specified content.",
                )
            )
            return steps

        # 2. List files / find files
        # Matches "Find files in a directory and report them." or "List files in C:/temp"
        if "find files" in lower or "list files" in lower or ("list" in lower and "directory" in lower) or ("find" in lower and "directory" in lower):
            directory = "."
            dir_match = re.search(r"(?:in|at|under|directory)\s+([a-zA-Z0-9_\-\\\/\.:]+)", task, re.IGNORECASE)
            if dir_match:
                raw_d = dir_match.group(1).rstrip(".,;")
                if raw_d and raw_d.lower() not in ("a", "the", "and", "directory"):
                    directory = raw_d

            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"List files in directory '{directory}'",
                    action_type=ActionType.TOOL,
                    tool_name="list_files",
                    arguments={"path": directory},
                    expected_result="List of directory files and folders returned.",
                )
            )
            return steps

        # 3. Read file
        if "read file" in lower or "read the file" in lower:
            path_match = re.search(r"(?:read\s+file|read\s+the\s+file|read)\s+['\"]?([^\s'\"]+)['\"]?", task, re.IGNORECASE)
            path = path_match.group(1).rstrip(".,;") if path_match else "input.txt"
            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"Read contents of file '{path}'",
                    action_type=ActionType.TOOL,
                    tool_name="read_file",
                    arguments={"path": path},
                    expected_result=f"Contents of file '{path}' returned.",
                )
            )
            return steps

        # 4. Move / rename file
        if "move file" in lower or "rename file" in lower:
            # Look for src and dst
            parts = re.findall(r"['\"]?([a-zA-Z0-9_\-\\\/\.]+\.[a-zA-Z0-9]+)['\"]?", task)
            src = parts[0] if len(parts) > 0 else "src.txt"
            dst = parts[1] if len(parts) > 1 else "dst.txt"
            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"Move file from '{src}' to '{dst}'",
                    action_type=ActionType.TOOL,
                    tool_name="move_file",
                    arguments={"source": src, "destination": dst},
                    expected_result=f"File successfully moved to '{dst}'.",
                )
            )
            return steps

        # 5. Delete file
        if "delete file" in lower or "remove file" in lower:
            parts = re.findall(r"['\"]?([a-zA-Z0-9_\-\\\/\.]+\.[a-zA-Z0-9]+)['\"]?", task)
            path = parts[0] if parts else "to_delete.txt"
            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"Delete file '{path}'",
                    action_type=ActionType.TOOL,
                    tool_name="delete_file",
                    arguments={"path": path},
                    expected_result=f"File '{path}' is deleted.",
                )
            )
            return steps

        # 6. Create directory
        if "create directory" in lower or "make directory" in lower or "mkdir" in lower:
            dir_match = re.search(r"(?:directory|folder|mkdir)\s+['\"]?([^\s'\"]+)['\"]?", task, re.IGNORECASE)
            path = dir_match.group(1).rstrip(".,;") if dir_match else "new_folder"
            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"Create directory '{path}'",
                    action_type=ActionType.TOOL,
                    tool_name="create_directory",
                    arguments={"path": path},
                    expected_result=f"Directory '{path}' is created.",
                )
            )
            return steps

        # 7. System info & time
        if "system info" in lower or "system information" in lower or "os info" in lower:
            steps.append(
                PlanStep(
                    id="step_1",
                    description="Get system hardware and OS information",
                    action_type=ActionType.TOOL,
                    tool_name="get_system_info",
                    arguments={},
                    expected_result="System specifications and platform details returned.",
                )
            )
            return steps

        if "current time" in lower or "what time" in lower or "get time" in lower:
            steps.append(
                PlanStep(
                    id="step_1",
                    description="Get current local time",
                    action_type=ActionType.TOOL,
                    tool_name="get_current_time",
                    arguments={},
                    expected_result="Current system timestamp returned.",
                )
            )
            return steps

        # 8. Vision tasks (Screenshot, OCR, Understand Image)
        if "screenshot" in lower or "capture screen" in lower:
            steps.append(
                PlanStep(
                    id="step_1",
                    description="Capture desktop screenshot",
                    action_type=ActionType.VISION,
                    tool_name="screenshot",
                    arguments={},
                    expected_result="Desktop screenshot captured and saved.",
                )
            )
            return steps

        if "ocr" in lower or "extract text from image" in lower:
            img_match = re.search(r"(?:image|file|from)\s+['\"]?([^\s'\"]+\.(?:png|bmp|jpg|jpeg))['\"]?", task, re.IGNORECASE)
            img_path = img_match.group(1) if img_match else "image.png"
            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"Extract text from image '{img_path}' using OCR",
                    action_type=ActionType.VISION,
                    tool_name="ocr",
                    arguments={"image_path": img_path},
                    expected_result="Text extracted from image.",
                )
            )
            return steps

        if "describe image" in lower or "what is in image" in lower or "understand image" in lower:
            img_match = re.search(r"(?:image|file|picture)\s+['\"]?([^\s'\"]+\.(?:png|bmp|jpg|jpeg))['\"]?", task, re.IGNORECASE)
            img_path = img_match.group(1) if img_match else "image.png"
            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"Understand image '{img_path}'",
                    action_type=ActionType.VISION,
                    tool_name="understand_image",
                    arguments={"image_path": img_path, "prompt": task},
                    expected_result="Image description and understanding returned.",
                )
            )
            return steps

        # 9. Audio tasks (TTS speak)
        if lower.startswith("speak ") or lower.startswith("say "):
            text = task[6:].strip().strip("'\"") if lower.startswith("speak ") else task[4:].strip().strip("'\"")
            steps.append(
                PlanStep(
                    id="step_1",
                    description=f"Speak text aloud via TTS: '{text}'",
                    action_type=ActionType.AUDIO,
                    tool_name="speak",
                    arguments={"text": text},
                    expected_result="Text synthesized and spoken aloud.",
                )
            )
            return steps

        return steps

    def _plan_with_model(
        self,
        task: str,
        context: str,
        use_server: bool = False,
    ) -> List[PlanStep]:
        """Fallback to InferenceEngine for open-ended tasks if available."""
        try:
            prompt = (
                f"Task: {task}\n"
                f"{context}\n"
                "Provide a single concise action to take."
            )
            if self.model_router is not None:
                resp = self.model_router.ask_agent(
                    prompt,
                    capability="reasoning",
                    use_server=use_server,
                )
            else:
                resp = self.inference_engine.ask(
                    prompt,
                    capability="reasoning",
                    use_server=use_server,
                )
            if resp and getattr(resp, "text", None):
                return [
                    PlanStep(
                        id="step_1",
                        description=f"Perform task: {task}",
                        action_type=ActionType.RESPOND,
                        arguments={"prompt": task, "model_response": resp.text},
                        expected_result="Task resolved by model.",
                    )
                ]
        except Exception as exc:
            logger.warning("Model planning failed: %s", exc)
        return []
