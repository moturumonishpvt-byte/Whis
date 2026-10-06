"""Scheduler for managing and executing persistent local automation tasks."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Union

from app.agents.assistant import AgentResult, AssistantAgent
from app.automation.tasks import ScheduledTask, TaskStatus

logger = logging.getLogger(__name__)

DEFAULT_STORAGE_FILE = "data/automation_tasks.json"


class TaskScheduler:
    """Manages scheduled automation tasks with local file persistence.

    Does NOT run background daemon threads; execution is explicitly triggered
    via run_due_tasks(). Enforces strict permission boundaries on all executions.
    """

    def __init__(
        self,
        agent: Optional[AssistantAgent] = None,
        storage_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.agent: AssistantAgent = agent if agent is not None else AssistantAgent()
        self.storage_path: Path = Path(storage_path) if storage_path is not None else Path(DEFAULT_STORAGE_FILE)
        self._tasks: Dict[str, ScheduledTask] = {}
        self._load()

    def _load(self) -> None:
        """Load tasks from JSON storage if present."""
        if not self.storage_path.exists():
            return
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    t = ScheduledTask.from_dict(item)
                    self._tasks[t.id] = t
            logger.debug("Loaded %d scheduled tasks from %s", len(self._tasks), self.storage_path)
        except Exception as exc:
            logger.warning("Failed to load tasks from '%s': %s", self.storage_path, exc)

    def _save(self) -> None:
        """Persist current task state to JSON storage."""
        try:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            task_list = [t.to_dict() for t in self._tasks.values()]
            with open(self.storage_path, "w", encoding="utf-8") as f:
                json.dump(task_list, f, indent=2)
        except Exception as exc:
            logger.error("Failed to persist scheduled tasks to '%s': %s", self.storage_path, exc)

    def schedule_task(
        self,
        description: str,
        execution_time: float,
        payload: Dict[str, Any],
        enabled: bool = True,
    ) -> ScheduledTask:
        """Schedule a new automation task for future execution.

        Args:
            description: Summary of the scheduled operation.
            execution_time: Unix timestamp when the task is due.
            payload: Parameters containing e.g. {"task": "...", "confirmed": False}.
            enabled: Whether the task is initially active.

        Returns:
            The created ScheduledTask.
        """
        if not description or not description.strip():
            raise ValueError("Task description cannot be empty.")
        if execution_time < 0:
            raise ValueError("Execution time must be non-negative.")

        task = ScheduledTask(
            description=description.strip(),
            execution_time=float(execution_time),
            payload=payload or {},
            enabled=enabled,
            status=TaskStatus.PENDING,
        )
        self._tasks[task.id] = task
        self._save()
        logger.info("Scheduled task '%s' (id=%s, due=%s)", task.description, task.id, task.execution_time)
        return task

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a pending scheduled task.

        Returns:
            True if task was found and cancelled, False otherwise.
        """
        task = self._tasks.get(task_id)
        if task is None:
            return False
        if task.status in (TaskStatus.COMPLETED, TaskStatus.CANCELLED):
            return False

        task.status = TaskStatus.CANCELLED
        self._save()
        logger.info("Cancelled task id=%s", task_id)
        return True

    def get_task(self, task_id: str) -> Optional[ScheduledTask]:
        """Look up a scheduled task by ID."""
        return self._tasks.get(task_id)

    def list_tasks(
        self,
        status: Optional[Union[str, TaskStatus]] = None,
        enabled_only: bool = False,
    ) -> List[ScheduledTask]:
        """List tasks matching optional filters."""
        status_filter = (
            TaskStatus(status) if isinstance(status, str) else status
        )
        results: List[ScheduledTask] = []
        for t in self._tasks.values():
            if enabled_only and not t.enabled:
                continue
            if status_filter is not None and t.status != status_filter:
                continue
            results.append(t)

        return sorted(results, key=lambda x: x.execution_time)

    def run_due_tasks(self, now: Optional[float] = None) -> List[ScheduledTask]:
        """Execute all due tasks up to timestamp `now`.

        Tasks are executed using the AssistantAgent and must obey the exact
        same permission boundaries as interactive agent tasks.

        Args:
            now: Current timestamp; defaults to time.time().

        Returns:
            List of tasks that were executed in this invocation.
        """
        current_time = now if now is not None else time.time()
        due_tasks = [t for t in self._tasks.values() if t.is_due(current_time)]

        executed: List[ScheduledTask] = []
        for task in due_tasks:
            logger.info("Executing due scheduled task: %s (id=%s)", task.description, task.id)
            task.status = TaskStatus.RUNNING

            task_str = task.payload.get("task", task.description)
            confirmed = bool(task.payload.get("confirmed", False))

            try:
                result: AgentResult = self.agent.run(task_str, confirmed=confirmed)

                if result.requires_confirmation:
                    task.status = TaskStatus.FAILED
                    task.error = f"Permission denied: Confirmation required for action ({result.confirmation_reason})"
                    task.result = None
                elif result.success:
                    task.status = TaskStatus.COMPLETED
                    task.result = result.final_response
                    task.error = None
                else:
                    task.status = TaskStatus.FAILED
                    task.error = "; ".join(result.errors) if result.errors else "Task failed"
                    task.result = result.final_response

            except Exception as exc:
                logger.error("Unhandled error running task id=%s: %s", task.id, exc)
                task.status = TaskStatus.FAILED
                task.error = str(exc)

            executed.append(task)

        if executed:
            self._save()

        return executed
