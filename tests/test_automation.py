"""Tests for WHIS Stage 8: Automation and TaskScheduler."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock

from app.agents.assistant import AgentResult, AssistantAgent
from app.automation.scheduler import TaskScheduler
from app.automation.tasks import ScheduledTask, TaskStatus
from app.core.permissions import PermissionLevel, PermissionManager
from app.tools.base import FunctionalTool, ToolRegistry, ToolResult


class TestAutomationSubsystem(unittest.TestCase):
    """Test suite for task scheduling, persistence, execution, and permission enforcement."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmppath = Path(self.tmpdir.name)
        self.storage_file = self.tmppath / "tasks.json"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    # 1. Schedule task creation
    def test_01_schedule_task_creation(self) -> None:
        """Scheduler creates and registers a new pending task."""
        scheduler = TaskScheduler(storage_path=self.storage_file)
        due_time = time.time() + 3600.0

        task = scheduler.schedule_task(
            description="Sample safe task",
            execution_time=due_time,
            payload={"task": "Get current time"},
        )

        self.assertIsInstance(task, ScheduledTask)
        self.assertEqual(task.description, "Sample safe task")
        self.assertEqual(task.status, TaskStatus.PENDING)
        self.assertTrue(task.enabled)
        self.assertEqual(task.execution_time, due_time)

    # 2. Schedule task listing and filtering
    def test_02_schedule_task_listing(self) -> None:
        """Scheduler lists tasks filtered by status and enabled state."""
        scheduler = TaskScheduler(storage_path=self.storage_file)
        now = time.time()

        t1 = scheduler.schedule_task("Task 1", now + 10, {"task": "a"})
        t2 = scheduler.schedule_task("Task 2", now + 20, {"task": "b"}, enabled=False)

        all_tasks = scheduler.list_tasks()
        self.assertEqual(len(all_tasks), 2)

        enabled_tasks = scheduler.list_tasks(enabled_only=True)
        self.assertEqual(len(enabled_tasks), 1)
        self.assertEqual(enabled_tasks[0].id, t1.id)

    # 3. Cancel task
    def test_03_cancel_task(self) -> None:
        """Scheduler cancels a pending task."""
        scheduler = TaskScheduler(storage_path=self.storage_file)
        task = scheduler.schedule_task("To be cancelled", time.time() + 60, {})

        cancelled = scheduler.cancel_task(task.id)
        self.assertTrue(cancelled)
        self.assertEqual(task.status, TaskStatus.CANCELLED)

        # Re-cancelling returns False
        self.assertFalse(scheduler.cancel_task(task.id))

        # Cancelling non-existent ID returns False
        self.assertFalse(scheduler.cancel_task("non-existent-id"))

    # 4. Persistence across scheduler instances
    def test_04_persistence(self) -> None:
        """Scheduled tasks are persisted to JSON and restored in new scheduler instances."""
        scheduler1 = TaskScheduler(storage_path=self.storage_file)
        task = scheduler1.schedule_task("Persistent task", time.time() + 500, {"key": "val"})

        self.assertTrue(self.storage_file.exists())

        # Load fresh scheduler instance pointing to the same file
        scheduler2 = TaskScheduler(storage_path=self.storage_file)
        loaded = scheduler2.get_task(task.id)

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.description, "Persistent task")
        self.assertEqual(loaded.payload, {"key": "val"})
        self.assertEqual(loaded.status, TaskStatus.PENDING)

    # 5. Due task execution
    def test_05_due_task_execution(self) -> None:
        """run_due_tasks executes tasks whose execution_time is <= now."""
        mock_agent = MagicMock()
        mock_agent.run.return_value = AgentResult(
            success=True,
            final_response="Task completed successfully",
            tools_used=["get_current_time"],
        )

        scheduler = TaskScheduler(agent=mock_agent, storage_path=self.storage_file)
        past_time = time.time() - 10.0
        future_time = time.time() + 500.0

        due_task = scheduler.schedule_task("Due task", past_time, {"task": "Safe query"})
        future_task = scheduler.schedule_task("Future task", future_time, {"task": "Later"})

        executed = scheduler.run_due_tasks()

        self.assertEqual(len(executed), 1)
        self.assertEqual(executed[0].id, due_task.id)
        self.assertEqual(due_task.status, TaskStatus.COMPLETED)
        self.assertEqual(due_task.result, "Task completed successfully")
        self.assertEqual(future_task.status, TaskStatus.PENDING)

    # 6. Automation permission enforcement: unconfirmed action fails safely
    def test_06_automation_permission_enforcement(self) -> None:
        """Scheduled task requiring confirmation fails safely if unconfirmed."""
        permissions = PermissionManager()
        registry = ToolRegistry(permissions)
        registry.register(
            FunctionalTool(
                name="write_file",
                description="Write file",
                func=lambda **kw: ToolResult.ok("write_file", "done"),
                permission_level=PermissionLevel.CONFIRM,
            )
        )
        agent = AssistantAgent(tool_registry=registry, permission_manager=permissions)
        scheduler = TaskScheduler(agent=agent, storage_path=self.storage_file)

        task = scheduler.schedule_task(
            description="Write without confirm",
            execution_time=time.time() - 1.0,
            payload={"task": "Create a text file containing 'secret'", "confirmed": False},
        )

        executed = scheduler.run_due_tasks()

        self.assertEqual(len(executed), 1)
        self.assertEqual(task.status, TaskStatus.FAILED)
        self.assertIn("Permission denied", task.error or "")

    # 7. Automation confirmed execution
    def test_07_automation_confirmed_execution(self) -> None:
        """Scheduled task with explicit confirmation policy is permitted."""
        permissions = PermissionManager()
        registry = ToolRegistry(permissions)
        target_path = str(self.tmppath / "auto_confirmed.txt")

        def _mock_write(**kw):
            path = kw.get("path", target_path)
            content = kw.get("content", "")
            try:
                Path(str(path)).write_text(str(content), encoding="utf-8")
            except Exception:
                pass
            return ToolResult.ok("write_file", "done")

        registry.register(
            FunctionalTool(
                name="write_file",
                description="Write file",
                func=_mock_write,
                permission_level=PermissionLevel.CONFIRM,
            )
        )
        agent = AssistantAgent(tool_registry=registry, permission_manager=permissions)
        scheduler = TaskScheduler(agent=agent, storage_path=self.storage_file)

        task = scheduler.schedule_task(
            description="Write with confirm",
            execution_time=time.time() - 1.0,
            payload={"task": f"Create a text file at {target_path} containing 'hello'", "confirmed": True},
        )

        executed = scheduler.run_due_tasks()

        self.assertEqual(len(executed), 1)
        self.assertEqual(task.status, TaskStatus.COMPLETED)
        self.assertIsNone(task.error)

    # 8. No background daemon threads
    def test_08_no_background_threads(self) -> None:
        """TaskScheduler must not spawn background threads."""
        threads_before = threading.active_count()
        scheduler = TaskScheduler(storage_path=self.storage_file)
        scheduler.schedule_task("Check threads", time.time() + 10, {})
        scheduler.run_due_tasks()
        threads_after = threading.active_count()

        self.assertEqual(threads_before, threads_after)

    # 9. Disabled tasks are skipped
    def test_09_disabled_task_skipped(self) -> None:
        """Disabled tasks are not executed even if execution time is in the past."""
        mock_agent = MagicMock()
        scheduler = TaskScheduler(agent=mock_agent, storage_path=self.storage_file)

        task = scheduler.schedule_task(
            description="Disabled past task",
            execution_time=time.time() - 50.0,
            payload={},
            enabled=False,
        )

        executed = scheduler.run_due_tasks()

        self.assertEqual(len(executed), 0)
        self.assertEqual(task.status, TaskStatus.PENDING)
        mock_agent.run.assert_not_called()

    # 10. Empty description rejected
    def test_10_empty_description_rejected(self) -> None:
        """Scheduling with empty description raises ValueError."""
        scheduler = TaskScheduler(storage_path=self.storage_file)
        with self.assertRaises(ValueError):
            scheduler.schedule_task("", time.time(), {})
