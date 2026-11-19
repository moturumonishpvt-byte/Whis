"""Unit and integration tests for Prompt 3: Autonomous Software Engineering Engine."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.engineering.browser import BrowserAutomationEngine
from app.engineering.engine import AutonomousEngineeringEngine
from app.engineering.intelligence import ProjectIntelligenceEngine
from app.engineering.persistence import TaskPersistenceStore, TaskState
from app.engineering.planner import EngineeringPlanner


class TestProjectIntelligence(unittest.TestCase):
    """Test repository detection, structure analysis, and semantic search."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="whis_intel_")
        self.workspace = Path(self.tmp_dir).resolve()
        # Create dummy python files
        (self.workspace / "app.py").write_text("def run():\n    '''Entry doc.'''\n    return 42\n", encoding="utf-8")
        (self.workspace / "requirements.txt").write_text("fastapi\n", encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_detect_project_profile(self) -> None:
        engine = ProjectIntelligenceEngine(workspace_root=self.workspace)
        prof = engine.detect_project_profile()
        self.assertIn("Python", prof["languages"])
        self.assertIn("pip (requirements.txt)", prof["build_systems"])
        self.assertIn("app.py", prof["entry_points"])

    def test_scan_and_index(self) -> None:
        engine = ProjectIntelligenceEngine(workspace_root=self.workspace)
        res = engine.scan_and_index(incremental=False)
        self.assertEqual(res["total_files_in_index"], 2)
        summary = engine.get_file_summary("app.py")
        self.assertIsNotNone(summary)
        self.assertEqual(len(summary["definitions"]), 1)
        self.assertEqual(summary["definitions"][0]["name"], "run")

    def test_semantic_search(self) -> None:
        engine = ProjectIntelligenceEngine(workspace_root=self.workspace)
        engine.scan_and_index()
        results = engine.semantic_search("run application entry")
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["file"], "app.py")


class TestTaskPersistence(unittest.TestCase):
    """Test SQLite task, state, and event persistence."""

    def setUp(self) -> None:
        self.tmp_db = tempfile.mktemp(prefix="whis_task_db_", suffix=".db")
        self.store = TaskPersistenceStore(db_path=self.tmp_db)

    def tearDown(self) -> None:
        if os.path.exists(self.tmp_db):
            os.remove(self.tmp_db)

    def test_task_lifecycle(self) -> None:
        task_id = "task_100"
        self.store.create_task(task_id, "Fix bug", "/tmp/ws")
        t = self.store.get_task(task_id)
        self.assertEqual(t["state"], TaskState.CREATED.value)

        self.store.update_task_state(task_id, TaskState.EXECUTING, checkpoint_ref="ckpt_1")
        t = self.store.get_task(task_id)
        self.assertEqual(t["state"], TaskState.EXECUTING.value)
        self.assertEqual(t["checkpoint_ref"], "ckpt_1")

        self.store.record_event(task_id, "TOOL_CALL", tool_name="edit_file", status="OK")
        events = self.store.list_task_events(task_id)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["tool_name"], "edit_file")


class TestBrowserAutomation(unittest.TestCase):
    """Test browser detection and visual inspection interface."""

    def test_browser_detection(self) -> None:
        engine = BrowserAutomationEngine()
        # On this Windows machine, Chrome and Edge exist in standard paths
        self.assertTrue(engine.is_available())


class TestAutonomousEngineWorkflow(unittest.TestCase):
    """Test end-to-end autonomous engineering loop on isolated temporary project."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="whis_e2e_")
        self.workspace = Path(self.tmp_dir).resolve()
        # Seed simple project with a test
        (self.workspace / "math_utils.py").write_text("def multiply(a, b):\n    return a * b\n", encoding="utf-8")
        (self.workspace / "tests").mkdir()
        (self.workspace / "tests" / "test_math.py").write_text(
            "import unittest\nfrom math_utils import multiply\n"
            "class TestMath(unittest.TestCase):\n"
            "    def test_multiply(self):\n"
            "        self.assertEqual(multiply(2, 3), 6)\n"
            "if __name__ == '__main__':\n    unittest.main()\n",
            encoding="utf-8",
        )
        self.db_path = str(self.workspace / "tasks.db")
        self.store = TaskPersistenceStore(db_path=self.db_path)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_autonomous_run_success(self) -> None:
        mock_router = MagicMock()
        mock_router.route.return_value = MagicMock(success=True, text="Verified successfully.")

        engine = AutonomousEngineeringEngine(
            workspace_root=self.workspace,
            model_router=mock_router,
            store=self.store,
        )

        res = engine.run_task(
            task_id="task_auto_1",
            objective="Inspect repository and run automated tests",
            confirmed=True,
        )

        self.assertTrue(res["success"])
        self.assertEqual(res["state"], TaskState.COMPLETED.value)
        self.assertGreater(res["subtasks_executed"], 0)

        # Verify task persistence in database
        saved = self.store.get_task("task_auto_1")
        self.assertIsNotNone(saved)
        self.assertEqual(saved["state"], TaskState.COMPLETED.value)


if __name__ == "__main__":
    unittest.main()
