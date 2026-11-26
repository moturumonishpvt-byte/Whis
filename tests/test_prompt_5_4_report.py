import unittest
import tempfile
import shutil
import json
import urllib.request
from pathlib import Path

from app.api.server import WHISApiServer
from app.engineering.persistence import TaskPersistenceStore, TaskState
from app.engineering.planner import EngineeringPlan, EngineeringSubtask, TaskIntent
from app.engineering.engine import AutonomousEngineeringEngine


class TestPrompt54FinalReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.db_path = str(Path(cls.temp_dir) / "tasks.db")
        cls.store = TaskPersistenceStore(cls.db_path)
        cls.server = WHISApiServer(host="127.0.0.1", port=7997, store=cls.store)
        cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_01_completed_task_persists_final_result_and_report(self):
        """1. Verify completed tasks persist their full structured engineering report."""
        task_id = "test-report-001"
        self.store.create_task(task_id, "Implement feature with test", self.temp_dir)

        report = {
            "task_id": task_id,
            "objective": "Implement feature with test",
            "intent": TaskIntent.IMPLEMENTATION.value,
            "success": True,
            "state": TaskState.COMPLETED.value,
            "subtasks_executed": 2,
            "subtasks": [
                {"id": "st-1", "title": "Create feature", "status": "COMPLETED", "specialist": "backend_developer"},
                {"id": "st-2", "title": "Run tests", "status": "COMPLETED", "specialist": "testing_qa"},
            ],
            "files_created": ["feature.py", "test_feature.py"],
            "test_results": [{"subtask": "Run tests", "returncode": 0, "output": "Ran 1 test. OK"}],
            "specialist_outputs": [
                {"domain": "backend_developer", "title": "Backend Specialist", "output": "Created feature.py"}
            ],
            "summary_md": "# Engineering Report\n\n- Created feature.py\n- All tests passed.",
            "errors": [],
            "elapsed_seconds": 12.5,
            "workspace": self.temp_dir,
        }

        self.store.update_task_state(
            task_id,
            TaskState.COMPLETED,
            report_dict=report,
        )

        task = self.store.get_task(task_id)
        self.assertIsNotNone(task)
        self.assertEqual(task["state"], "Completed")
        self.assertIn("report", task)
        self.assertIn("summary_md", task["report"])
        self.assertEqual(task["report"]["files_created"], ["feature.py", "test_feature.py"])

    def test_02_api_returns_final_result_in_task_detail(self):
        """2. Verify GET /api/tasks/{id} returns the full final report and summary_md."""
        task_id = "test-report-002"
        self.store.create_task(task_id, "Analysis Task", self.temp_dir)
        report = {
            "task_id": task_id,
            "objective": "Analysis Task",
            "intent": TaskIntent.ANALYSIS_ONLY.value,
            "success": True,
            "state": TaskState.COMPLETED.value,
            "subtasks_executed": 1,
            "subtasks": [{"id": "st-1", "title": "Inspect codebase", "status": "COMPLETED", "specialist": "software_architect"}],
            "files_created": [],
            "test_results": [],
            "specialist_outputs": [
                {"domain": "software_architect", "title": "Software Architect", "output": "Architecture is clean and modular."}
            ],
            "summary_md": "# Architecture Analysis\n\nThe repository has 12 modules.",
            "errors": [],
            "elapsed_seconds": 3.2,
            "workspace": self.temp_dir,
        }
        self.store.update_task_state(task_id, TaskState.COMPLETED, report_dict=report)

        url = f"{self.server.base_url}/api/tasks/{task_id}"
        with urllib.request.urlopen(url) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(data["task_id"], task_id)
        self.assertEqual(data["state"], "Completed")
        self.assertIn("report", data)
        self.assertEqual(data["report"]["summary_md"], "# Architecture Analysis\n\nThe repository has 12 modules.")
        self.assertEqual(data["report"]["specialist_outputs"][0]["output"], "Architecture is clean and modular.")

    def test_03_analysis_only_task_report_preservation(self):
        """3. Verify analysis-only task stores architectural findings without file modifications."""
        task_id = "test-report-003"
        self.store.create_task(task_id, "Inspect auth system read-only", self.temp_dir)
        analysis_text = "Analysis findings: Auth system uses JWT with RS256 signing."

        report = {
            "task_id": task_id,
            "objective": "Inspect auth system read-only",
            "intent": TaskIntent.ANALYSIS_ONLY.value,
            "success": True,
            "state": TaskState.COMPLETED.value,
            "subtasks_executed": 1,
            "subtasks": [{"id": "st-1", "title": "Analyze Auth", "status": "COMPLETED", "specialist": "security_specialist"}],
            "files_created": [],
            "test_results": [],
            "specialist_outputs": [{"domain": "security_specialist", "title": "Security Specialist", "output": analysis_text}],
            "summary_md": f"# Security Report\n\n{analysis_text}",
            "errors": [],
            "elapsed_seconds": 2.1,
            "workspace": self.temp_dir,
        }
        self.store.update_task_state(task_id, TaskState.COMPLETED, report_dict=report)

        loaded = self.store.get_task(task_id)
        self.assertEqual(len(loaded["report"]["files_created"]), 0)
        self.assertIn("Auth system uses JWT", loaded["report"]["summary_md"])

    def test_04_history_retrieves_saved_report(self):
        """4. Verify history retrieval returns the exact saved report across task lookups."""
        task_id = "test-report-004"
        self.store.create_task(task_id, "Historical Task", self.temp_dir)
        report = {
            "task_id": task_id,
            "objective": "Historical Task",
            "intent": TaskIntent.DOCUMENTATION.value,
            "success": True,
            "state": TaskState.COMPLETED.value,
            "subtasks_executed": 1,
            "summary_md": "# Documentation Report\n\nGenerated API docs.",
            "files_created": ["docs/API.md"],
            "errors": [],
            "elapsed_seconds": 4.0,
        }
        self.store.update_task_state(task_id, TaskState.COMPLETED, report_dict=report)

        url = f"{self.server.base_url}/api/tasks/{task_id}"
        with urllib.request.urlopen(url) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        self.assertIn("report", data)
        self.assertEqual(data["report"]["files_created"], ["docs/API.md"])
        self.assertIn("Generated API docs", data["report"]["summary_md"])

    def test_05_missing_result_distinguished_from_failed_task(self):
        """5. Verify a task completed without report is cleanly distinguished from a failed task."""
        # Completed task without report
        task_id_comp = "test-report-005-comp"
        self.store.create_task(task_id_comp, "Task without report", self.temp_dir)
        self.store.update_task_state(task_id_comp, TaskState.COMPLETED)

        url_comp = f"{self.server.base_url}/api/tasks/{task_id_comp}"
        with urllib.request.urlopen(url_comp) as resp:
            data_comp = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(data_comp["state"], "Completed")
        self.assertIsNone(data_comp.get("report"))

        # Failed task with error
        task_id_fail = "test-report-005-fail"
        self.store.create_task(task_id_fail, "Failing task", self.temp_dir)
        self.store.update_task_state(task_id_fail, TaskState.FAILED, error="ModuleNotFoundError")

        url_fail = f"{self.server.base_url}/api/tasks/{task_id_fail}"
        with urllib.request.urlopen(url_fail) as resp:
            data_fail = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(data_fail["state"], "Failed")
        self.assertEqual(data_fail.get("error"), "ModuleNotFoundError")


if __name__ == "__main__":
    unittest.main()
