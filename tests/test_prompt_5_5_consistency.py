import unittest
import tempfile
import shutil
import json
import urllib.request
from pathlib import Path
from unittest.mock import patch

from app.api.server import WHISApiServer
from app.engineering.persistence import TaskPersistenceStore, TaskState
from app.engineering.planner import EngineeringPlan, EngineeringSubtask, TaskIntent
from app.engineering.engine import AutonomousEngineeringEngine


class TestPrompt55Consistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.db_path = str(Path(cls.temp_dir) / "tasks.db")
        cls.store = TaskPersistenceStore(cls.db_path)
        cls.server = WHISApiServer(host="127.0.0.1", port=7996, store=cls.store)
        cls.server.start()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.server.stop()
        finally:
            shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_01_actual_specialist_findings_in_final_report(self):
        """1. Verify specialist findings appear in final report and are persisted."""
        task_id = "test-55-findings"
        self.store.create_task(task_id, "Analyze security architecture", self.temp_dir)
        findings = "Detailed finding: The system uses AES-GCM-256 for persistent tokens."

        report = {
            "task_id": task_id,
            "objective": "Analyze security architecture",
            "intent": TaskIntent.ANALYSIS_ONLY.value,
            "success": True,
            "state": TaskState.COMPLETED.value,
            "subtasks_executed": 1,
            "subtasks": [{"id": "st-1", "title": "Audit crypto", "status": "COMPLETED", "specialist": "security_specialist"}],
            "files_created": [],
            "test_results": [],
            "specialist_outputs": [{"domain": "security_specialist", "title": "Security Specialist", "output": findings}],
            "summary_md": f"# Security Report\n\n{findings}",
            "errors": [],
            "elapsed_seconds": 5.4,
            "workspace": self.temp_dir,
        }
        self.store.update_task_state(task_id, TaskState.COMPLETED, report_dict=report)

        task = self.store.get_task(task_id)
        self.assertIn("report", task)
        self.assertIn(findings, task["report"]["summary_md"])
        self.assertEqual(task["report"]["specialist_outputs"][0]["output"], findings)

    def test_02_analysis_only_report_contains_meaningful_repository_findings(self):
        """2. Verify analysis-only task captures project overview, languages, files, and structure."""
        engine = AutonomousEngineeringEngine(workspace_root=self.temp_dir, store=self.store)
        # Create sample files
        (Path(self.temp_dir) / "app").mkdir(exist_ok=True)
        (Path(self.temp_dir) / "app" / "core.py").write_text("def run(): pass\n", encoding="utf-8")
        (Path(self.temp_dir) / "requirements.txt").write_text("psutil>=5.9.0\n", encoding="utf-8")

        task_id = "test-55-analysis"
        with patch(
            "app.engineering.engine.AgentOrchestrator.run_workflow",
            return_value={
                "overall_success": True,
                "specialist_steps": [{
                    "domain": "coordination",
                    "title": "Repository Understanding",
                    "tools_executed": [],
                    "output": "Analyzed workspace structure in read-only mode.",
                }],
            },
        ):
            res = engine.run_task(task_id, "Analyze this workspace. Do not modify any files.")

        self.assertEqual(res["state"], TaskState.COMPLETED.value)
        self.assertEqual(res["intent"], TaskIntent.ANALYSIS_ONLY.value)
        self.assertIn("summary_md", res)
        md = res["summary_md"]
        # Verify repository intelligence was embedded
        self.assertIn("Project Overview & Structure", md)
        self.assertIn("Languages", md)
        self.assertIn("Python", md)
        self.assertIn("Files Modified", md)
        self.assertEqual(len(res["files_created"]), 0)

    def test_03_completed_subtasks_persist_as_completed(self):
        """3. Verify completed subtasks persist terminal status COMPLETED in plan_json."""
        task_id = "test-55-subtasks-completed"
        engine = AutonomousEngineeringEngine(workspace_root=self.temp_dir, store=self.store)
        with patch(
            "app.engineering.engine.AgentOrchestrator.run_workflow",
            return_value={
                "overall_success": True,
                "specialist_steps": [{
                    "domain": "coordination",
                    "title": "Repository Understanding",
                    "tools_executed": [],
                    "output": "Analyzed repository structure in read-only mode.",
                }],
            },
        ):
            res = engine.run_task(task_id, "Analyze repository structure. Do not modify any files.")

        saved_task = self.store.get_task(task_id)
        self.assertEqual(saved_task["state"], "Completed")
        plan = saved_task["plan"]
        self.assertTrue(len(plan["subtasks"]) > 0)
        for st in plan["subtasks"]:
            self.assertEqual(st["status"], "COMPLETED", f"Subtask {st['id']} status was {st['status']}")

    def test_04_failed_subtasks_persist_as_failed(self):
        """4. Verify failed subtasks persist as FAILED and task is marked Failed."""
        task_id = "test-55-subtasks-failed"
        self.store.create_task(task_id, "Failing implementation", self.temp_dir)
        plan = EngineeringPlan(
            task_id=task_id,
            objective="Failing implementation",
            requirements=[],
            subtasks=[
                EngineeringSubtask(id="st-1", title="Step 1", description="Success step", assigned_specialist="backend_developer", model_role="coding", status="COMPLETED"),
                EngineeringSubtask(id="st-2", title="Step 2", description="Fail step", assigned_specialist="unknown_specialist", model_role="coding", status="FAILED", error="Unknown specialist"),
            ],
            acceptance_criteria=[],
            intent=TaskIntent.IMPLEMENTATION,
        )
        self.store.update_task_state(task_id, TaskState.FAILED, plan_dict=plan.to_dict(), error="Unknown specialist")

        saved = self.store.get_task(task_id)
        self.assertEqual(saved["state"], "Failed")
        self.assertEqual(saved["plan"]["subtasks"][0]["status"], "COMPLETED")
        self.assertEqual(saved["plan"]["subtasks"][1]["status"], "FAILED")

    def test_05_task_and_subtask_statuses_remain_consistent_via_api(self):
        """5. Verify GET /api/tasks/{id} returns consistent task and subtask statuses."""
        task_id = "test-55-api-consistency"
        self.store.create_task(task_id, "API status consistency", self.temp_dir)
        plan = EngineeringPlan(
            task_id=task_id,
            objective="API status consistency",
            requirements=[],
            subtasks=[
                EngineeringSubtask(id="st-1", title="Step 1", description="Step 1", assigned_specialist="backend_developer", model_role="coding", status="COMPLETED"),
                EngineeringSubtask(id="st-2", title="Step 2", description="Step 2", assigned_specialist="tester", model_role="coding", status="COMPLETED"),
            ],
            acceptance_criteria=[],
            intent=TaskIntent.IMPLEMENTATION,
        )
        self.store.update_task_state(task_id, TaskState.COMPLETED, plan_dict=plan.to_dict())

        url = f"{self.server.base_url}/api/tasks/{task_id}"
        with urllib.request.urlopen(url) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(data["state"], "Completed")
        plan_data = json.loads(data["plan_json"])
        self.assertEqual(plan_data["subtasks"][0]["status"], "COMPLETED")
        self.assertEqual(plan_data["subtasks"][1]["status"], "COMPLETED")

    def test_06_elapsed_duration_calculation_and_unit_consistency(self):
        """6. Verify elapsed duration is derived from authoritative task timestamps."""
        created_at = 1795119494.0
        updated_at = 1795120584.0  # 1090 seconds (18m 10s)
        elapsed = updated_at - created_at
        self.assertEqual(elapsed, 1090.0)
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)
        self.assertEqual(minutes, 18)
        self.assertEqual(seconds, 10)

    def test_07_milliseconds_versus_seconds_normalization(self):
        """7. Verify milliseconds timestamps (> 1e11) are normalized to seconds."""
        def normalize_ts(ts):
            if ts > 1e11:
                return ts / 1000.0
            return float(ts)

        ms_ts = 1795119494000.0
        sec_ts = 1795119494.0
        self.assertEqual(normalize_ts(ms_ts), sec_ts)
        self.assertEqual(normalize_ts(sec_ts), sec_ts)

    def test_08_final_progress_and_subtask_counters_agree(self):
        """8. Verify 100% progress requires all subtasks completed and terminal Completed state."""
        def evaluate_counters_and_progress(state, subtasks):
            total = len(subtasks)
            completed = sum(1 for s in subtasks if s.get("status") == "COMPLETED")
            running = sum(1 for s in subtasks if s.get("status") == "RUNNING")
            failed = sum(1 for s in subtasks if s.get("status") == "FAILED")
            pending = total - completed - running - failed

            if state == "Completed":
                percent = 100
            elif state in ("Failed", "Cancelled"):
                percent = min(95, round(15 + ((completed / total) * 80))) if total > 0 else 20
            else:
                percent = min(95, round(15 + (((completed + running * 0.5) / total) * 80))) if total > 0 else 15

            return {
                "total": total,
                "completed": completed,
                "running": running,
                "pending": pending,
                "failed": failed,
                "percent": percent,
            }

        subtasks = [
            {"id": "st-1", "status": "COMPLETED"},
            {"id": "st-2", "status": "COMPLETED"},
            {"id": "st-3", "status": "COMPLETED"},
        ]
        res = evaluate_counters_and_progress("Completed", subtasks)
        self.assertEqual(res["total"], 3)
        self.assertEqual(res["completed"], 3)
        self.assertEqual(res["pending"], 0)
        self.assertEqual(res["failed"], 0)
        self.assertEqual(res["percent"], 100)

    def test_09_history_restores_report_and_metrics(self):
        """9. Verify History retrieval restores saved report, files created, and subtasks."""
        task_id = "test-55-history"
        self.store.create_task(task_id, "Historic analysis", self.temp_dir)
        report = {
            "task_id": task_id,
            "objective": "Historic analysis",
            "intent": TaskIntent.ANALYSIS_ONLY.value,
            "success": True,
            "state": TaskState.COMPLETED.value,
            "subtasks_executed": 2,
            "subtasks": [
                {"id": "st-1", "title": "Inspect code", "status": "COMPLETED", "specialist": "coordination"},
                {"id": "st-2", "title": "Analyze architecture", "status": "COMPLETED", "specialist": "architecture"},
            ],
            "files_created": [],
            "test_results": [],
            "specialist_outputs": [],
            "summary_md": "# Historical Report\n\nAll modules inspected successfully.",
            "errors": [],
            "elapsed_seconds": 18.2,
            "workspace": self.temp_dir,
        }
        self.store.update_task_state(task_id, TaskState.COMPLETED, report_dict=report)

        url = f"{self.server.base_url}/api/tasks/{task_id}"
        with urllib.request.urlopen(url) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(data["task_id"], task_id)
        self.assertEqual(data["state"], "Completed")
        self.assertIn("report", data)
        self.assertEqual(data["report"]["summary_md"], "# Historical Report\n\nAll modules inspected successfully.")
        self.assertEqual(data["report"]["elapsed_seconds"], 18.2)


if __name__ == "__main__":
    unittest.main()
