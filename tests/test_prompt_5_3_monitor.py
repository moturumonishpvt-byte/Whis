import unittest
import tempfile
import shutil
import json
import urllib.request
from pathlib import Path

from app.api.server import WHISApiServer, ServerState
from app.engineering.persistence import TaskPersistenceStore, TaskState
from app.engineering.planner import EngineeringPlan, EngineeringSubtask, TaskIntent


class TestPrompt53Monitor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.db_path = str(Path(cls.temp_dir) / "tasks.db")
        cls.store = TaskPersistenceStore(cls.db_path)
        cls.server = WHISApiServer(host="127.0.0.1", port=7998, store=cls.store)
        cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_health_endpoint_resources(self):
        """Verify /api/health includes lightweight CPU, RAM, and Disk metrics."""
        url = f"{self.server.base_url}/api/health"
        with urllib.request.urlopen(url) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(data.get("status"), "ok")
        self.assertIn("resources", data)
        resources = data["resources"]
        self.assertIn("cpu_percent", resources)
        self.assertIn("ram_percent", resources)
        self.assertIn("ram_available_gb", resources)
        self.assertIn("disk_percent", resources)
        self.assertIsInstance(resources["cpu_percent"], (int, float))
        self.assertIsInstance(resources["ram_percent"], (int, float))
        self.assertIsInstance(resources["ram_available_gb"], (int, float))
        self.assertIsInstance(resources["disk_percent"], (int, float))

    def test_get_task_includes_events(self):
        """Verify GET /api/tasks/:id includes recorded execution events."""
        task_id = "test-mon-001"
        self.store.create_task(task_id, "Monitor Test", self.temp_dir)
        self.store.update_task_state(task_id, TaskState.EXECUTING)

        # Record events
        self.store.record_event(task_id, "SCAN_COMPLETE", output_data={"files": 12})
        self.store.record_event(task_id, "PLAN_GENERATED", output_data={"subtasks": 2})
        self.store.record_event(task_id, "SUBTASK_START", subtask_id="st-1")

        url = f"{self.server.base_url}/api/tasks/{task_id}"
        with urllib.request.urlopen(url) as resp:
            self.assertEqual(resp.status, 200)
            task_detail = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(task_detail["task_id"], task_id)
        self.assertIn("events", task_detail)
        self.assertEqual(len(task_detail["events"]), 3)
        self.assertEqual(task_detail["events"][0]["event_type"], "SCAN_COMPLETE")
        self.assertEqual(task_detail["events"][1]["event_type"], "PLAN_GENERATED")
        self.assertEqual(task_detail["events"][2]["event_type"], "SUBTASK_START")

    def test_subtask_live_updates_and_dynamic_addition(self):
        """Verify dynamic subtask updates and additions are stored and retrieved."""
        task_id = "test-mon-002"
        self.store.create_task(task_id, "Dynamic Subtask Test", self.temp_dir)

        plan = EngineeringPlan(
            task_id=task_id,
            objective="Dynamic Subtask Test",
            requirements=[],
            subtasks=[
                EngineeringSubtask(
                    id="st-1",
                    title="Step 1",
                    description="Implement feature",
                    assigned_specialist="backend_developer",
                    model_role="coding",
                    status="RUNNING",
                ),
                EngineeringSubtask(
                    id="st-2",
                    title="Step 2",
                    description="Test feature",
                    assigned_specialist="tester",
                    model_role="agentic",
                    status="PENDING",
                ),
            ],
            acceptance_criteria=[],
            intent=TaskIntent.IMPLEMENTATION,
        )

        self.store.update_task_state(task_id, TaskState.EXECUTING, plan_dict=plan.to_dict())

        # Update subtask 1 to completed
        plan.subtasks[0].status = "COMPLETED"
        self.store.update_task_state(task_id, TaskState.EXECUTING, plan_dict=plan.to_dict())

        updated = self.store.get_task(task_id)
        self.assertEqual(updated["plan"]["subtasks"][0]["status"], "COMPLETED")
        self.assertEqual(updated["plan"]["subtasks"][1]["status"], "PENDING")

        # Dynamically add a 3rd subtask
        plan.subtasks.append(
            EngineeringSubtask(
                id="st-3",
                title="Step 3 (dynamic)",
                description="Security review",
                assigned_specialist="security_specialist",
                model_role="coding",
                status="PENDING",
            )
        )
        self.store.update_task_state(task_id, TaskState.EXECUTING, plan_dict=plan.to_dict())

        updated2 = self.store.get_task(task_id)
        self.assertEqual(len(updated2["plan"]["subtasks"]), 3)
        self.assertEqual(updated2["plan"]["subtasks"][0]["status"], "COMPLETED")
        self.assertEqual(updated2["plan"]["subtasks"][1]["status"], "PENDING")
        self.assertEqual(updated2["plan"]["subtasks"][2]["status"], "PENDING")

    def test_progress_calculation_rules(self):
        """Verify the progress algorithm contract (0% initial, 100% only on Completed)."""
        def calculate_progress(state: str, total_subtasks: int, completed: int, running: int) -> int:
            if state == "Completed":
                return 100
            if state == "Created":
                return 0
            if state == "Analyzing":
                return 5
            if state == "Planning":
                return 10
            if state == "Awaiting Approval":
                return 15
            if state in ("Failed", "Cancelled"):
                return min(95, round(15 + ((completed / total_subtasks) * 80))) if total_subtasks > 0 else 20
            if state == "Executing":
                if total_subtasks > 0:
                    subtask_progress = (completed + (running * 0.5)) / total_subtasks
                    return min(95, round(15 + (subtask_progress * 80)))
                return 15
            return 10

        # Contract 1: Starts at 0%
        self.assertEqual(calculate_progress("Created", 0, 0, 0), 0)

        # Contract 2: Intermediate states never exceed 95%
        self.assertEqual(calculate_progress("Analyzing", 0, 0, 0), 5)
        self.assertEqual(calculate_progress("Planning", 0, 0, 0), 10)
        self.assertEqual(calculate_progress("Executing", 4, 0, 1), 25) # 15 + (0.5/4)*80 = 25
        self.assertEqual(calculate_progress("Executing", 4, 2, 0), 55) # 15 + (2/4)*80 = 55
        self.assertEqual(calculate_progress("Executing", 4, 3, 1), 85) # 15 + (3.5/4)*80 = 85
        # Even with all subtasks finished, Executing state caps at 95%
        self.assertEqual(calculate_progress("Executing", 4, 4, 0), 95)

        # Contract 3: ONLY Completed gives 100%
        self.assertEqual(calculate_progress("Completed", 4, 4, 0), 100)

        # Dynamic subtask addition test: 2 of 2 was 95%, adding 2 more (now 2 of 4) drops executing progress to 55%
        self.assertEqual(calculate_progress("Executing", 4, 2, 0), 55)

    def test_eta_projection_logic(self):
        """Verify ETA logic: Estimating when 0 completed, valid estimate when > 0."""
        def calculate_eta(elapsed_sec: float, total: int, completed: int, running: int, pending: int):
            if completed == 0:
                return "Estimating..."
            effective_completed = completed + (running * 0.5)
            avg_duration = elapsed_sec / effective_completed
            remaining_subtasks = max(0, pending + (running * 0.5))
            est_remaining_sec = max(5, round(avg_duration * remaining_subtasks))
            return est_remaining_sec

        # 0 subtasks completed -> "Estimating..."
        self.assertEqual(calculate_eta(elapsed_sec=30.0, total=4, completed=0, running=1, pending=3), "Estimating...")

        # 2 subtasks completed in 40s (20s each), 2 pending -> 40s remaining
        est = calculate_eta(elapsed_sec=40.0, total=4, completed=2, running=0, pending=2)
        self.assertEqual(est, 40)


if __name__ == "__main__":
    unittest.main()
