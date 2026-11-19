"""Targeted unit and integration tests for Prompt 5.2: Intent-Aware Planning and Safe Execution."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock

from app.engineering.intelligence import ProjectIntelligenceEngine
from app.engineering.persistence import TaskPersistenceStore, TaskState
from app.engineering.planner import EngineeringPlanner, EngineeringPlan, EngineeringSubtask, TaskIntent
from app.engineering.engine import AutonomousEngineeringEngine
from app.tools.base import ToolRegistry
from app.tools.files import ReadFileTool, WriteFileTool
from app.agents.specialists import AgentOrchestrator, EngineeringDomain, SPECIALIST_REGISTRY, SpecialistAgent


class TestIntentAwarePlanning(unittest.TestCase):
    """Test suite for intent classification, intent-aware plans, and safety validation."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="whis_intent_test_")
        self.workspace = Path(self.tmp_dir).resolve()
        (self.workspace / "app.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
        (self.workspace / "test_app.py").write_text("import unittest\nclass T(unittest.TestCase):\n    pass\n", encoding="utf-8")
        self.intelligence = ProjectIntelligenceEngine(self.workspace)
        self.planner = EngineeringPlanner(self.intelligence)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_intent_classification_modes(self) -> None:
        """1. Verify classification into all 6 defined engineering modes."""
        cases = [
            ("Analyze this workspace and report its structure. Do not modify any files.", TaskIntent.ANALYSIS_ONLY),
            ("Inspect codebase architecture, read-only mode.", TaskIntent.ANALYSIS_ONLY),
            ("Explore repository and find main modules.", TaskIntent.ANALYSIS_ONLY),
            ("Implement user authentication with JWT tokens.", TaskIntent.IMPLEMENTATION),
            ("Create a file named utils.py with helper functions.", TaskIntent.IMPLEMENTATION),
            ("Fix the KeyError in session handler traceback.", TaskIntent.DEBUGGING),
            ("Debug failing test in auth_test.py.", TaskIntent.DEBUGGING),
            ("Run the automated pytest test suite and report results.", TaskIntent.TESTING),
            ("Refactor database connection pool without altering public API.", TaskIntent.REFACTORING),
            ("Update README.md and write API documentation.", TaskIntent.DOCUMENTATION),
        ]
        for prompt, expected_intent in cases:
            classified = self.planner.classify_intent(prompt)
            self.assertEqual(classified, expected_intent, f"Failed for '{prompt}': got {classified}")

    def test_02_analysis_only_generates_read_only_plan(self) -> None:
        """2. Verify ANALYSIS_ONLY plans contain zero edit/write/destructive subtasks."""
        obj = "Analyze this workspace. Identify its main modules, technologies, project structure, and current implementation status. Do not modify any files. Return a concise engineering report."
        plan = self.planner.create_plan("task_analysis_1", obj)

        self.assertEqual(plan.intent, TaskIntent.ANALYSIS_ONLY)
        self.assertFalse(plan.requires_approval)

        # Ensure no subtask has action_type 'edit' or 'write'
        for st in plan.subtasks:
            self.assertNotEqual(st.action_type, "edit", f"Subtask {st.id} has forbidden action_type 'edit'")
            self.assertNotEqual(st.action_type, "write", f"Subtask {st.id} has forbidden action_type 'write'")
            # Allowed specialists must be coordination or architecture
            self.assertIn(
                st.assigned_specialist,
                [EngineeringDomain.COORDINATION.value, EngineeringDomain.ARCHITECTURE.value, EngineeringDomain.DOCUMENTATION.value],
            )

    def test_03_safety_validator_rejects_modifications_under_read_only(self) -> None:
        """3. Verify validate_plan rejects any edit subtask when read-only constraint exists."""
        bad_plan = EngineeringPlan(
            task_id="bad_1",
            objective="Inspect the codebase. Do not modify any files.",
            intent=TaskIntent.ANALYSIS_ONLY,
            requirements=["Inspect only"],
            subtasks=[
                EngineeringSubtask(
                    id="s1",
                    title="Write unauthorized file",
                    description="Write code to disk",
                    assigned_specialist=EngineeringDomain.BACKEND.value,
                    model_role="coding",
                    action_type="edit",
                )
            ],
            acceptance_criteria=[],
        )
        with self.assertRaises(ValueError) as ctx:
            self.planner.validate_plan(bad_plan)
        self.assertIn("contradicts explicit read-only constraint", str(ctx.exception))

    def test_04_read_only_specialist_cannot_write_files(self) -> None:
        """4. Verify SpecialistAgent blocks write_file when read_only constraint is active."""
        reg = ToolRegistry()
        reg.register(ReadFileTool())
        reg.register(WriteFileTool())

        mock_router = MagicMock()
        mock_router.route.return_value = MagicMock(
            success=True,
            text="### hacked.py\n```python\nprint('hacked')\n```",
        )

        specialist = SpecialistAgent(
            definition=SPECIALIST_REGISTRY[EngineeringDomain.BACKEND],
            tool_registry=reg,
            model_router=mock_router,
            workspace_root=self.workspace,
        )

        res = specialist.execute_task(
            "Inspect modules. Do not modify any files.",
            read_only=True,
        )
        self.assertTrue(res.success)
        # Ensure hacked.py was NOT written to disk
        self.assertFalse((self.workspace / "hacked.py").exists(), "hacked.py was written despite read_only!")
        self.assertNotIn("write_file:hacked.py", res.tools_executed)

    def test_05_testing_task_does_not_modify_source(self) -> None:
        """5. Verify testing tasks execute test runner without generating source edits."""
        plan = self.planner.create_plan("test_task_1", "Run automated test suite and report failures.")
        self.assertEqual(plan.intent, TaskIntent.TESTING)
        actions = [st.action_type for st in plan.subtasks]
        self.assertNotIn("edit", actions)
        self.assertIn("test", actions)

    def test_06_exact_acceptance_objective(self) -> None:
        """6. Acceptance Criteria: Exact request generates analysis plan and modifies zero files."""
        objective = (
            "Analyze this workspace. Identify its main modules, technologies, "
            "project structure, and current implementation status. "
            "Do not modify any files. Return a concise engineering report."
        )

        db_path = str(self.workspace / "tasks.db")
        store = TaskPersistenceStore(db_path=db_path)

        mock_router = MagicMock()
        mock_router.route.return_value = MagicMock(
            success=True,
            text="Analysis Report: Workspace contains Python project with entry point app.py and tests in test_app.py.",
        )

        engine = AutonomousEngineeringEngine(
            workspace_root=self.workspace,
            model_router=mock_router,
            store=store,
        )

        # Snapshot files before execution
        before_files = sorted([f.name for f in self.workspace.iterdir() if f.name != "tasks.db"])

        res = engine.run_task(
            task_id="task_prompt_5_2_acceptance",
            objective=objective,
            confirmed=True,
        )

        # Snapshot files after execution
        after_files = sorted([f.name for f in self.workspace.iterdir() if f.name != "tasks.db"])

        self.assertTrue(res["success"])
        self.assertEqual(res["state"], TaskState.COMPLETED.value)
        self.assertEqual(res["intent"], TaskIntent.ANALYSIS_ONLY.value)
        self.assertEqual(before_files, after_files, f"Files were modified! Before: {before_files}, After: {after_files}")


if __name__ == "__main__":
    unittest.main()
