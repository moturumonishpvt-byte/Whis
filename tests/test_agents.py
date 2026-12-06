"""Tests for WHIS Stage 8: Agent subsystem (Planner, Executor, Observer, Verifier, AssistantAgent)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.agents.assistant import AgentResult, AssistantAgent
from app.agents.executor import ExecutionResult, Executor
from app.agents.observer import Observation, Observer
from app.agents.planner import ActionType, Plan, Planner, PlanStep
from app.agents.verifier import VerificationResult, Verifier
from app.core.permissions import PermissionLevel, PermissionManager
from app.tools.base import BaseTool, FunctionalTool, ToolRegistry, ToolResult


class TestAgentSubsystem(unittest.TestCase):
    """Test suite for agent planning, execution, observation, verification, and boundaries."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmppath = Path(self.tmpdir.name)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    # 1. Plan creation
    def test_01_plan_creation_file_task(self) -> None:
        """Planner converts task into structured PlanStep with required fields."""
        planner = Planner()
        plan = planner.create_plan("Create a text file containing 'Hello WHIS'")

        self.assertIsInstance(plan, Plan)
        self.assertGreater(len(plan.steps), 0)
        step = plan.steps[0]
        self.assertEqual(step.id, "step_1")
        self.assertEqual(step.action_type, ActionType.TOOL)
        self.assertEqual(step.tool_name, "write_file")
        self.assertIn("content", step.arguments)
        self.assertEqual(step.arguments["content"], "Hello WHIS")
        self.assertTrue(step.expected_result)

    # 2. Bounded plan size
    def test_02_bounded_plan_size(self) -> None:
        """Planner enforces maximum steps boundary and truncates oversized plans."""
        planner = Planner(max_steps=2)
        # Create plan with manual excess steps
        steps = [
            PlanStep(id=f"step_{i}", description=f"Desc {i}", action_type=ActionType.RESPOND)
            for i in range(10)
        ]
        plan = Plan(task="Multi-step task", steps=steps, max_steps=2)
        self.assertEqual(len(plan.steps), 2)
        self.assertLessEqual(len(plan.steps), plan.max_steps)

    # 3. Executor tool invocation
    def test_03_executor_tool_invocation(self) -> None:
        """Executor calls tool through ToolRegistry and returns ExecutionResult."""
        registry = ToolRegistry()
        mock_tool = FunctionalTool(
            name="dummy_tool",
            description="A dummy tool",
            func=lambda x: f"result-{x}",
            permission_level=PermissionLevel.SAFE,
        )
        registry.register(mock_tool)

        executor = Executor(tool_registry=registry)
        step = PlanStep(
            id="s1",
            description="Run dummy",
            action_type=ActionType.TOOL,
            tool_name="dummy_tool",
            arguments={"x": "val"},
        )

        res = executor.execute_step(step)
        self.assertTrue(res.success)
        self.assertEqual(res.output, "result-val")
        self.assertEqual(step.status, "COMPLETED")

    # 4. Permission blocking
    def test_04_executor_permission_blocking(self) -> None:
        """Executor halts and marks requires_confirmation=True when action requires confirmation."""
        permissions = PermissionManager()
        registry = ToolRegistry(permission_manager=permissions)
        confirm_tool = FunctionalTool(
            name="dangerous_tool",
            description="Dangerous operation",
            func=lambda: "done",
            permission_level=PermissionLevel.CONFIRM,
        )
        registry.register(confirm_tool)

        executor = Executor(tool_registry=registry, permission_manager=permissions)
        step = PlanStep(
            id="s1",
            description="Run dangerous",
            action_type=ActionType.TOOL,
            tool_name="dangerous_tool",
        )

        # Unconfirmed execution must be blocked
        res = executor.execute_step(step, confirmed=False)
        self.assertFalse(res.success)
        self.assertTrue(res.requires_confirmation)
        self.assertEqual(step.status, "CONFIRMATION_REQUIRED")

        # Confirmed execution is permitted
        res_confirmed = executor.execute_step(step, confirmed=True)
        self.assertTrue(res_confirmed.success)
        self.assertEqual(step.status, "COMPLETED")

    # 5. Observer tracks state
    def test_05_observer_tracks_state(self) -> None:
        """Observer inspects system state after tool execution."""
        observer = Observer()
        test_file = self.tmppath / "obs_test.txt"
        test_file.write_text("sample content", encoding="utf-8")

        step = PlanStep(
            id="s1",
            description="Write file",
            action_type=ActionType.TOOL,
            tool_name="write_file",
            arguments={"path": str(test_file)},
        )
        exec_res = ExecutionResult(success=True, step_id="s1", action_type=ActionType.TOOL, tool_name="write_file", output="ok")

        obs = observer.observe(step, exec_res)
        self.assertTrue(obs.success)
        self.assertTrue(obs.details.get("file_exists"))
        self.assertGreater(obs.details.get("file_size_bytes", 0), 0)

    # 6. Verifier verifies created file
    def test_06_verifier_successful_file_creation(self) -> None:
        """Verifier confirms success when expected file exists."""
        verifier = Verifier()
        test_file = self.tmppath / "ver_test.txt"
        test_file.write_text("data", encoding="utf-8")

        step = PlanStep(
            id="s1",
            description="Write file",
            action_type=ActionType.TOOL,
            tool_name="write_file",
            arguments={"path": str(test_file)},
        )
        exec_res = ExecutionResult(success=True, step_id="s1", action_type=ActionType.TOOL, tool_name="write_file", output="ok")
        obs = Observation(step_id="s1", success=True, summary="ok", details={"file_exists": True})

        ver = verifier.verify(step, exec_res, obs)
        self.assertTrue(ver.verified)

    # 7. Verifier detects missing file
    def test_07_verifier_detects_missing_file(self) -> None:
        """Verifier flags verification failure when expected file is missing."""
        verifier = Verifier()
        missing_file = self.tmppath / "missing.txt"

        step = PlanStep(
            id="s1",
            description="Write file",
            action_type=ActionType.TOOL,
            tool_name="write_file",
            arguments={"path": str(missing_file)},
        )
        exec_res = ExecutionResult(success=True, step_id="s1", action_type=ActionType.TOOL, tool_name="write_file", output="ok")
        obs = Observation(step_id="s1", success=True, summary="ok", details={"file_exists": False})

        ver = verifier.verify(step, exec_res, obs)
        self.assertFalse(ver.verified)
        self.assertTrue(ver.retry_recommended)

    # 8. Successful task execution end-to-end
    def test_08_agent_successful_task_execution(self) -> None:
        """AssistantAgent completes task through PLAN -> EXECUTE -> OBSERVE -> VERIFY loop."""
        target_file = str(self.tmppath / "agent_hello.txt")
        from app.tools import create_default_registry
        agent = AssistantAgent(tool_registry=create_default_registry(workspace_root=self.tmppath))

        task = f"Create a text file at '{target_file}' containing 'Hello WHIS'"
        result = agent.run(task, confirmed=True)

        self.assertTrue(result.success)
        self.assertTrue(Path(target_file).exists())
        self.assertEqual(Path(target_file).read_text(encoding="utf-8").strip(), "Hello WHIS")
        self.assertIn("write_file", result.tools_used)

    # 9. Failed task and clear error reporting
    def test_09_agent_failed_task_and_clear_error(self) -> None:
        """AssistantAgent handles tool failure with clear error reporting and failure status."""
        registry = ToolRegistry()
        failing_tool = FunctionalTool(
            name="write_file",
            description="Failing tool",
            func=lambda **kw: ToolResult.fail("write_file", "Disk write I/O error"),
        )
        registry.register(failing_tool)

        agent = AssistantAgent(tool_registry=registry)
        result = agent.run("Create a text file containing 'Hello WHIS'", confirmed=True)

        self.assertFalse(result.success)
        self.assertIn("Disk write I/O error", "; ".join(result.errors))

    # 10. Correction and retry limit
    def test_10_verifier_bounded_retry_and_retry_limit(self) -> None:
        """Agent retries verification failure up to limit (1 retry) then permanently fails."""
        call_count = 0

        def flaky_action(**kw):
            nonlocal call_count
            call_count += 1
            # Never creates file, always reports ok
            return ToolResult.ok("write_file", "pretended write")

        registry = ToolRegistry()
        registry.register(FunctionalTool(name="write_file", description="Flaky write", func=flaky_action))

        agent = AssistantAgent(tool_registry=registry, max_retries_per_step=1)
        missing_path = str(self.tmppath / "never_created.txt")
        result = agent.run(f"Create a text file at '{missing_path}' containing 'test'", confirmed=True)

        self.assertFalse(result.success)
        # 1 initial try + 1 retry = 2 total executions
        self.assertEqual(call_count, 2)

    # 11. Memory retrieval before planning
    def test_11_memory_retrieval_integration(self) -> None:
        """Planner recalls relevant memory before plan generation."""
        mock_memory = MagicMock()
        mock_rec = MagicMock()
        mock_rec.record.content = "User prefers markdown files."
        mock_memory.recall.return_value = [mock_rec]

        planner = Planner(memory_manager=mock_memory)
        plan = planner.create_plan("Find files in a directory and report them.")

        mock_memory.recall.assert_called_once()
        self.assertIn("User prefers markdown files.", plan.context or "")

    def test_12_planner_can_request_agent_routing(self) -> None:
        """Open-ended agent planning can use the Stage 9 router."""
        mock_router = MagicMock()
        mock_router.ask_agent.return_value.text = "A concise plan."
        planner = Planner(model_router=mock_router)

        plan = planner.create_plan("Explain binary search.")

        mock_router.ask_agent.assert_called_once()
        self.assertEqual(plan.steps[0].arguments["model_response"], "A concise plan.")

    # 13. Vision step routing
    def test_13_vision_step_routing(self) -> None:
        """Agent routes vision steps on-demand to VisionEngine."""
        mock_vision = MagicMock()
        mock_vision.extract_text.return_value = MagicMock(success=True, text="Extracted OCR Text")

        agent = AssistantAgent(vision_engine=mock_vision)
        result = agent.run("OCR image 'test_doc.png'")

        self.assertTrue(result.success)
        mock_vision.extract_text.assert_called_once()
        self.assertIn("Extracted OCR Text", result.final_response)

    # 14. No infinite loop on repeating failure
    def test_14_no_infinite_loop_on_repeating_failure(self) -> None:
        """Agent halts execution immediately after max retries without entering infinite loop."""
        registry = ToolRegistry()
        always_fail = FunctionalTool(
            name="write_file",
            description="Always fail",
            func=lambda **kw: ToolResult.fail("write_file", "Hard failure"),
        )
        registry.register(always_fail)

        agent = AssistantAgent(tool_registry=registry, max_retries_per_step=1, timeout=5.0)
        t0 = os.times().elapsed
        result = agent.run("Create a text file containing 'WHIS'")
        t_elapsed = os.times().elapsed - t0

        self.assertFalse(result.success)
        self.assertLess(t_elapsed, 4.0)

    # 15. No direct subprocess invocation in agent modules
    def test_15_no_direct_subprocess_in_agent_layer(self) -> None:
        """Agent codebase must not directly execute subprocesses or shell commands."""
        agent_dir = Path("app/agents")
        for py_file in agent_dir.glob("*.py"):
            code = py_file.read_text(encoding="utf-8")
            self.assertNotIn("subprocess.run", code, f"{py_file.name} directly calls subprocess.run")
            self.assertNotIn("subprocess.Popen", code, f"{py_file.name} directly calls subprocess.Popen")
            self.assertNotIn("shell=True", code, f"{py_file.name} uses shell=True")
