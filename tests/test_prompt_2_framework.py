"""Tests for Prompt 2: Engineering Tools, MCP Integration, and Specialist Agent Framework."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from app.agents.specialists import (
    AgentOrchestrator,
    EngineeringDomain,
    SPECIALIST_REGISTRY,
    SpecialistAgent,
)
from app.core.permissions import PermissionLevel, PermissionManager
from app.mcp import MCPClient, MCPError, MCPManager, MCPServerConfig, MCPToolWrapper
from app.tools.base import ToolRegistry, ToolResult
from app.tools.engineering import (
    EditFileTool,
    FileMetadataTool,
    GitTool,
    SearchFilesTool,
    SearchTextTool,
    TerminalCommandTool,
    TestRunnerTool,
)


class TestEngineeringTools(unittest.TestCase):
    """Test workspace-scoped engineering tools."""

    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp(prefix="whis_eng_test_")
        self.workspace = Path(self.tmp_dir).resolve()
        # Seed test files
        (self.workspace / "test.py").write_text("def hello():\n    return 'world'\n", encoding="utf-8")
        (self.workspace / "sub").mkdir()
        (self.workspace / "sub" / "config.json").write_text('{"debug": true}', encoding="utf-8")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_search_files(self) -> None:
        tool = SearchFilesTool(workspace_root=self.workspace)
        res = tool.execute(pattern="*.py")
        self.assertTrue(res.success)
        self.assertIn("test.py", res.output["matches"])

    def test_search_text(self) -> None:
        tool = SearchTextTool(workspace_root=self.workspace)
        res = tool.execute(query="hello")
        self.assertTrue(res.success)
        self.assertEqual(len(res.output["matches"]), 1)
        self.assertEqual(res.output["matches"][0]["file"], "test.py")

    def test_edit_file_find_replace(self) -> None:
        tool = EditFileTool(workspace_root=self.workspace)
        res = tool.execute(
            path="test.py",
            target_text="return 'world'",
            replacement_text="return 'whis'",
        )
        self.assertTrue(res.success)
        self.assertEqual(res.output["replacements_made"], 1)
        content = (self.workspace / "test.py").read_text(encoding="utf-8")
        self.assertIn("return 'whis'", content)

    def test_path_traversal_blocked(self) -> None:
        tool = EditFileTool(workspace_root=self.workspace)
        res = tool.execute(
            path="../../escaped.txt",
            target_text="foo",
            replacement_text="bar",
        )
        self.assertFalse(res.success)
        self.assertIn("escaped", res.error.lower())

    def test_file_metadata(self) -> None:
        tool = FileMetadataTool(workspace_root=self.workspace)
        res = tool.execute(path="test.py")
        self.assertTrue(res.success)
        self.assertTrue(res.output["exists"])
        self.assertEqual(res.output["line_count"], 2)

    def test_terminal_command_success(self) -> None:
        tool = TerminalCommandTool(workspace_root=self.workspace)
        import sys
        res = tool.execute(command=f'"{sys.executable}" -c "import sys; sys.stdout.write(\'12345\')"')
        self.assertTrue(res.success)
        self.assertEqual(res.output["returncode"], 0)
        self.assertIn("12345", res.output["stdout"])

    def test_terminal_dangerous_command_blocked(self) -> None:
        tool = TerminalCommandTool(workspace_root=self.workspace)
        res = tool.execute(command="rm -rf /")
        self.assertFalse(res.success)
        self.assertIn("blocked", res.error.lower())

    def test_automatic_git_checkpoint_is_disabled(self) -> None:
        tool = GitTool(workspace_root=self.workspace)
        res = tool.execute(action="checkpoint", message="automatic")
        self.assertFalse(res.success)
        self.assertIn("disabled", res.error.lower())


class TestMCPIntegration(unittest.TestCase):
    """Test MCP client, manager, and dynamic tool wrapping."""

    def test_mcp_manager_registration(self) -> None:
        mgr = MCPManager()
        cfg = MCPServerConfig(name="local_tools", command="python", args=["-V"])
        mgr.register_server(cfg)
        self.assertIn("local_tools", mgr._servers)

    @patch("subprocess.Popen")
    def test_mcp_client_rpc(self, mock_popen) -> None:
        # Mock process stdio
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        # Handshake initialize line, then tools/list response line
        mock_proc.stdout.readline.side_effect = [
            '{"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": "2024-11-05"}}\n',
            '{"jsonrpc": "2.0", "id": 2, "result": {"tools": [{"name": "echo", "description": "Echo text"}]}}\n',
        ]
        mock_popen.return_value = mock_proc

        cfg = MCPServerConfig(name="mock_server", command="dummy")
        client = MCPClient(cfg)
        client.start()

        tools = client.list_tools()
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["name"], "echo")
        client.close()


class TestSpecialistAgentFramework(unittest.TestCase):
    """Test the 22 specialist definitions and dynamic orchestration."""

    def test_all_22_specialists_registered(self) -> None:
        self.assertEqual(len(SPECIALIST_REGISTRY), 22)
        for domain in EngineeringDomain:
            self.assertIn(domain, SPECIALIST_REGISTRY)
            defn = SPECIALIST_REGISTRY[domain]
            self.assertTrue(defn.title)
            self.assertTrue(defn.system_prompt)
            self.assertIn(defn.model_role, {"assistant", "coding", "agentic", "vision"})

    def test_specialist_agent_execution_mocked_router(self) -> None:
        mock_router = MagicMock()
        mock_router.route.return_value = MagicMock(success=True, text="def add(a, b): return a + b")

        registry = ToolRegistry()
        specialist = SpecialistAgent(
            definition=SPECIALIST_REGISTRY[EngineeringDomain.TESTING_QA],
            tool_registry=registry,
            model_router=mock_router,
        )

        res = specialist.execute_task("Write unit test for add function.")
        self.assertTrue(res.success)
        self.assertEqual(res.domain, EngineeringDomain.TESTING_QA)
        self.assertIn("def add", res.output_text)

    def test_specialist_rejects_absolute_model_generated_path(self) -> None:
        mock_router = MagicMock()
        mock_router.route.return_value = MagicMock(
            success=True,
            text="### C:/temp/outside.py\n```python\nprint('blocked')\n```",
        )
        with tempfile.TemporaryDirectory() as workspace:
            registry = ToolRegistry()
            specialist = SpecialistAgent(
                definition=SPECIALIST_REGISTRY[EngineeringDomain.BACKEND],
                tool_registry=registry,
                model_router=mock_router,
                workspace_root=workspace,
            )
            res = specialist.execute_task("Write a file")
            self.assertTrue(any("absolute" in error.lower() or "escaped" in error.lower() for error in res.errors))

    def test_orchestrator_selects_specialists(self) -> None:
        registry = ToolRegistry()
        orch = AgentOrchestrator(tool_registry=registry)

        domains = orch.select_specialists_for_task("Fix bug in backend API endpoint and write unit tests")
        self.assertIn(EngineeringDomain.BACKEND, domains)
        self.assertIn(EngineeringDomain.TESTING_QA, domains)
        self.assertIn(EngineeringDomain.DEBUGGING_REFACTORING, domains)

    def test_orchestrator_workflow_execution(self) -> None:
        mock_router = MagicMock()
        mock_router.route.return_value = MagicMock(success=True, text="Task verified successfully.")

        registry = ToolRegistry()
        orch = AgentOrchestrator(tool_registry=registry, model_router=mock_router)

        report = orch.run_workflow("Run unit test suite")
        self.assertTrue(report["overall_success"])
        self.assertIn("testing_qa", report["domains_executed"])


if __name__ == "__main__":
    unittest.main()
