"""WHIS system and productivity tools subsystem."""

from pathlib import Path
from typing import Optional, Union

from app.tools.applications import ActivateWindowTool, GetWindowsTool, LaunchApplicationTool
from app.tools.base import BaseTool, FunctionalTool, ToolRegistry, ToolResult
from app.tools.browser import OpenURLTool
from app.tools.command import ExecuteCommandTool
from app.tools.engineering import (
    EditFileTool,
    FileMetadataTool,
    GitTool,
    SearchFilesTool,
    SearchTextTool,
    TerminalCommandTool,
    TestRunnerTool,
)
from app.tools.files import (
    CopyFileTool,
    CreateDirectoryTool,
    DeleteFileTool,
    ListFilesTool,
    MoveFileTool,
    ReadFileTool,
    WriteFileTool,
)
from app.tools.system import (
    GetCurrentTimeTool,
    GetRunningApplicationsTool,
    GetSystemInfoTool,
)


def create_default_registry(workspace_root: Optional[Union[str, Path]] = None) -> ToolRegistry:
    """Create a ToolRegistry pre-populated with standard WHIS tools."""
    registry = ToolRegistry()

    # System tools (SAFE)
    registry.register(GetSystemInfoTool())
    registry.register(GetCurrentTimeTool())
    registry.register(GetRunningApplicationsTool())

    # File tools (SAFE, CONFIRM, HIGH_RISK)
    registry.register(ListFilesTool(workspace_root))
    registry.register(ReadFileTool(workspace_root))
    registry.register(WriteFileTool(workspace_root))
    registry.register(CreateDirectoryTool(workspace_root))
    registry.register(MoveFileTool(workspace_root))
    registry.register(CopyFileTool(workspace_root))
    registry.register(DeleteFileTool(workspace_root))

    # Engineering tools
    registry.register(SearchFilesTool(workspace_root))
    registry.register(SearchTextTool(workspace_root))
    registry.register(EditFileTool(workspace_root))
    registry.register(FileMetadataTool(workspace_root))
    registry.register(TerminalCommandTool(workspace_root))
    registry.register(GitTool(workspace_root))
    registry.register(TestRunnerTool(workspace_root))

    # Application & Browser tools
    registry.register(LaunchApplicationTool())
    registry.register(GetWindowsTool())
    registry.register(ActivateWindowTool())
    registry.register(OpenURLTool())

    # Isolated command execution (HIGH_RISK)
    registry.register(ExecuteCommandTool())

    return registry


__all__ = [
    "BaseTool",
    "CreateDirectoryTool",
    "CopyFileTool",
    "DeleteFileTool",
    "EditFileTool",
    "ExecuteCommandTool",
    "FileMetadataTool",
    "FunctionalTool",
    "GetCurrentTimeTool",
    "GetWindowsTool",
    "ActivateWindowTool",
    "GetRunningApplicationsTool",
    "GetSystemInfoTool",
    "GitTool",
    "LaunchApplicationTool",
    "ListFilesTool",
    "MoveFileTool",
    "OpenURLTool",
    "ReadFileTool",
    "SearchFilesTool",
    "SearchTextTool",
    "TerminalCommandTool",
    "TestRunnerTool",
    "ToolRegistry",
    "ToolResult",
    "WriteFileTool",
    "create_default_registry",
]
