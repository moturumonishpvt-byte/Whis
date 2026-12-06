"""Engineering tools for WHIS: workspace-scoped filesystem, terminal, git, search, and testing."""

from __future__ import annotations

import difflib
import fnmatch
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set, Union

from app.core.permissions import PermissionLevel
from app.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)

# Sensitive filenames and directory names guarded from unintended read/overwrite/deletion
SENSITIVE_PATTERNS = {
    ".env*",
    "id_rsa*",
    "id_ed25519*",
    "*.pem",
    "*.key",
    "*secret*",
    "*password*",
    "*.pfx",
    "*.keystore",
}

BLOCKED_COMMAND_SUBSTRINGS = {
    "rm -rf /",
    "rmdir /s /q c:\\",
    ":(){ :|:& };:",
    "format c:",
    "del /f /s /q c:\\",
}


def _resolve_within_workspace(
    path_str: str,
    workspace_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve path and ensure it strictly resides within workspace boundaries."""
    if not path_str or not str(path_str).strip():
        raise ValueError("Path cannot be empty.")
    if "\x00" in path_str:
        raise ValueError("Null bytes are forbidden in paths.")

    raw_path = Path(path_str)
    ws = Path(workspace_root or Path.cwd()).resolve()

    if raw_path.is_absolute():
        resolved = raw_path.resolve()
    else:
        resolved = (ws / raw_path).resolve()

    # Boundary check (prevent path traversal e.g. ../../)
    try:
        resolved.relative_to(ws)
    except ValueError as exc:
        raise PermissionError(
            f"Access denied: path '{path_str}' escapes workspace root '{ws}'."
        ) from exc

    return resolved


def _is_sensitive(path: Path) -> bool:
    """Check if the filename matches sensitive credentials or secret patterns."""
    name_lower = path.name.lower()
    for pattern in SENSITIVE_PATTERNS:
        if fnmatch.fnmatch(name_lower, pattern):
            return True
    return False


# ---------------------------------------------------------------------------
# Filesystem Engineering Tools
# ---------------------------------------------------------------------------

class SearchFilesTool(BaseTool):
    """Searches workspace for files matching filename or glob patterns."""

    name = "search_files"
    description = "Search workspace for files matching a filename or glob pattern."
    permission_level = PermissionLevel.SAFE

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        self.workspace_root = workspace_root

    def execute(
        self,
        pattern: str = "*",
        directory: str = ".",
        max_results: int = 100,
        exclude_dirs: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> ToolResult:
        try:
            target_dir = _resolve_within_workspace(directory, self.workspace_root)
            if not target_dir.exists() or not target_dir.is_dir():
                return ToolResult.fail(self.name, f"Directory '{directory}' does not exist.")

            excludes = set(exclude_dirs or [".git", "__pycache__", "node_modules", ".venv", "venv"])
            matches = []

            for root, dirs, files in os.walk(target_dir):
                # Filter directories in-place
                dirs[:] = [d for d in dirs if d not in excludes]
                for file_name in files:
                    if fnmatch.fnmatch(file_name, pattern):
                        full_p = Path(root) / file_name
                        rel_p = full_p.relative_to(Path(self.workspace_root or Path.cwd()).resolve())
                        matches.append(str(rel_p).replace("\\", "/"))
                        if len(matches) >= max_results:
                            break
                if len(matches) >= max_results:
                    break

            return ToolResult.ok(self.name, output={"pattern": pattern, "matches": matches, "count": len(matches)})
        except Exception as exc:
            return ToolResult.fail(self.name, f"Search files failed: {exc}")


class SearchTextTool(BaseTool):
    """Searches for regex or literal text across files in the workspace."""

    name = "search_text"
    description = "Search for text or regex patterns across workspace files."
    permission_level = PermissionLevel.SAFE

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        self.workspace_root = workspace_root

    def execute(
        self,
        query: str,
        directory: str = ".",
        is_regex: bool = False,
        file_pattern: str = "*",
        max_matches: int = 100,
        **kwargs: Any,
    ) -> ToolResult:
        if not query or not query.strip():
            return ToolResult.fail(self.name, "Search query cannot be empty.")

        try:
            target_dir = _resolve_within_workspace(directory, self.workspace_root)
            regex = re.compile(query if is_regex else re.escape(query), re.IGNORECASE)
            excludes = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea", ".vscode"}
            results = []

            for root, dirs, files in os.walk(target_dir):
                dirs[:] = [d for d in dirs if d not in excludes]
                for f_name in files:
                    if not fnmatch.fnmatch(f_name, file_pattern):
                        continue
                    file_path = Path(root) / f_name
                    if _is_sensitive(file_path):
                        continue
                    try:
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            for line_num, line in enumerate(f, 1):
                                if regex.search(line):
                                    rel_path = file_path.relative_to(Path(self.workspace_root or Path.cwd()).resolve())
                                    results.append({
                                        "file": str(rel_path).replace("\\", "/"),
                                        "line": line_num,
                                        "content": line.strip()[:200],
                                    })
                                    if len(results) >= max_matches:
                                        break
                    except (OSError, PermissionError):
                        continue
                    if len(results) >= max_matches:
                        break
                if len(results) >= max_matches:
                    break

            return ToolResult.ok(self.name, output={"query": query, "matches": results, "count": len(results)})
        except Exception as exc:
            return ToolResult.fail(self.name, f"Search text failed: {exc}")


class EditFileTool(BaseTool):
    """Applies targeted string replacements to a file (exact find & replace)."""

    name = "edit_file"
    description = "Apply a targeted edit (find and replace) to an existing file."
    permission_level = PermissionLevel.CONFIRM

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        self.workspace_root = workspace_root

    def execute(
        self,
        path: str,
        target_text: str,
        replacement_text: str,
        replace_all: bool = False,
        **kwargs: Any,
    ) -> ToolResult:
        if not target_text:
            return ToolResult.fail(self.name, "target_text cannot be empty.")

        try:
            file_path = _resolve_within_workspace(path, self.workspace_root)
            if not file_path.exists() or not file_path.is_file():
                return ToolResult.fail(self.name, f"File '{path}' does not exist or is not a file.")
            if _is_sensitive(file_path):
                return ToolResult.fail(self.name, f"Editing sensitive file '{path}' is forbidden.")

            original_content = file_path.read_text(encoding="utf-8")
            if target_text not in original_content:
                return ToolResult.fail(self.name, f"target_text not found in '{path}'.")

            count = original_content.count(target_text)
            if replace_all:
                new_content = original_content.replace(target_text, replacement_text)
                replacements_made = count
            else:
                new_content = original_content.replace(target_text, replacement_text, 1)
                replacements_made = 1

            # Produce unified diff
            diff = list(difflib.unified_diff(
                original_content.splitlines(keepends=True),
                new_content.splitlines(keepends=True),
                fromfile=f"a/{path}",
                tofile=f"b/{path}",
            ))

            file_path.write_text(new_content, encoding="utf-8")
            return ToolResult.ok(self.name, output={
                "path": str(path),
                "replacements_made": replacements_made,
                "diff": "".join(diff[:50]),
            })
        except Exception as exc:
            return ToolResult.fail(self.name, f"Edit file failed: {exc}")


class FileMetadataTool(BaseTool):
    """Inspects file metadata: size, permissions, line count, timestamps."""

    name = "file_metadata"
    description = "Inspect file metadata (size, line count, modified time, existence)."
    permission_level = PermissionLevel.SAFE

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        self.workspace_root = workspace_root

    def execute(self, path: str, **kwargs: Any) -> ToolResult:
        try:
            target = _resolve_within_workspace(path, self.workspace_root)
            if not target.exists():
                return ToolResult.ok(self.name, output={"exists": False, "path": str(path)})

            stat = target.stat()
            is_file = target.is_file()
            line_count = None
            if is_file and not _is_sensitive(target):
                try:
                    with open(target, "r", encoding="utf-8", errors="ignore") as f:
                        line_count = sum(1 for _ in f)
                except Exception:
                    pass

            return ToolResult.ok(self.name, output={
                "exists": True,
                "path": str(path),
                "is_file": is_file,
                "is_dir": target.is_dir(),
                "size_bytes": stat.st_size,
                "modified_time": stat.st_mtime,
                "line_count": line_count,
            })
        except Exception as exc:
            return ToolResult.fail(self.name, f"File metadata failed: {exc}")


# ---------------------------------------------------------------------------
# Terminal Execution Tool
# ---------------------------------------------------------------------------

class TerminalCommandTool(BaseTool):
    """Executes controlled commands in the workspace terminal."""

    name = "terminal_command"
    description = "Run a terminal/shell command inside the workspace (requires confirmation for destructive actions)."
    permission_level = PermissionLevel.CONFIRM

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        self.workspace_root = workspace_root

    def execute(
        self,
        command: str,
        timeout: float = 60.0,
        working_dir: Optional[str] = None,
        env_vars: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> ToolResult:
        if not command or not command.strip():
            return ToolResult.fail(self.name, "Command cannot be empty.")

        ws = Path(self.workspace_root or Path.cwd()).resolve()
        cwd = _resolve_within_workspace(working_dir, ws) if working_dir else ws

        try:
            import shlex
            args = shlex.split(command.strip(), posix=True)
        except Exception as exc:
            return ToolResult.fail(self.name, f"Invalid command: {exc}")
        if not args:
            return ToolResult.fail(self.name, "Command cannot be empty.")

        executable = Path(args[0]).name.lower()
        allowed = {"python", "python.exe", "python3", "python3.exe", "git", "git.exe", "pytest", "pytest.exe"}
        if executable not in allowed:
            return ToolResult.fail(
                self.name,
                f"Command blocked: executable '{args[0]}' is not in the development allowlist.",
            )

        forbidden_subcommands = {"rm", "rmdir", "del", "format", "shutdown", "taskkill", "stop-process"}
        if any(str(arg).lower().lstrip("-") in forbidden_subcommands for arg in args[1:]):
            return ToolResult.fail(self.name, "Destructive process or filesystem command blocked.")

        env = os.environ.copy()
        if env_vars:
            env.update(env_vars)

        t_start = time.monotonic()
        try:
            process = subprocess.Popen(
                args,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                shell=False,
            )
            try:
                stdout, stderr = process.communicate(timeout=max(1.0, timeout))
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate(timeout=2.0)
                elapsed = time.monotonic() - t_start
                return ToolResult.fail(
                    self.name,
                    f"Command timed out after {timeout:.1f}s.",
                )
            elapsed = time.monotonic() - t_start
            return ToolResult.ok(self.name, output={
                "command": args,
                "returncode": process.returncode,
                "stdout": stdout[:50000],
                "stderr": stderr[:50000],
                "elapsed_seconds": elapsed,
                "working_dir": str(cwd),
            })
        except subprocess.TimeoutExpired as exc:
            elapsed = time.monotonic() - t_start
            return ToolResult.fail(
                self.name,
                f"Command timed out after {timeout:.1f}s: {exc}",
            )
        except Exception as exc:
            return ToolResult.fail(self.name, f"Command execution error: {exc}")


# ---------------------------------------------------------------------------
# Git Integration Tools
# ---------------------------------------------------------------------------

class GitTool(BaseTool):
    """Executes controlled Git operations within workspace."""

    name = "git"
    description = "Inspect and manipulate git repository state (status, diff, log, branch, checkpoint)."
    permission_level = PermissionLevel.CONFIRM

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        self.workspace_root = workspace_root

    def _run_git(self, args: List[str]) -> subprocess.CompletedProcess:
        ws = Path(self.workspace_root or Path.cwd()).resolve()
        return subprocess.run(
            ["git"] + args,
            cwd=str(ws),
            capture_output=True,
            text=True,
            timeout=30.0,
        )

    def execute(self, action: str, **kwargs: Any) -> ToolResult:
        act = action.strip().lower()
        try:
            if act == "status":
                res = self._run_git(["status", "--short"])
                return ToolResult.ok(self.name, output={"action": "status", "output": res.stdout})

            elif act == "diff":
                path = kwargs.get("path")
                args = ["diff"]
                if path:
                    args.append(path)
                res = self._run_git(args)
                return ToolResult.ok(self.name, output={"action": "diff", "output": res.stdout[:30000]})

            elif act == "log":
                max_count = int(kwargs.get("limit", 5))
                res = self._run_git(["log", f"-n{max_count}", "--oneline"])
                return ToolResult.ok(self.name, output={"action": "log", "output": res.stdout})

            elif act == "branch":
                res = self._run_git(["branch", "--show-current"])
                return ToolResult.ok(self.name, output={"action": "branch", "current_branch": res.stdout.strip()})

            elif act == "create_branch":
                branch_name = kwargs.get("branch_name")
                if not branch_name:
                    return ToolResult.fail(self.name, "branch_name is required for create_branch.")
                res = self._run_git(["checkout", "-b", branch_name])
                if res.returncode != 0:
                    return ToolResult.fail(self.name, f"Failed to create branch: {res.stderr}")
                return ToolResult.ok(self.name, output={"action": "create_branch", "branch": branch_name})

            elif act == "checkpoint":
                return ToolResult.fail(
                    self.name,
                    "Automatic whole-workspace checkpoints are disabled. "
                    "Use an explicit approved file-level operation.",
                )

            else:
                return ToolResult.fail(self.name, f"Unsupported git action '{action}'.")
        except Exception as exc:
            return ToolResult.fail(self.name, f"Git operation failed: {exc}")


# ---------------------------------------------------------------------------
# Test Runner Tool
# ---------------------------------------------------------------------------

class TestRunnerTool(BaseTool):
    """Executes automated test suites (pytest or unittest) and reports results."""

    name = "test_runner"
    description = "Discover and run automated tests in the workspace."
    permission_level = PermissionLevel.SAFE

    def __init__(self, workspace_root: Optional[Union[str, Path]] = None) -> None:
        self.workspace_root = workspace_root

    def execute(
        self,
        test_path: Optional[str] = None,
        timeout: float = 180.0,
        **kwargs: Any,
    ) -> ToolResult:
        ws = Path(self.workspace_root or Path.cwd()).resolve()
        python_exe = str(ws / ".venv" / "Scripts" / "python.exe")
        if not Path(python_exe).exists():
            python_exe = sys.executable or "python"

        # If test_path is given, run that specific module/path, else discover
        if test_path:
            cmd = [python_exe, "-m", "unittest", test_path]
        else:
            tests_dir = ws / "tests"
            start_dir = "tests" if tests_dir.exists() else "."
            cmd = [python_exe, "-m", "unittest", "discover", "-s", start_dir]

        t_start = time.monotonic()
        try:
            res = subprocess.run(
                cmd,
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = time.monotonic() - t_start
            output = res.stdout + "\n" + res.stderr
            passed = (res.returncode == 0)
            return ToolResult.ok(self.name, output={
                "success": passed,
                "returncode": res.returncode,
                "output": output[:30000],
                "elapsed_seconds": elapsed,
            })
        except subprocess.TimeoutExpired:
            return ToolResult.fail(self.name, f"Tests timed out after {timeout:.1f}s.")
        except Exception as exc:
            return ToolResult.fail(self.name, f"Test execution failed: {exc}")
