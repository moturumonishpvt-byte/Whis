"""Application launching tools for Windows environment."""

from __future__ import annotations

import os
import ctypes
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from app.core.permissions import PermissionLevel
from app.tools.base import BaseTool, ToolResult

# Safe map of common Windows utilities to known binaries
COMMON_WINDOWS_APPS: Dict[str, str] = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "calculator": "calc.exe",
    "explorer": "explorer.exe",
    "mspaint": "mspaint.exe",
    "paint": "mspaint.exe",
}

# Forbidden shell injection patterns
SHELL_METACHARS_RE = re.compile(r"[&|;><`$\n\r]")


class LaunchApplicationTool(BaseTool):
    """Launches an application or executable safely without shell=True."""

    name = "launch_application"
    description = "Launch a local Windows application or executable (requires confirmation)."
    permission_level = PermissionLevel.CONFIRM

    def execute(
        self,
        name_or_path: str,
        arguments: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> ToolResult:
        if not name_or_path or not str(name_or_path).strip():
            return ToolResult.fail(self.name, "Application name or path cannot be empty.")

        clean_name = str(name_or_path).strip()

        # Reject any shell metacharacters in target name
        if SHELL_METACHARS_RE.search(clean_name):
            return ToolResult.fail(
                self.name,
                "Command contains forbidden shell metacharacters.",
            )

        # Resolve binary
        executable: Optional[str] = None
        lower_name = clean_name.lower().removesuffix(".exe")
        if lower_name in COMMON_WINDOWS_APPS:
            executable = COMMON_WINDOWS_APPS[lower_name]
        else:
            # Check if it exists as an explicit file or on PATH
            p = Path(clean_name)
            if p.is_file():
                executable = str(p.resolve())
            else:
                found = shutil.which(clean_name)
                if found:
                    executable = found

        if not executable:
            return ToolResult.fail(
                self.name,
                f"Application '{clean_name}' not found on system or PATH.",
            )

        # Sanitize arguments
        arg_list: List[str] = [executable]
        if arguments:
            for arg in arguments:
                s_arg = str(arg)
                if SHELL_METACHARS_RE.search(s_arg):
                    return ToolResult.fail(
                        self.name,
                        f"Argument contains forbidden shell metacharacters: {s_arg}",
                    )
                arg_list.append(s_arg)

        # Launch without shell=True
        try:
            proc = subprocess.Popen(
                arg_list,
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return ToolResult.ok(self.name, output={
                "executable": executable,
                "pid": proc.pid,
                "launched": True,
            })
        except Exception as exc:
            return ToolResult.fail(self.name, f"Failed to launch application '{executable}': {exc}")


class GetWindowsTool(BaseTool):
    """Lists visible Windows window titles and process identities."""

    name = "get_windows"
    description = "Discover visible application windows."
    permission_level = PermissionLevel.SAFE
    supported_operating_systems = ("Windows",)

    def execute(self, filter_name: Optional[str] = None, **kwargs: Any) -> ToolResult:
        if os.name != "nt":
            return ToolResult.fail(self.name, "Window discovery is only available on Windows.")
        try:
            import psutil

            windows: List[Dict[str, Any]] = []
            user32 = ctypes.windll.user32
            titles: List[tuple[int, str]] = []

            @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
            def enum_handler(hwnd, _lparam):
                if user32.IsWindowVisible(hwnd):
                    length = user32.GetWindowTextLengthW(hwnd)
                    if length:
                        buffer = ctypes.create_unicode_buffer(length + 1)
                        user32.GetWindowTextW(hwnd, buffer, length + 1)
                        title = buffer.value.strip()
                        if title:
                            titles.append((hwnd, title))
                return True

            user32.EnumWindows(enum_handler, 0)
            for hwnd, title in titles:
                if filter_name and filter_name.lower() not in title.lower():
                    continue
                pid = ctypes.c_ulong()
                user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
                process_name = None
                try:
                    process_name = psutil.Process(pid.value).name()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                windows.append({
                    "hwnd": hwnd,
                    "title": title,
                    "pid": pid.value,
                    "process_name": process_name,
                })
            return ToolResult.ok(self.name, output={"windows": windows, "count": len(windows)})
        except Exception as exc:
            return ToolResult.fail(self.name, f"Window discovery failed: {exc}")


class ActivateWindowTool(BaseTool):
    """Activate an existing visible window by HWND or title."""

    name = "activate_window"
    description = "Activate an existing Windows window (requires confirmation)."
    permission_level = PermissionLevel.CONFIRM
    supported_operating_systems = ("Windows",)

    def execute(
        self,
        hwnd: Optional[int] = None,
        title: Optional[str] = None,
        **kwargs: Any,
    ) -> ToolResult:
        if os.name != "nt":
            return ToolResult.fail(self.name, "Window activation is only available on Windows.")
        if hwnd is None and not title:
            return ToolResult.fail(self.name, "A hwnd or title is required.")
        try:
            import ctypes
            user32 = ctypes.windll.user32

            target_hwnd = int(hwnd) if hwnd is not None else 0
            if target_hwnd == 0 and title:
                target_hwnd = user32.FindWindowW(None, str(title))
                if not target_hwnd:
                    return ToolResult.fail(self.name, f"Window '{title}' was not found.")

            if not user32.IsWindow(target_hwnd):
                return ToolResult.fail(self.name, f"HWND {target_hwnd} is not a valid window.")

            if not user32.SetForegroundWindow(target_hwnd):
                return ToolResult.fail(self.name, f"Failed to activate HWND {target_hwnd}.")

            buffer = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(target_hwnd, buffer, 512)
            return ToolResult.ok(self.name, output={
                "hwnd": target_hwnd,
                "title": buffer.value,
                "activated": True,
            })
        except Exception as exc:
            return ToolResult.fail(self.name, f"Window activation failed: {exc}")
