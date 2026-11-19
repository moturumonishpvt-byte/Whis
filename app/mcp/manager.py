"""Model Context Protocol (MCP) client and server lifecycle integration for WHIS.

Provides protocol-compatible JSON-RPC transport over stdio for local MCP servers,
discovering exposed tools and wrapping them dynamically into WHIS BaseTool instances.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Union

from app.core.exceptions import WHISError
from app.core.permissions import PermissionLevel
from app.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class MCPError(WHISError):
    """Base exception for Model Context Protocol integration errors."""


class MCPServerConfig:
    """Configuration for an external or local MCP server."""

    def __init__(
        self,
        name: str,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.name = name
        self.command = command
        self.args = args or []
        self.env = env or {}
        self.cwd = cwd
        self.timeout = timeout


class MCPClient:
    """JSON-RPC 2.0 stdio client for an MCP server process."""

    def __init__(self, config: MCPServerConfig) -> None:
        self.config = config
        self.process: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._request_id = 0

    def start(self) -> None:
        """Start the MCP server subprocess."""
        if self.process and self.process.poll() is None:
            return

        cmd = [self.config.command] + self.config.args
        try:
            self.process = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=self.config.cwd,
                text=True,
                bufsize=1,
            )
            logger.info("Started MCP server '%s' (PID %s)", self.config.name, self.process.pid)
            # Initialize handshake
            self._initialize()
        except Exception as exc:
            raise MCPError(f"Failed to start MCP server '{self.config.name}': {exc}") from exc

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def call_rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Send a JSON-RPC request and wait for the response."""
        with self._lock:
            if not self.process or self.process.poll() is not None:
                raise MCPError(f"MCP server '{self.config.name}' is not running.")

            req_id = self._next_id()
            payload = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
                "params": params or {},
            }
            try:
                line = json.dumps(payload) + "\n"
                self.process.stdin.write(line)
                self.process.stdin.flush()

                # Read response line
                raw_resp = self.process.stdout.readline()
                if not raw_resp:
                    raise MCPError(f"Empty response from MCP server '{self.config.name}'.")

                data = json.loads(raw_resp)
                if "error" in data:
                    err = data["error"]
                    raise MCPError(f"MCP server error ({err.get('code')}): {err.get('message')}")
                return data.get("result", {})
            except Exception as exc:
                raise MCPError(f"RPC communication failed with '{self.config.name}': {exc}") from exc

    def _initialize(self) -> None:
        """Perform MCP initialize protocol handshake."""
        res = self.call_rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "clientInfo": {"name": "WHIS", "version": "1.0"},
            },
        )
        logger.debug("MCP '%s' initialized: %s", self.config.name, res)

    def list_tools(self) -> List[Dict[str, Any]]:
        """Discover tools exposed by the MCP server."""
        res = self.call_rpc("tools/list", {})
        return res.get("tools", [])

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Invoke a tool through the MCP server."""
        res = self.call_rpc(
            "tools/call",
            {"name": tool_name, "arguments": arguments},
        )
        return res

    def close(self) -> None:
        """Safely terminate the MCP server subprocess."""
        with self._lock:
            if self.process:
                try:
                    self.process.terminate()
                    self.process.wait(timeout=2.0)
                except Exception:
                    self.process.kill()
                finally:
                    self.process = None
                logger.info("Closed MCP server '%s'.", self.config.name)


class MCPToolWrapper(BaseTool):
    """Wraps an MCP server tool as a native WHIS BaseTool."""

    def __init__(
        self,
        client: MCPClient,
        tool_name: str,
        description: str,
        input_schema: Dict[str, Any],
        permission_level: PermissionLevel = PermissionLevel.SAFE,
    ) -> None:
        self.client = client
        self.name = f"mcp_{client.config.name}_{tool_name}"
        self.remote_name = tool_name
        self.description = description
        self.input_schema = input_schema
        self.permission_level = permission_level

    def execute(self, **kwargs: Any) -> ToolResult:
        try:
            res = self.client.call_tool(self.remote_name, kwargs)
            return ToolResult.ok(self.name, output=res)
        except Exception as exc:
            return ToolResult.fail(self.name, f"MCP tool execution failed: {exc}")


class MCPManager:
    """Manages MCP server registrations, connections, and tool exports."""

    def __init__(self) -> None:
        self._servers: Dict[str, MCPServerConfig] = {}
        self._clients: Dict[str, MCPClient] = {}

    def register_server(self, config: MCPServerConfig) -> None:
        self._servers[config.name] = config

    def connect_server(self, name: str) -> MCPClient:
        if name not in self._servers:
            raise MCPError(f"Server '{name}' is not registered.")
        if name not in self._clients:
            client = MCPClient(self._servers[name])
            client.start()
            self._clients[name] = client
        return self._clients[name]

    def export_tools(self, name: str) -> List[BaseTool]:
        """Connect to server, discover tools, and export them as WHIS BaseTools."""
        client = self.connect_server(name)
        remote_tools = client.list_tools()
        tools = []
        for rt in remote_tools:
            tool_name = rt.get("name", "unnamed")
            desc = rt.get("description", "MCP Tool")
            schema = rt.get("inputSchema", {})
            tools.append(MCPToolWrapper(client, tool_name, desc, schema))
        return tools

    def disconnect_all(self) -> None:
        for client in self._clients.values():
            client.close()
        self._clients.clear()
