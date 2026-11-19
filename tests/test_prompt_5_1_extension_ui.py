"""Targeted integration and regression tests for Prompt 5.1: Complete VSCodium Extension UI Repair."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import unittest

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
WHIS_AGENT_DIR = PROJECT_ROOT / "whis-agent"


class TestExtensionUIRepair(unittest.TestCase):
    """Verifies that the VSCodium extension sidebar UI architecture is completely repaired."""

    def test_01_package_json_view_declaration(self) -> None:
        """1. Verify package.json declares whis-sidebar and whis-panel webview."""
        pkg_file = WHIS_AGENT_DIR / "package.json"
        self.assertTrue(pkg_file.exists(), "package.json missing")
        with open(pkg_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        views_containers = data.get("contributes", {}).get("viewsContainers", {})
        activity_bar = views_containers.get("activitybar", [])
        sidebar = next((c for c in activity_bar if c.get("id") == "whis-sidebar"), None)
        self.assertIsNotNone(sidebar, "whis-sidebar activitybar container not declared")

        views = data.get("contributes", {}).get("views", {})
        whis_views = views.get("whis-sidebar", [])
        panel_view = next((v for v in whis_views if v.get("id") == "whis-panel"), None)
        self.assertIsNotNone(panel_view, "whis-panel view not declared in whis-sidebar")
        self.assertEqual(panel_view.get("type"), "webview", "whis-panel must be of type 'webview'")

    def test_02_typescript_compilation_succeeds(self) -> None:
        """2. Verify TypeScript extension compiles cleanly with zero errors."""
        res = subprocess.run(
            ["npm", "run", "compile"],
            cwd=str(WHIS_AGENT_DIR),
            capture_output=True,
            text=True,
            shell=True,
        )
        self.assertEqual(res.returncode, 0, f"TypeScript compile failed:\n{res.stdout}\n{res.stderr}")
        self.assertTrue((WHIS_AGENT_DIR / "out" / "extension.js").exists(), "extension.js not generated")
        self.assertTrue(
            (WHIS_AGENT_DIR / "out" / "panels" / "AgentViewProvider.js").exists(),
            "AgentViewProvider.js not generated",
        )

    def test_03_extension_registers_webview_view_provider(self) -> None:
        """3. Verify extension.ts registers WebviewViewProvider for 'whis-panel'."""
        ext_ts = (WHIS_AGENT_DIR / "src" / "extension.ts").read_text(encoding="utf-8")
        self.assertIn("registerWebviewViewProvider", ext_ts)
        self.assertIn("AgentViewProvider", ext_ts)
        self.assertIn("whis-panel", ext_ts)

    def test_04_agent_view_provider_architecture(self) -> None:
        """4. Verify AgentViewProvider implements WebviewViewProvider with workspace handling."""
        provider_ts = (WHIS_AGENT_DIR / "src" / "panels" / "AgentViewProvider.ts").read_text(encoding="utf-8")
        self.assertIn("implements vscode.WebviewViewProvider", provider_ts)
        self.assertIn('viewType = "whis-panel"', provider_ts)
        self.assertIn("resolveWebviewView", provider_ts)
        self.assertIn("media", provider_ts)
        self.assertIn("panel.html", provider_ts)
        self.assertIn("vscode.workspace.workspaceFolders", provider_ts)

    def test_05_panel_html_script_and_syntax(self) -> None:
        """5. Verify panel.html contains required UI controls and valid JavaScript syntax."""
        html_file = WHIS_AGENT_DIR / "media" / "panel.html"
        self.assertTrue(html_file.exists(), "panel.html missing")
        content = html_file.read_text(encoding="utf-8")

        # Required UI elements
        self.assertIn('id="statusDot"', content)
        self.assertIn('id="statusText"', content)
        self.assertIn('id="taskObjective"', content)
        self.assertIn('id="btnSubmit"', content)
        self.assertIn('Submit Task', content)
        self.assertIn('id="activeTaskCard"', content)
        self.assertIn('id="subtasksList"', content)

        # JavaScript syntax check via node
        node_script = """
const fs = require('fs');
const html = fs.readFileSync('whis-agent/media/panel.html', 'utf8');
const scriptMatch = html.match(/<script>([\\s\\S]*?)<\\/script>/);
if (!scriptMatch) process.exit(1);
const script = scriptMatch[1].replace('acquireVsCodeApi()', '{}');
new Function(script);
"""
        res = subprocess.run(
            ["node", "-e", node_script],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"panel.html script has syntax error:\n{res.stderr}")

    def test_06_panel_html_workspace_submission(self) -> None:
        """6. Verify panel.html submits task with workspace context."""
        content = (WHIS_AGENT_DIR / "media" / "panel.html").read_text(encoding="utf-8")
        self.assertIn("currentWorkspace", content)
        self.assertIn("workspace: currentWorkspace", content)
        self.assertIn("initContext", content)


if __name__ == "__main__":
    unittest.main()
