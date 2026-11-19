"""Browser automation validation adapter for visual testing and inspection."""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, Optional, Union

from app.vision import VisionEngine

logger = logging.getLogger(__name__)

STANDARD_CHROME_PATHS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]
STANDARD_EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


class BrowserAutomationEngine:
    """Controls headless browser navigation and visual inspection for web tasks."""

    def __init__(
        self,
        vision_engine: Optional[VisionEngine] = None,
        use_server: bool = False,
    ) -> None:
        self.vision = vision_engine or VisionEngine()
        self.use_server = use_server
        self._browser_path: Optional[Path] = self._detect_browser_executable()

    def _detect_browser_executable(self) -> Optional[Path]:
        for p in STANDARD_CHROME_PATHS:
            if p.exists():
                return p
        for p in STANDARD_EDGE_PATHS:
            if p.exists():
                return p
        return None

    def is_available(self) -> bool:
        return self._browser_path is not None

    def capture_page_screenshot(
        self,
        url: str,
        output_png_path: Union[str, Path],
        window_size: str = "1280,800",
        timeout: float = 30.0,
    ) -> Dict[str, Any]:
        """Capture screenshot of a live web page using headless Chrome/Edge."""
        if not self._browser_path:
            return {
                "success": False,
                "error": "No compatible browser (Chrome/Edge) executable found on system.",
            }

        target_path = Path(output_png_path).resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(self._browser_path),
            "--headless=new",
            "--disable-gpu",
            f"--window-size={window_size}",
            f"--screenshot={str(target_path)}",
            url,
        ]

        t_start = time.monotonic()
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            elapsed = time.monotonic() - t_start
            if target_path.exists() and target_path.stat().st_size > 0:
                return {
                    "success": True,
                    "screenshot_path": str(target_path),
                    "url": url,
                    "elapsed_seconds": elapsed,
                    "file_size": target_path.stat().st_size,
                }
            return {
                "success": False,
                "error": f"Browser executed but screenshot was not created: {res.stderr}",
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": f"Browser navigation to '{url}' timed out."}
        except Exception as exc:
            return {"success": False, "error": f"Browser execution failed: {exc}"}

    def inspect_visual_page(
        self,
        screenshot_path: Union[str, Path],
        prompt: str = "Analyze this web page screenshot for visual defects or errors.",
    ) -> Dict[str, Any]:
        """Send captured screenshot to Qwen3-VL-4B vision model for visual assessment."""
        p = Path(screenshot_path)
        if not p.exists():
            return {"success": False, "error": f"Screenshot '{screenshot_path}' does not exist."}

        res = self.vision.understand_image(
            image_path=str(p),
            prompt=prompt,
            use_server=self.use_server,
        )
        return {
            "success": res.success,
            "analysis": res.text,
            "error": res.error,
        }
