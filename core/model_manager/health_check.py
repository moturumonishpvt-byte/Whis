"""Health check and readiness probing for llama.cpp servers."""

from __future__ import annotations

import logging
import socket
import time
from typing import Optional, Tuple
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Check if a TCP port is currently open and listening on host."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        try:
            result = s.connect_ex((host, port))
            return result == 0
        except Exception:
            return False


def check_server_health(
    host: str,
    port: int,
    endpoint: str = "/health",
    timeout: float = 1.0,
) -> Tuple[bool, Optional[int], Optional[str]]:
    """Check if the server HTTP endpoint responds with a 200 OK or valid status.
    
    llama-server provides /health which returns {"status": "ok"} or 200/503.
    """
    url = f"http://{host}:{port}{endpoint}"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status_code = response.status
            body = response.read().decode("utf-8", errors="replace")
            # 200 OK indicates ready; 503 during startup means loading
            is_ready = status_code == 200
            return is_ready, status_code, body
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace") if hasattr(e, "read") else ""
        return False, e.code, body
    except Exception as e:
        return False, None, str(e)


def wait_until_ready(
    host: str,
    port: int,
    endpoint: str = "/health",
    timeout: float = 30.0,
    poll_interval: float = 0.5,
    process_check_cb=None,
) -> bool:
    """Poll health endpoint until server returns HTTP 200 or timeout expires."""
    start_time = time.time()
    while time.time() - start_time < timeout:
        # If callback provided, check if the process died early
        if process_check_cb and not process_check_cb():
            return False

        ready, code, _ = check_server_health(host, port, endpoint, timeout=1.0)
        if ready:
            return True
        time.sleep(poll_interval)

    return False
