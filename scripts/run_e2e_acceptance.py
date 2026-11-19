import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

# Create an isolated temporary test workspace
tmp_dir = tempfile.mkdtemp(prefix="whis_acceptance_workspace_")
ws = Path(tmp_dir).resolve()
print("Workspace created at:", ws)

# Create a sample setup
(ws / "README.md").write_text("# Test Project\n", encoding="utf-8")

# Start the server on a unique port
port = 7899
env = os.environ.copy()
env["WHIS_API_PORT"] = str(port)
proc = subprocess.Popen(
    [sys.executable, "-m", "app.api.server"],
    env=env,
    cwd=str(Path(".").resolve()),
)
print("Spawned server process:", proc.pid)
time.sleep(2)

try:
    # 1. Health check
    h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health").read())
    print("Health check:", h)
    assert h["status"] == "ok"

    # 2. Submit user objective
    objective = (
        "Inspect this workspace and identify its programming language and project structure.\n\n"
        "Create a file named whis_acceptance_test.py containing:\n\n"
        "def add_numbers(a, b):\n"
        "    return a + b\n\n"
        "Create a corresponding unit test file named test_whis_acceptance.py.\n\n"
        "Run the test using the project's Python interpreter.\n\n"
        "Do not modify or delete any existing files. Report the files created and the actual test results."
    )

    req_body = json.dumps({"objective": objective, "workspace": str(ws)}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/tasks",
        data=req_body,
        headers={"Content-Type": "application/json"},
    )
    submit_res = json.loads(urllib.request.urlopen(req).read())
    task_id = submit_res["task_id"]
    print("Task submitted:", task_id, "initial state:", submit_res.get("state"))

    # 3. Poll task status until complete or terminal
    deadline = time.time() + 300.0
    last_state = None
    detail = {}
    while time.time() < deadline:
        time.sleep(2)
        detail = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tasks/{task_id}").read())
        state = detail.get("state")
        if state != last_state:
            print("Task transition:", state)
            last_state = state
        if state in ("Completed", "Failed", "Cancelled"):
            break

    print("\n--- Final Task Summary ---")
    print("State:", detail.get("state"))
    print("Error:", detail.get("error"))
    print("Plan present:", detail.get("plan_json") is not None)

    # 4. Check files in workspace
    created_files = [f.name for f in ws.iterdir()]
    print("Files in test workspace:", created_files)

    if (ws / "whis_acceptance_test.py").exists():
        print("\nwhis_acceptance_test.py content:")
        print((ws / "whis_acceptance_test.py").read_text(encoding="utf-8"))

    if (ws / "test_whis_acceptance.py").exists():
        print("\ntest_whis_acceptance.py content:")
        print((ws / "test_whis_acceptance.py").read_text(encoding="utf-8"))

    # Verify acceptance criteria
    assert detail.get("state") == "Completed", f"Task did not complete successfully: {detail.get('error')}"
    assert (ws / "whis_acceptance_test.py").exists(), "whis_acceptance_test.py was not created!"
    assert (ws / "test_whis_acceptance.py").exists(), "test_whis_acceptance.py was not created!"
    print("\nALL ACCEPTANCE CRITERIA VERIFIED SUCCESSFULLY!")

finally:
    proc.terminate()
    proc.wait()
    print("Server process terminated.")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("Cleaned up temp workspace.")
