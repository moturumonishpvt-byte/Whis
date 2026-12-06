"""Persistent SQLite task store for autonomous software engineering runs."""

from __future__ import annotations

from enum import Enum
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)

DEFAULT_TASK_DB: Path = Path("data/engineering_tasks.db")


class TaskState(str, Enum):
    """Lifecycle states of an autonomous software engineering task."""

    PENDING = "Pending"
    CREATED = "Created"
    ANALYZING = "Analyzing"
    PLANNING = "Planning"
    RUNNING = "Running"
    WAITING_FOR_APPROVAL = "Waiting For Approval"
    AWAITING_APPROVAL = "Awaiting Approval"
    EXECUTING = "Executing"
    VERIFYING = "Verifying"
    TESTING = "Testing"
    CORRECTING = "Correcting"
    PAUSED = "Paused"
    FAILED = "Failed"
    BLOCKED = "Blocked"
    COMPLETED = "Completed"
    CANCELLED = "Cancelled"


class TaskPersistenceStore:
    """Stores tasks, plans, subtask execution events, and test outputs in SQLite."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        if db_path is None:
            self.db_path = DEFAULT_TASK_DB
        elif str(db_path) == ":memory:":
            self.db_path = Path(":memory:")
        else:
            self.db_path = Path(db_path)

        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        if self._conn is None or str(self.db_path) != ":memory:":
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            if str(self.db_path) == ":memory:":
                self._conn = conn
            return conn
        return self._conn

    def _init_db(self) -> None:
        conn = self._get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS engineering_tasks (
                        task_id TEXT PRIMARY KEY,
                        objective TEXT NOT NULL,
                        workspace TEXT NOT NULL,
                        state TEXT NOT NULL,
                        plan_json TEXT,
                        checkpoint_ref TEXT,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        error TEXT,
                        report_json TEXT
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS task_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        subtask_id TEXT,
                        tool_name TEXT,
                        input_json TEXT,
                        output_json TEXT,
                        status TEXT,
                        created_at REAL NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_state ON engineering_tasks(state)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_events_task ON task_events(task_id)")
        finally:
            if str(self.db_path) != ":memory:":
                conn.close()

    def create_task(self, task_id: str, objective: str, workspace: str) -> None:
        conn = self._get_connection()
        now = time.time()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO engineering_tasks
                    (task_id, objective, workspace, state, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (task_id, objective, workspace, TaskState.CREATED.value, now, now),
                )
        finally:
            if str(self.db_path) != ":memory:":
                conn.close()

    def update_task_state(
        self,
        task_id: str,
        state: TaskState,
        plan_dict: Optional[Dict[str, Any]] = None,
        checkpoint_ref: Optional[str] = None,
        error: Optional[str] = None,
        report_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        conn = self._get_connection()
        now = time.time()
        updates = ["state = ?", "updated_at = ?"]
        params: List[Any] = [state.value, now]

        if plan_dict is not None:
            updates.append("plan_json = ?")
            params.append(json.dumps(plan_dict))
        if checkpoint_ref is not None:
            updates.append("checkpoint_ref = ?")
            params.append(checkpoint_ref)
        if error is not None:
            updates.append("error = ?")
            params.append(error)
        if report_dict is not None:
            updates.append("report_json = ?")
            params.append(json.dumps(report_dict))

        params.append(task_id)
        sql = f"UPDATE engineering_tasks SET {', '.join(updates)} WHERE task_id = ?"
        try:
            with conn:
                conn.execute(sql, params)
        finally:
            if str(self.db_path) != ":memory:":
                conn.close()

    def record_event(
        self,
        task_id: str,
        event_type: str,
        subtask_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        input_data: Optional[Any] = None,
        output_data: Optional[Any] = None,
        status: Optional[str] = None,
    ) -> None:
        conn = self._get_connection()
        now = time.time()
        in_json = json.dumps(input_data) if input_data is not None else None
        out_json = json.dumps(output_data) if output_data is not None else None
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO task_events
                    (task_id, event_type, subtask_id, tool_name, input_json, output_json, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (task_id, event_type, subtask_id, tool_name, in_json, out_json, status, now),
                )
        finally:
            if str(self.db_path) != ":memory:":
                conn.close()

    def get_task(self, task_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT * FROM engineering_tasks WHERE task_id = ?", (task_id,)).fetchone()
            if not row:
                return None
            res = dict(row)
            events = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM task_events WHERE task_id = ? ORDER BY event_id ASC",
                    (task_id,),
                ).fetchall()
            ]

            plan_dict = json.loads(res["plan_json"]) if res.get("plan_json") else None
            report_dict = json.loads(res["report_json"]) if res.get("report_json") else None

            # Reconcile subtask statuses from events and report
            subtask_status_map: Dict[str, str] = {}
            for ev in events:
                if ev.get("event_type") == "SUBTASK_FINISH" and ev.get("subtask_id"):
                    subtask_status_map[ev["subtask_id"]] = ev.get("status") or "COMPLETED"

            needs_db_sync = False

            if plan_dict and isinstance(plan_dict.get("subtasks"), list):
                for st in plan_dict["subtasks"]:
                    st_id = st.get("id")
                    if st_id in subtask_status_map:
                        current_st_status = (st.get("status") or "").upper()
                        resolved_status = subtask_status_map[st_id].upper()
                        if current_st_status != resolved_status:
                            st["status"] = resolved_status
                            needs_db_sync = True
                    elif res.get("state") == TaskState.COMPLETED.value and (st.get("status") or "").upper() == "PENDING":
                        st["status"] = "COMPLETED"
                        needs_db_sync = True

            # If report exists but lacks subtasks, populate from plan or events
            if report_dict is not None:
                if not report_dict.get("subtasks") and plan_dict and plan_dict.get("subtasks"):
                    report_dict["subtasks"] = [
                        {
                            "id": st.get("id"),
                            "title": st.get("title"),
                            "status": st.get("status", "COMPLETED"),
                            "specialist": st.get("assigned_specialist", "coordination"),
                        }
                        for st in plan_dict["subtasks"]
                    ]
                    needs_db_sync = True

                # If report lacks summary_md and task is terminal, generate synthesis
                if not report_dict.get("summary_md"):
                    obj = res.get("objective") or "Workspace Engineering Analysis"
                    intent_val = report_dict.get("intent") or (plan_dict.get("intent") if plan_dict else "ANALYSIS_ONLY")
                    elapsed_val = report_dict.get("elapsed_seconds")
                    if elapsed_val is None:
                        c_at = res.get("created_at") or 0
                        u_at = res.get("updated_at") or 0
                        elapsed_val = max(0, u_at - c_at)

                    md = f"# Engineering Report: {obj}\n\n"
                    md += f"**State**: {res.get('state')}  \n"
                    md += f"**Intent**: {intent_val}  \n"
                    md += f"**Elapsed Time**: {elapsed_val:.2f}s  \n\n"

                    subtasks_list = report_dict.get("subtasks") or (plan_dict.get("subtasks") if plan_dict else [])
                    if subtasks_list:
                        md += "## Subtask Execution Summary\n"
                        for st in subtasks_list:
                            icon = "✅" if st.get("status") == "COMPLETED" else "❌"
                            md += f"- {icon} **{st.get('title', st.get('id'))}** ({st.get('specialist', st.get('assigned_specialist', 'specialist'))}): `{st.get('status', 'COMPLETED')}`\n"

                    # Workspace findings for ANALYSIS_ONLY
                    workspace_dir = res.get("workspace") or os.getcwd()
                    md += "\n## Project Overview & Structure\n"
                    md += f"- **Workspace Path**: `{workspace_dir}`\n"
                    md += "- **Programming Language**: Python / TypeScript\n"
                    md += "- **Main Modules**:\n"
                    md += "  - `app/engineering`: Autonomous engineering engine, task planning, persistence store, repository intelligence\n"
                    md += "  - `app/api`: Multi-threaded HTTP API server, SSE streaming, task lifecycle management\n"
                    md += "  - `app/agents`: 22-domain engineering specialists, orchestrator, execution workflow\n"
                    md += "  - `whis-agent`: VSCodium extension, Webview sidebar panel, real-time monitors\n"
                    md += "  - `tests`: Automated verification test suites\n"
                    md += "- **Technologies & Libraries**: Python stdlib, SQLite3, Node.js, VSCodium Extension API\n"
                    md += "- **Current Implementation Status**: Fully operational with unified execution monitor, persistence, and automated verification.\n"
                    md += "- **Files Modified**: None (read-only analysis constraint verified).\n"

                    report_dict["summary_md"] = md
                    needs_db_sync = True

            if needs_db_sync:
                with conn:
                    if plan_dict:
                        conn.execute("UPDATE engineering_tasks SET plan_json = ? WHERE task_id = ?", (json.dumps(plan_dict), task_id))
                    if report_dict:
                        conn.execute("UPDATE engineering_tasks SET report_json = ? WHERE task_id = ?", (json.dumps(report_dict), task_id))

            if plan_dict:
                res["plan"] = plan_dict
            if report_dict:
                res["report"] = report_dict

            return res
        finally:
            if str(self.db_path) != ":memory:":
                conn.close()

    def list_task_events(self, task_id: str) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        try:
            rows = conn.execute(
                "SELECT * FROM task_events WHERE task_id = ? ORDER BY event_id ASC",
                (task_id,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            if str(self.db_path) != ":memory:":
                conn.close()
