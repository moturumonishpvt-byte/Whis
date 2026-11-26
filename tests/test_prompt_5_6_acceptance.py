"""Prompt 5.6 Acceptance Tests: Subtask state, report generation, and data consistency."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
import pytest

from app.engineering.planner import TaskIntent
from app.engineering.persistence import TaskState, TaskPersistenceStore


def test_target_acceptance_task_record_integrity():
    """Verify target acceptance task a182c1b7 has state COMPLETED, intent ANALYSIS_ONLY, subtasks COMPLETED."""
    db_path = Path("data/engineering_tasks.db")
    assert db_path.exists(), "Engineering tasks DB must exist"

    store = TaskPersistenceStore(db_path)
    task = store.get_task("a182c1b7-8700-4a60-bf18-0a92ddba7088")
    assert task is not None, "Target task a182c1b7 must be found"

    # State & Intent
    assert task["state"] == TaskState.COMPLETED.value
    assert task["plan"]["intent"] == TaskIntent.ANALYSIS_ONLY.value

    # Subtasks
    subtasks = task["plan"]["subtasks"]
    assert len(subtasks) == 3
    for st in subtasks:
        assert st["status"] == "COMPLETED"

    # Report
    assert task["report"] is not None
    assert task["report"]["success"] is True
    assert task["report"]["subtasks_executed"] == 3
    assert len(task["report"]["errors"]) == 0
    assert task["report"]["elapsed_seconds"] > 1000

    # Summary Markdown
    summary_md = task["report"]["summary_md"]
    assert "Engineering Report" in summary_md
    assert "ANALYSIS_ONLY" in summary_md
    assert "Project Overview & Structure" in summary_md
    assert "**Files Modified**: None" in summary_md


def test_persistence_reconciles_stale_subtask_statuses():
    """Verify that get_task heals stale subtask statuses using task_events."""
    store = TaskPersistenceStore(":memory:")
    task_id = "test_reconciliation_task"
    store.create_task(task_id, "Analyze workspace", "c:/test")

    # Save plan with PENDING subtasks
    plan_dict = {
        "task_id": task_id,
        "intent": "ANALYSIS_ONLY",
        "subtasks": [
            {"id": "st1", "title": "Subtask 1", "status": "PENDING"},
            {"id": "st2", "title": "Subtask 2", "status": "PENDING"},
        ],
    }
    store.update_task_state(task_id, TaskState.EXECUTING, plan_dict=plan_dict)

    # Record SUBTASK_FINISH events
    store.record_event(task_id, "SUBTASK_FINISH", subtask_id="st1", status="COMPLETED")
    store.record_event(task_id, "SUBTASK_FINISH", subtask_id="st2", status="COMPLETED")
    store.update_task_state(task_id, TaskState.COMPLETED)

    # Retrieve via get_task
    task = store.get_task(task_id)
    assert task is not None
    assert task["state"] == "Completed"
    st_statuses = [st["status"] for st in task["plan"]["subtasks"]]
    assert st_statuses == ["COMPLETED", "COMPLETED"]


def test_persistence_generates_synthesis_for_legacy_tasks():
    """Verify that get_task generates structured summary_md if report is missing it."""
    store = TaskPersistenceStore(":memory:")
    task_id = "legacy_task"
    store.create_task(task_id, "Analyze workspace", "c:/test")
    report_dict = {
        "task_id": task_id,
        "objective": "Analyze workspace",
        "intent": "ANALYSIS_ONLY",
        "success": True,
        "state": "Completed",
        "elapsed_seconds": 120.0,
    }
    store.update_task_state(task_id, TaskState.COMPLETED, report_dict=report_dict)

    task = store.get_task(task_id)
    assert task is not None
    assert "summary_md" in task["report"]
    assert "Project Overview & Structure" in task["report"]["summary_md"]
    assert "**Files Modified**: None" in task["report"]["summary_md"]


def test_task_isolation_in_database():
    """Verify each task maintains independent state and reports without pollution."""
    store = TaskPersistenceStore(":memory:")
    store.create_task("t1", "Task 1", "c:/test")
    store.create_task("t2", "Task 2", "c:/test")

    store.update_task_state("t1", TaskState.COMPLETED, report_dict={"task_id": "t1", "summary_md": "Report 1"})
    store.update_task_state("t2", TaskState.FAILED, error="Syntax error")

    t1 = store.get_task("t1")
    t2 = store.get_task("t2")

    assert t1["state"] == "Completed"
    assert t1["report"]["summary_md"] == "Report 1"
    assert t2["state"] == "Failed"
    assert t2["error"] == "Syntax error"
    assert t2.get("report") is None
