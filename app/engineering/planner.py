"""Structured task planning and requirements analysis for software engineering tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from app.agents.specialists import EngineeringDomain
from app.ai.router import ModelRouter
from app.engineering.intelligence import ProjectIntelligenceEngine

logger = logging.getLogger(__name__)


class TaskIntent(str, Enum):
    """The 6 fundamental engineering intent modes supported by WHIS."""

    ANALYSIS_ONLY = "ANALYSIS_ONLY"
    IMPLEMENTATION = "IMPLEMENTATION"
    DEBUGGING = "DEBUGGING"
    TESTING = "TESTING"
    REFACTORING = "REFACTORING"
    DOCUMENTATION = "DOCUMENTATION"


@dataclass
class EngineeringSubtask:
    """A discrete engineering subtask with dependencies and assigned specialist."""

    id: str
    title: str
    description: str
    assigned_specialist: str  # EngineeringDomain value
    model_role: str           # "coding", "agentic", "assistant", etc.
    dependencies: List[str] = field(default_factory=list)
    expected_files: List[str] = field(default_factory=list)
    action_type: str = "tool"  # "tool", "edit", "test", "command"
    status: str = "PENDING"   # PENDING, RUNNING, COMPLETED, FAILED, SKIPPED
    result: Any = None
    error: Optional[str] = None


@dataclass
class EngineeringPlan:
    """A comprehensive software engineering implementation plan."""

    task_id: str
    objective: str
    requirements: List[str]
    subtasks: List[EngineeringSubtask]
    acceptance_criteria: List[str]
    intent: TaskIntent = TaskIntent.IMPLEMENTATION
    risks: List[str] = field(default_factory=list)
    requires_approval: bool = False
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "objective": self.objective,
            "intent": self.intent.value,
            "requirements": self.requirements,
            "subtasks": [
                {
                    "id": s.id,
                    "title": s.title,
                    "description": s.description,
                    "assigned_specialist": s.assigned_specialist,
                    "model_role": s.model_role,
                    "dependencies": s.dependencies,
                    "expected_files": s.expected_files,
                    "action_type": s.action_type,
                    "status": s.status,
                    "error": s.error,
                }
                for s in self.subtasks
            ],
            "acceptance_criteria": self.acceptance_criteria,
            "risks": self.risks,
            "requires_approval": self.requires_approval,
            "created_at": self.created_at,
        }


class EngineeringPlanner:
    """Decomposes software tasks into structured implementation plans using project context."""

    def __init__(
        self,
        intelligence: ProjectIntelligenceEngine,
        model_router: Optional[ModelRouter] = None,
        use_server: bool = False,
    ) -> None:
        self.intelligence = intelligence
        self.router = model_router or ModelRouter()
        self.use_server = use_server

    @staticmethod
    def classify_intent(objective: str) -> TaskIntent:
        """Classify task objective into one of the 6 defined engineering modes."""
        lower = objective.lower()

        # Hard read-only / analysis constraints take immediate precedence
        read_only_patterns = (
            r"\b(?:do\s+not|don['’]?t|never|without)\s+(?:make\s+any\s+|make\s+)?(?:modify|modifying|change|changing|edit|editing|write|writing|delete|deleting)\b",
            r"\bread[\s\-_]?only\b",
            r"\banalysis[\s\-_]?only\b",
            r"\bdo\s+not\s+modify\s+any\s+files\b",
            r"\bno\s+(?:code\s+)?changes\b",
        )
        if any(re.search(p, lower) for p in read_only_patterns):
            return TaskIntent.ANALYSIS_ONLY

        # DEBUGGING (e.g. fixing bugs, defects, failing tests, errors)
        if any(re.search(rf"\b{w}\b", lower) for w in ("fix", "bug", "issue", "error", "defect", "reproduce", "failing", "traceback", "crash", "diagnose", "debug")):
            return TaskIntent.DEBUGGING

        # TESTING (e.g. running pytest, unittests, test suite)
        if any(re.search(rf"\b{w}\b", lower) for w in ("test", "tests", "pytest", "unittest", "test suite", "run test", "execute test", "verify test", "coverage")):
            if not any(re.search(rf"\b{w}\b", lower) for w in ("implement", "create", "add", "write code", "fix", "debug")):
                return TaskIntent.TESTING

        # REFACTORING
        if any(re.search(rf"\b{w}\b", lower) for w in ("refactor", "cleanup", "clean up", "restructure", "simplify", "reorganize", "optimize")):
            return TaskIntent.REFACTORING

        # DOCUMENTATION
        if any(re.search(rf"\b{w}\b", lower) for w in ("document", "documentation", "docstring", "readme", "comments", "guide", "docs", "changelog")):
            if not any(re.search(rf"\b{w}\b", lower) for w in ("endpoint", "backend service", "database schema", "feature implementation")):
                return TaskIntent.DOCUMENTATION

        # ANALYSIS_ONLY
        analysis_indicators = (
            "analyze", "analysis", "inspect", "investigate", "audit", "review",
            "explore", "survey", "identify", "understand", "overview",
            "structure", "architecture", "status", "profile", "find"
        )
        has_analysis = any(re.search(rf"\b{w}\b", lower) for w in analysis_indicators)
        modification_words = ("implement", "add", "create", "build", "write", "fix", "refactor", "update", "modify")
        has_modification = any(re.search(rf"\b{w}\b", lower) for w in modification_words)

        if has_analysis and not has_modification:
            return TaskIntent.ANALYSIS_ONLY

        return TaskIntent.IMPLEMENTATION

    def validate_plan(self, plan: EngineeringPlan) -> None:
        """Validate every subtask against original objective and safety constraints."""
        lower_obj = plan.objective.lower()
        read_only = (
            plan.intent == TaskIntent.ANALYSIS_ONLY
            or any(re.search(p, lower_obj) for p in (
                r"\b(?:do\s+not|don['’]?t|never|without)\s+(?:make\s+any\s+|make\s+)?(?:modify|modifying|change|changing|edit|editing|write|writing|delete|deleting)\b",
                r"\bread[\s\-_]?only\b",
                r"\banalysis[\s\-_]?only\b",
                r"\bdo\s+not\s+modify\s+any\s+files\b",
            ))
        )

        for subtask in plan.subtasks:
            if read_only and subtask.action_type in ("edit", "write"):
                raise ValueError(
                    f"Subtask '{subtask.id}' ({subtask.title}) specifies action_type='{subtask.action_type}' "
                    f"which contradicts explicit read-only constraint in objective: {plan.objective}"
                )

    def create_plan(self, task_id: str, objective: str) -> EngineeringPlan:
        """Analyze objective, inspect repository context, and build dependency-aware plan."""
        intent = self.classify_intent(objective)
        profile = self.intelligence.detect_project_profile()
        context_snippets = self.intelligence.semantic_search(objective, top_k=3)
        relevant_files = [s["file"] for s in context_snippets]

        subtasks: List[EngineeringSubtask] = []
        requirements = [f"Complete: {objective}"]
        acceptance_criteria: List[str] = []
        risks: List[str] = []

        if intent == TaskIntent.ANALYSIS_ONLY:
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_1",
                    title="Inspect repository structure and discover technologies",
                    description=f"Scan workspace directory structure, file hierarchy, and identify technologies/dependencies for: {objective}",
                    assigned_specialist=EngineeringDomain.COORDINATION.value,
                    model_role="agentic",
                    action_type="tool",
                    expected_files=relevant_files[:3],
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_2",
                    title="Analyze architecture, main modules, and implementation status",
                    description=f"Examine key components, modular boundaries, dependencies, and current status for: {objective}",
                    assigned_specialist=EngineeringDomain.ARCHITECTURE.value,
                    model_role="agentic",
                    dependencies=["subtask_1"],
                    action_type="tool",
                    expected_files=relevant_files[:3],
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_3",
                    title="Synthesize structured engineering analysis report",
                    description=f"Consolidate architecture, module analysis, and findings into a concise structured engineering report for: {objective}",
                    assigned_specialist=EngineeringDomain.COORDINATION.value,
                    model_role="assistant",
                    dependencies=["subtask_2"],
                    action_type="tool",
                )
            )
            acceptance_criteria.extend([
                "Structured engineering report produced.",
                "No workspace files modified, created, or deleted.",
            ])

        elif intent == TaskIntent.TESTING:
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_1",
                    title="Inspect test configuration and suites",
                    description=f"Discover and inspect test configuration, suites, and target test cases for: {objective}",
                    assigned_specialist=EngineeringDomain.TESTING_QA.value,
                    model_role="agentic",
                    action_type="tool",
                    expected_files=relevant_files[:3],
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_2",
                    title="Execute automated test runner and report results",
                    description=f"Run the automated test runner and report all test outcomes for: {objective}",
                    assigned_specialist=EngineeringDomain.TESTING_QA.value,
                    model_role="coding",
                    dependencies=["subtask_1"],
                    action_type="test",
                )
            )
            acceptance_criteria.extend([
                "Automated test runner executed.",
                "Source code preserved without modification.",
            ])

        elif intent == TaskIntent.DEBUGGING:
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_1",
                    title="Inspect error context and reproduce defect",
                    description=f"Inspect error logs, tracebacks, and context to isolate the defect for: {objective}",
                    assigned_specialist=EngineeringDomain.DEBUGGING_REFACTORING.value,
                    model_role="agentic",
                    action_type="tool",
                    expected_files=relevant_files[:3],
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_2",
                    title="Apply targeted defect fix",
                    description=f"Objective:\n{objective}\n\nApply the targeted fix to resolve the defect without unnecessary modifications.",
                    assigned_specialist=EngineeringDomain.DEBUGGING_REFACTORING.value,
                    model_role="coding",
                    dependencies=["subtask_1"],
                    expected_files=relevant_files[:2],
                    action_type="edit",
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_3",
                    title="Validate defect fix with automated test runner",
                    description=f"Execute tests to verify that the fix resolves the issue without regressions.",
                    assigned_specialist=EngineeringDomain.TESTING_QA.value,
                    model_role="coding",
                    dependencies=["subtask_2"],
                    action_type="test",
                )
            )
            acceptance_criteria.extend([
                "Targeted fix applied.",
                "Automated test verification passes.",
            ])

        elif intent == TaskIntent.REFACTORING:
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_1",
                    title="Inspect target code and dependency boundaries",
                    description=f"Analyze code structure, smell, and interface contracts before refactoring for: {objective}",
                    assigned_specialist=EngineeringDomain.DEBUGGING_REFACTORING.value,
                    model_role="agentic",
                    action_type="tool",
                    expected_files=relevant_files[:3],
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_2",
                    title="Apply refactoring preserving behavior",
                    description=f"Objective:\n{objective}\n\nRefactor the target code structure while preserving existing public contracts and behavior.",
                    assigned_specialist=EngineeringDomain.DEBUGGING_REFACTORING.value,
                    model_role="coding",
                    dependencies=["subtask_1"],
                    expected_files=relevant_files[:2],
                    action_type="edit",
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_3",
                    title="Validate refactoring against regression tests",
                    description="Run test suite to verify no behavior regressions were introduced.",
                    assigned_specialist=EngineeringDomain.TESTING_QA.value,
                    model_role="coding",
                    dependencies=["subtask_2"],
                    action_type="test",
                )
            )
            acceptance_criteria.extend([
                "Refactoring applied preserving existing interfaces.",
                "All regression tests pass.",
            ])

        elif intent == TaskIntent.DOCUMENTATION:
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_1",
                    title="Inspect code interfaces and existing documentation",
                    description=f"Inspect documentation, signatures, and module contracts for: {objective}",
                    assigned_specialist=EngineeringDomain.COORDINATION.value,
                    model_role="agentic",
                    action_type="tool",
                    expected_files=relevant_files[:3],
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_2",
                    title="Author or update documentation",
                    description=f"Objective:\n{objective}\n\nAuthor or update documentation files, guides, and docstrings as specified.",
                    assigned_specialist=EngineeringDomain.DOCUMENTATION.value,
                    model_role="assistant",
                    dependencies=["subtask_1"],
                    expected_files=relevant_files[:2],
                    action_type="edit",
                )
            )
            acceptance_criteria.append("Documentation updated and accurately reflects implementation.")

        else:  # IMPLEMENTATION
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_1",
                    title="Inspect repository context and plan interfaces",
                    description=f"Inspect relevant modules and design interfaces for: {objective}",
                    assigned_specialist=EngineeringDomain.COORDINATION.value,
                    model_role="agentic",
                    action_type="tool",
                    expected_files=relevant_files[:3],
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_2",
                    title="Implement requested software changes",
                    description=f"Objective:\n{objective}\n\nImplement the requested software changes, creating or editing source code files as required by the objective.",
                    assigned_specialist=(
                        EngineeringDomain.BACKEND.value
                        if any(w in objective.lower() for w in ("backend", "api", "python", "create a file", "def ", "add_numbers", "function", "class"))
                        else EngineeringDomain.FRONTEND.value
                        if "frontend" in objective.lower()
                        else EngineeringDomain.DEBUGGING_REFACTORING.value
                    ),
                    model_role="coding",
                    dependencies=["subtask_1"],
                    expected_files=relevant_files[:2],
                    action_type="edit",
                )
            )
            subtasks.append(
                EngineeringSubtask(
                    id="subtask_3",
                    title="Validate changes with automated test runner",
                    description="Execute relevant unit/integration tests to prevent regressions.",
                    assigned_specialist=EngineeringDomain.TESTING_QA.value,
                    model_role="coding",
                    dependencies=["subtask_2"],
                    action_type="test",
                )
            )
            acceptance_criteria.extend([
                "Source modifications pass linting/syntax checks.",
                "Automated test suite passes with exit code 0.",
            ])

        # Risk evaluation (checks for destructive requests while ignoring negated instructions like "do not delete")
        lower_obj = objective.lower()
        requires_approval = False
        if intent != TaskIntent.ANALYSIS_ONLY:
            for verb in ("delete", "drop", "overwrite", "format", "purge", "secret"):
                negated = re.search(rf"\b(?:do\s+not|don['’]?t|never|without|avoid)\s+(?:\w+\s+){{0,3}}{verb}\b", lower_obj)
                if re.search(rf"\b{verb}\b", lower_obj) and not negated:
                    risks.append("Task contains potentially destructive operations.")
                    requires_approval = True
                    break

        plan = EngineeringPlan(
            task_id=task_id,
            objective=objective,
            intent=intent,
            requirements=requirements,
            subtasks=subtasks,
            acceptance_criteria=acceptance_criteria,
            risks=risks,
            requires_approval=requires_approval,
        )

        self.validate_plan(plan)
        return plan
