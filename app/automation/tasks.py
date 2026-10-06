"""Task representations for WHIS automation and scheduling."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import time
from typing import Any, Dict, Optional
import uuid


class TaskStatus(str, Enum):
    """Lifecycle status of a scheduled automation task."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


@dataclass
class ScheduledTask:
    """A persistent scheduled automation task."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    description: str = ""
    execution_time: float = 0.0  # Unix timestamp when due
    enabled: bool = True
    status: TaskStatus = TaskStatus.PENDING
    payload: Dict[str, Any] = field(default_factory=dict)
    result: Optional[Any] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)

    def is_due(self, now: Optional[float] = None) -> bool:
        """Check whether the task is eligible for execution at timestamp `now`."""
        current_time = now if now is not None else time.time()
        return (
            self.enabled
            and self.status == TaskStatus.PENDING
            and current_time >= self.execution_time
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert task to a JSON-serializable dictionary."""
        d = asdict(self)
        d["status"] = self.status.value if isinstance(self.status, TaskStatus) else str(self.status)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ScheduledTask:
        """Construct ScheduledTask from dictionary."""
        status_val = data.get("status", TaskStatus.PENDING)
        if isinstance(status_val, str):
            try:
                status_enum = TaskStatus(status_val)
            except ValueError:
                status_enum = TaskStatus.PENDING
        else:
            status_enum = status_val

        return cls(
            id=data.get("id", str(uuid.uuid4())),
            description=data.get("description", ""),
            execution_time=float(data.get("execution_time", 0.0)),
            enabled=bool(data.get("enabled", True)),
            status=status_enum,
            payload=dict(data.get("payload", {})),
            result=data.get("result"),
            error=data.get("error"),
            created_at=float(data.get("created_at", time.time())),
        )
