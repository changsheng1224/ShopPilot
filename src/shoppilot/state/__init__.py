"""Task-stack transitions and deterministic entity resolution."""

from shoppilot.state.entity_resolver import (
    AmbiguousResolution,
    BoundResolution,
    EntityResolver,
    ResolveRequest,
    UnresolvedResolution,
)
from shoppilot.state.task_stack import (
    CloseOutcome,
    ResumeOutcome,
    TaskStack,
    close_frame,
    push_frame,
    resume_frame,
)
from shoppilot.state.turn_stack import (
    Arrangement,
    absorb_completed,
    active_ids,
    arrange_turn,
    load_stack,
    read_events,
    stack_payload,
)

__all__ = [
    "Arrangement",
    "AmbiguousResolution",
    "BoundResolution",
    "CloseOutcome",
    "EntityResolver",
    "ResolveRequest",
    "ResumeOutcome",
    "TaskStack",
    "UnresolvedResolution",
    "absorb_completed",
    "active_ids",
    "arrange_turn",
    "close_frame",
    "load_stack",
    "push_frame",
    "read_events",
    "resume_frame",
    "stack_payload",
]
