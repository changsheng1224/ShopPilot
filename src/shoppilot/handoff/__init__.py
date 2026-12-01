"""Session ownership, handoff triggers and desk packages."""

from shoppilot.handoff.ownership import (
    append_session_message,
    claim_session,
    ensure_session,
    release_to_ai,
    require_ai_active,
    resolve_session,
    transition_to_pending_handoff,
)
from shoppilot.handoff.package import build_and_save_handoff_package
from shoppilot.handoff.triggers import HandoffTrigger, evaluate_handoff_trigger

__all__ = [
    "HandoffTrigger",
    "append_session_message",
    "build_and_save_handoff_package",
    "claim_session",
    "ensure_session",
    "evaluate_handoff_trigger",
    "release_to_ai",
    "require_ai_active",
    "resolve_session",
    "transition_to_pending_handoff",
]
