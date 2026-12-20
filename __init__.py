"""hermes-retry-guard — guard against blind retries after uncertain tool outcomes.

Watches ``post_tool_call`` for results that look like an uncertain outcome
(timeout, connection reset, 5xx gateway error, ...), plus the observer
contract's structured signals (``status="timeout"``, an in-flight
cancellation). When the same tool is then called again with identical
arguments within ``WINDOW_SECONDS``, ``pre_tool_call`` blocks it once with a
directive to verify state first. A second attempt is always allowed so the
agent is never trapped.

Upstream emits ``post_tool_call`` for blocked and cancelled calls too, with
``status``, ``error_type``, ``error_message`` and ``cancellation`` fields. A
blocked call, or a cancellation whose ``phase`` is ``"not_started"``, never
reached its tool and is ignored here so it can neither arm the guard nor
clear a live uncertain record.
"""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Any, Optional

# No config_schema / env vars in v0.1 — module-level constants only.
WINDOW_SECONDS = 120.0
MAX_ENTRIES = 512

UNCERTAIN_PATTERN = (
    r"timed out|timeout|timedout|etimedout|connection reset|connection aborted|"
    r"connection closed|broken pipe|econnreset|socket hang up|gateway timeout|"
    r"502 bad gateway|503 service unavailable|504|network is unreachable|"
    r"could not resolve host|interrupted"
)
_UNCERTAIN_RE = re.compile(UNCERTAIN_PATTERN, re.IGNORECASE)

_BLOCK_MESSAGE = (
    "The previous identical call ended in an uncertain outcome and may have taken "
    "effect; verify the current state by reading it back or change the arguments "
    "before retrying."
)

# (tool_name, canonical_args) -> {"status": "uncertain" | "warned", "ts": float}
_state: dict[tuple[str, str], dict[str, Any]] = {}
_lock = threading.Lock()


def _reset_state() -> None:
    """Clear all in-memory state (used by tests)."""
    with _lock:
        _state.clear()


def _make_key(tool_name: Any, args: Any) -> Optional[tuple[str, str]]:
    """Build a stable key for (tool_name, args). Returns None if args cannot be keyed."""
    if not isinstance(tool_name, str) or not isinstance(args, dict):
        return None
    try:
        canonical = json.dumps(args, sort_keys=True, separators=(",", ":"))
    except Exception:
        try:
            canonical = repr(args)
        except Exception:
            return None
    return (tool_name, canonical)


def _prune_locked(now: float) -> None:
    stale = [k for k, v in _state.items() if now - v["ts"] > WINDOW_SECONDS]
    for k in stale:
        del _state[k]


def _evict_oldest_locked() -> None:
    while len(_state) > MAX_ENTRIES:
        oldest = min(_state, key=lambda k: _state[k]["ts"])
        del _state[oldest]


def _on_pre_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    task_id: str = "",
    **_: Any,
) -> Optional[dict[str, str]]:
    """Block one retry of a call whose previous identical run was uncertain.

    Never raises: pre_tool_call hooks fail closed on exception, so every error
    degrades to allowing the call.
    """
    try:
        key = _make_key(tool_name, args)
        if key is None:
            return None
        now = time.time()
        with _lock:
            _prune_locked(now)
            entry = _state.get(key)
            if entry is None:
                return None
            if entry["status"] == "uncertain" and now - entry["ts"] <= WINDOW_SECONDS:
                entry["status"] = "warned"
                return {"action": "block", "message": _BLOCK_MESSAGE}
            return None
    except Exception:
        return None


def _on_post_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    result: Any = "",
    task_id: str = "",
    duration_ms: Any = 0,
    status: Any = None,
    error_type: Any = None,
    error_message: Any = None,
    cancellation: Any = None,
    **_: Any,
) -> None:
    """Record uncertain outcomes; clear the entry on a definitive result.

    Upstream also fires ``post_tool_call`` on blocked and cancelled paths.
    ``status="blocked"`` and ``cancellation={"phase": "not_started"}`` mean
    the tool never ran, so those calls are ignored: they neither arm the
    guard nor clear an existing uncertain record.
    """
    try:
        key = _make_key(tool_name, args)
        if key is None:
            return
        if status == "blocked":
            return
        cancel_phase = cancellation.get("phase") if isinstance(cancellation, dict) else None
        if cancel_phase == "not_started":
            return
        try:
            text = result if isinstance(result, str) else str(result)
        except Exception:
            return
        if isinstance(error_message, str) and error_message:
            text = f"{text}\n{error_message}"
        if isinstance(error_type, str) and error_type:
            text = f"{text}\n{error_type}"
        # Structured outcomes the observer contract exposes even when the
        # result wording differs from the text heuristic (e.g. a mid-tool
        # cancel whose result only says "Tool execution cancelled.").
        uncertain = status == "timeout" or cancel_phase == "in_flight" or bool(_UNCERTAIN_RE.search(text))
        now = time.time()
        with _lock:
            _prune_locked(now)
            if uncertain:
                _state[key] = {"status": "uncertain", "ts": now}
                _evict_oldest_locked()
            else:
                _state.pop(key, None)
    except Exception:
        return


def register(ctx) -> None:
    """Register the pre/post tool-call hooks."""
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
