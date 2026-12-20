"""hermes-retry-guard — guard against blind retries after uncertain tool outcomes.

Watches ``post_tool_call`` for results that look like an uncertain outcome
(timeout, connection reset, 5xx gateway error, ...), plus the observer
contract's structured signals (``status="timeout"``, an in-flight
cancellation, or a timeout/connection-family ``status``/``error_type`` name).
``status``/``error_type`` may be strings or enum-like objects and are
normalized before comparison. When the same tool is then called again with identical
arguments within ``WINDOW_SECONDS``, ``pre_tool_call`` blocks it once with a
directive to verify state first. A second attempt is always allowed so the
agent is never trapped.

Upstream emits ``post_tool_call`` for blocked, cancelled, and invalid-argument
calls too, with ``status``, ``error_type``, ``error_message`` and
``cancellation`` fields. A blocked call, an ``invalid_tool_arguments`` parse
failure, or a cancellation whose ``phase`` is ``"not_started"`` never reached
its tool and is ignored here so it can neither arm the guard nor clear a live
uncertain record.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Mapping
from typing import Any, Optional

# No config_schema / env vars in v0.1 — module-level constants only.
WINDOW_SECONDS = 120.0
MAX_ENTRIES = 512

UNCERTAIN_PATTERN = (
    r"timed out|timeout|timedout|etimedout|deadline exceeded|connection reset|"
    r"connection aborted|connection closed|closed connection|broken pipe|"
    r"econnreset|socket hang up|gateway timeout|502 bad gateway|"
    r"503 service unavailable|504|network is unreachable|"
    r"could not resolve host|interrupted"
)
_UNCERTAIN_RE = re.compile(UNCERTAIN_PATTERN, re.IGNORECASE)

# Structured status / error_type names (already lowercased and stripped of
# spaces, underscores, dots, ...) that mean the call may have acted.
_STRUCTURED_UNCERTAIN_FAMILIES = (
    "timeout",
    "timedout",
    "deadlineexceeded",
    "connectionreset",
    "connectionaborted",
    "connectionerror",
    "brokenpipe",
    "disconnected",
    "sockettimeout",
    "readtimeout",
    "connecttimeout",
    "threadmissingresult",
)
_NAME_STRIP_RE = re.compile(r"[^a-z0-9]+")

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


def _normalize_signal(value: Any) -> str:
    """Stringify a status/error_type that may be a str or an enum-like object."""
    if value is None:
        return ""
    try:
        value = getattr(value, "value", value)
    except Exception:
        return ""
    if value is None:
        return ""
    try:
        return str(value)
    except Exception:
        return ""


def _normalize_name(value: Any) -> str:
    """Lowercase and strip non-alphanumerics for structured-name matching."""
    return _NAME_STRIP_RE.sub("", _normalize_signal(value).lower())


def _is_structured_uncertain(status_name: str, error_type_name: str) -> bool:
    """True when a normalized status or error_type names an uncertain family."""
    for candidate in (status_name, error_type_name):
        if candidate and any(token in candidate for token in _STRUCTURED_UNCERTAIN_FAMILIES):
            return True
    return False


def _cancellation_phase(cancellation: Any) -> str:
    """Return the normalized cancellation phase from a dict/Mapping or object shape."""
    if cancellation is None:
        return ""
    phase: Any
    if isinstance(cancellation, Mapping):
        try:
            phase = cancellation.get("phase")
        except Exception:
            return ""
    else:
        try:
            phase = getattr(cancellation, "phase", None)
        except Exception:
            return ""
        if phase is None:
            # Tolerate an enum-like wrapper or a bare phase string such as
            # "in_flight" / "not_started" passed in place of the dict.
            phase = cancellation
    return _normalize_signal(phase).strip().lower()


def _canonical_fallback(value: Any, seen: Optional[set[int]] = None) -> str:
    """Deterministic string form for args ``json.dumps`` cannot serialize.

    Handles sets (whose repr depends on insertion/hash-table layout), cycles,
    and non-JSON dict keys (mixed/tuple keys make ``sort_keys`` raise) with an
    explicit key order and cycle marker so equal args keep the same key.
    """
    if seen is None:
        seen = set()
    if isinstance(value, dict):
        if id(value) in seen:
            return "<cycle>"
        next_seen = seen | {id(value)}
        items = sorted(
            (_canonical_fallback(k, next_seen), _canonical_fallback(v, next_seen))
            for k, v in value.items()
        )
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    if isinstance(value, (list, tuple)):
        if id(value) in seen:
            return "<cycle>"
        next_seen = seen | {id(value)}
        body = ",".join(_canonical_fallback(item, next_seen) for item in value)
        return f"[{body}]" if isinstance(value, list) else f"({body})"
    if isinstance(value, (set, frozenset)):
        if id(value) in seen:
            return "<cycle>"
        next_seen = seen | {id(value)}
        items = sorted(_canonical_fallback(item, next_seen) for item in value)
        return "set(" + ",".join(items) + ")"
    return repr(value)


def _make_key(tool_name: Any, args: Any) -> Optional[tuple[str, str]]:
    """Build a stable key for (tool_name, args). Returns None if args cannot be keyed."""
    if not isinstance(tool_name, str) or not isinstance(args, dict):
        return None
    try:
        canonical = json.dumps(args, sort_keys=True, separators=(",", ":"))
    except Exception:
        try:
            canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), default=_canonical_fallback)
        except Exception:
            try:
                canonical = _canonical_fallback(args)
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

    Upstream also fires ``post_tool_call`` on blocked, cancelled, and
    invalid-argument paths. ``status="blocked"``, an ``invalid_tool_arguments``
    error, and ``cancellation={"phase": "not_started"}`` mean the tool never
    ran, so those calls are ignored: they neither arm the guard nor clear an
    existing uncertain record.
    """
    try:
        key = _make_key(tool_name, args)
        if key is None:
            return
        status_str = _normalize_signal(status)
        status_l = status_str.strip().lower()
        if status_l == "blocked":
            return
        cancel_phase = _cancellation_phase(cancellation)
        if cancel_phase == "not_started":
            return
        error_type_str = _normalize_signal(error_type)
        # Emitted with status="error" when the model's arguments failed JSON
        # parsing: the tool was never dispatched, so it must not arm or clear.
        if _normalize_name(error_type_str) == "invalidtoolarguments":
            return
        text_parts: list[str] = []
        result_readable = True
        try:
            text_parts.append(result if isinstance(result, str) else str(result))
        except Exception:
            result_readable = False
        if isinstance(error_message, str) and error_message:
            text_parts.append(error_message)
        if error_type_str:
            text_parts.append(error_type_str)
        text = "\n".join(text_parts)
        # Structured outcomes the observer contract exposes even when the
        # result wording differs from the text heuristic (e.g. a mid-tool
        # cancel whose result only says "Tool execution cancelled.", or an
        # error_type like TimeoutError / ConnectionResetError / socket.timeout).
        uncertain = (
            status_l == "timeout"
            or cancel_phase == "in_flight"
            or _is_structured_uncertain(_normalize_name(status_str), _normalize_name(error_type_str))
            or bool(_UNCERTAIN_RE.search(text))
        )
        if not uncertain and not result_readable:
            # A result we cannot stringify tells us nothing; never clear a
            # live uncertain record on it, but still honor structured signals.
            return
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
