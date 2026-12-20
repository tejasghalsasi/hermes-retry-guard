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
    r"503 service unavailable|network is unreachable|could not resolve host|"
    # 504 counts only as an HTTP/status code, never as a bare digit substring
    # ("line 1504", "5040", or an ordinary "line 504: ok" file line must not
    # arm the guard). The word "interrupted" is matched only as a whole word,
    # so "uninterrupted" is not an uncertain outcome.
    r"\bhttp(?:/\d(?:\.\d)?)?(?:[_\s-]*(?:status(?:[_\s-]?code)?|error|response))?"
    r"[\s:=#\"'()\-]*504\b|"
    r"\b(?:status(?:[_\s-]?code)?|http[_\s-]?(?:status(?:[_\s-]?code)?|code)|"
    r"(?:error|response)(?:[_\s-]?code)?)[\s:=#\"'()\-]*504\b|"
    r"\b504\b\s*(?:gateway\s*time-?out|bad\s+gateway)\b|"
    r"\b(?:gateway\s+time-?out|bad\s+gateway)\b[\s:(\-]*504\b|"
    r"\binterrupted\b"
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
    "interrupted",
)
_NAME_STRIP_RE = re.compile(r"[^a-z0-9]+")

_BLOCK_MESSAGE = (
    "The previous identical call ended in an uncertain outcome and may have taken "
    "effect; verify the current state by reading it back or change the arguments "
    "before retrying."
)

# (session_id, task_id, tool_name, canonical_args) ->
#     {"status": "uncertain" | "warned", "ts": float, "arm_seq": int}
_state: dict[tuple[str, str, str, str], dict[str, Any]] = {}
# (session_id, task_id, tool_name, tool_call_id) ->
#     {"pre_key": state key | None, "pre_seq": int | None, "posted": bool, "ts": float}
_calls: dict[tuple[str, str, str, str], dict[str, Any]] = {}
# Monotonic ordering token assigned under _lock to every pre_tool_call and every
# uncertain-arm event. Lets a clean post tell whether its call started before or
# after the uncertainty it might clear, even when timestamps are equal.
_seq = 0
_lock = threading.Lock()


def _next_seq_locked() -> int:
    global _seq
    _seq += 1
    return _seq


def _reset_state() -> None:
    """Clear all in-memory state (used by tests)."""
    global _seq
    with _lock:
        _state.clear()
        _calls.clear()
        _seq = 0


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


def _scope_of(session_id: Any, task_id: Any) -> tuple[str, str]:
    """Return the (session, task) scope that isolates state between concurrent calls."""
    return (_normalize_signal(session_id).strip(), _normalize_signal(task_id).strip())


def _scoped_key(
    tool_name: Any, args: Any, session_id: Any, task_id: Any
) -> Optional[tuple[str, str, str, str]]:
    """Build the state key for one tool call, including its session/task scope."""
    base = _make_key(tool_name, args)
    if base is None:
        return None
    session, task = _scope_of(session_id, task_id)
    return (session, task, base[0], base[1])


def _call_key(
    session_id: Any, task_id: Any, tool_name: Any, tool_call_id: Any
) -> Optional[tuple[str, str, str, str]]:
    """Build the per-call correlation key, or None when no call id is available.

    The tool name is part of the key so a (synthetic) tool_call_id reused for two
    different tools cannot correlate one tool's post to the other tool's pre.
    """
    call_id = _normalize_signal(tool_call_id)
    if not call_id:
        return None
    session, task = _scope_of(session_id, task_id)
    return (session, task, _normalize_signal(tool_name), call_id)


def _prune_locked(now: float) -> None:
    stale = [k for k, v in _state.items() if now - v["ts"] > WINDOW_SECONDS]
    for k in stale:
        del _state[k]
    # Drop settled call correlations once they age out; unposted records stay until
    # the bounded-capacity eviction so a long-running call keeps its pre/post link.
    stale_calls = [k for k, v in _calls.items() if v.get("posted") and now - v["ts"] > WINDOW_SECONDS]
    for k in stale_calls:
        del _calls[k]


def _evict_oldest_locked() -> None:
    while len(_state) > MAX_ENTRIES:
        oldest = min(_state, key=lambda k: _state[k]["ts"])
        del _state[oldest]


def _evict_oldest_call_locked() -> None:
    while len(_calls) > MAX_ENTRIES:
        oldest = min(_calls, key=lambda k: _calls[k]["ts"])
        del _calls[oldest]


def _on_pre_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    task_id: str = "",
    session_id: Any = "",
    tool_call_id: Any = "",
    **_: Any,
) -> Optional[dict[str, str]]:
    """Block one retry of a call whose previous identical run was uncertain.

    Never raises: pre_tool_call hooks fail closed on exception, so every error
    degrades to allowing the call.
    """
    try:
        key = _scoped_key(tool_name, args, session_id, task_id)
        if key is None:
            return None
        now = time.time()
        with _lock:
            _prune_locked(now)
            entry = _state.get(key)
            if entry is not None and entry["status"] == "uncertain" and now - entry["ts"] <= WINDOW_SECONDS:
                entry["status"] = "warned"
                return {"action": "block", "message": _BLOCK_MESSAGE}
            # Remember the args the model actually called with; core may coerce or
            # rewrite them before dispatching and pass the final shape to post_tool_call.
            call_key = _call_key(session_id, task_id, tool_name, tool_call_id)
            if call_key is not None:
                call: Optional[dict[str, Any]] = _calls.get(call_key)
                if call is None:
                    call = {"pre_key": None, "pre_seq": None, "posted": False, "ts": now}
                    _calls[call_key] = call
                call["pre_key"] = key
                call["pre_seq"] = _next_seq_locked()
                call["posted"] = False
                call["ts"] = now
                _evict_oldest_call_locked()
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
    session_id: Any = "",
    tool_call_id: Any = "",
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
        key = _scoped_key(tool_name, args, session_id, task_id)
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
        call_key = _call_key(session_id, task_id, tool_name, tool_call_id)
        with _lock:
            _prune_locked(now)
            effective_key: tuple[str, str, str, str] = key
            call: Optional[dict[str, Any]] = None
            if call_key is not None:
                call = _calls.get(call_key)
                if call is not None and call["posted"]:
                    return
                if call is None:
                    call = {"pre_key": None, "pre_seq": None, "posted": False, "ts": now}
                    _calls[call_key] = call
                    _evict_oldest_call_locked()
                call["posted"] = True
                call["ts"] = now
                if call["pre_key"] is not None:
                    effective_key = call["pre_key"]
            if uncertain:
                _state[effective_key] = {
                    "status": "uncertain",
                    "ts": now,
                    "arm_seq": _next_seq_locked(),
                }
                _evict_oldest_locked()
            else:
                entry = _state.get(effective_key)
                if entry is None:
                    return
                # Core runs identical calls from one assistant message in
                # parallel. A sibling whose pre_tool_call happened before the
                # uncertain record was armed is not a verification of that
                # outcome, so its clean result must not clear the record. Only
                # a call that started after the arm (or a post with no observed
                # pre, preserving the old clear-on-clean behavior) clears it.
                call_pre_seq = call.get("pre_seq") if call is not None else None
                if call_pre_seq is not None and call_pre_seq < entry.get("arm_seq", -1):
                    return
                del _state[effective_key]
    except Exception:
        return


def register(ctx) -> None:
    """Register the pre/post tool-call hooks."""
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
