"""Edge-case and contract regression tests for hermes-retry-guard.

Complements tests/test_retry_guard.py without modifying it. Focuses on the
Hermes plugin-hook contract at origin/main (pre_tool_call/post_tool_call
payload shapes), structured-name matching edges, cancellation shapes that are
not plain dicts, text-heuristic/record-clearing behavior, warned/expiry logic,
MAX_ENTRIES eviction, non-JSON args, args=None, and thread safety.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import threading
from datetime import datetime
from types import MappingProxyType, SimpleNamespace
from typing import NamedTuple

import pytest

PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_plugin():
    name = "hermes_retry_guard_edges"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name,
        PLUGIN_ROOT / "__init__.py",
        submodule_search_locations=[str(PLUGIN_ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


plugin = _load_plugin()


@pytest.fixture(autouse=True)
def clean_state():
    plugin._reset_state()
    yield
    plugin._reset_state()


def _args(command="curl https://example.test"):
    return {"command": command}


def _pre(tool="terminal", args=None, task_id="t1", **extra):
    return plugin._on_pre_tool_call(
        tool_name=tool,
        args=args if args is not None else {"command": "ls"},
        task_id=task_id,
        **extra,
    )


def _post(tool="terminal", args=None, result="", task_id="t1", duration_ms=5, **extra):
    return plugin._on_post_tool_call(
        tool_name=tool,
        args=args if args is not None else {"command": "ls"},
        result=result,
        task_id=task_id,
        duration_ms=duration_ms,
        **extra,
    )


class _EnumLike:
    def __init__(self, value):
        self.value = value


class _BadStr:
    def __str__(self):
        raise ValueError("unprintable")


class _BadValue:
    @property
    def value(self):
        raise RuntimeError("boom")

    def __str__(self):
        return "timeout"


class _BadRepr:
    def __repr__(self):
        raise ValueError("no repr")


# ---------------------------------------------------------------------------
# Structured status / error_type name matching
# ---------------------------------------------------------------------------


def test_status_error_alone_does_not_arm():
    _post(args=_args(), result="{}", status="error", error_type=None, error_message=None)
    assert _pre(args=_args()) is None


@pytest.mark.parametrize(
    "error_type",
    [
        "TimeoutError",
        "socket.timeout",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "BrokenPipeError",
        "ConnectionError",
        "ReadTimeout",
        "ConnectTimeout",
        "httpx.ReadTimeout",
        "asyncio.TimeoutError",
        "TIMEDOUT",
        "Timeout Error",
    ],
)
def test_structured_error_type_names_arm_with_clean_result(error_type):
    _post(args=_args(), result="{}", status="error", error_type=error_type)
    assert _pre(args=_args())["action"] == "block"


def test_structured_enum_like_values_are_normalized():
    _post(
        args=_args(),
        result="{}",
        status=_EnumLike(" error "),
        error_type=_EnumLike("ConnectionResetError"),
    )
    assert _pre(args=_args())["action"] == "block"


def test_timeout_status_with_whitespace_and_case_arms():
    _post(args=_args(), result="{}", status="  TiMeOuT ")
    assert _pre(args=_args())["action"] == "block"


def test_blocked_status_with_whitespace_beats_timeout_text_and_error_type():
    _post(
        args=_args(),
        result="timed out",
        status=" BLOCKED ",
        error_type="TimeoutError",
        error_message="timed out",
    )
    assert _pre(args=_args()) is None


def test_timeout_status_with_not_started_phase_is_ignored():
    _post(
        args=_args(),
        result="{}",
        status="timeout",
        error_type="tool_timeout",
        cancellation={"issuer": "timeout", "phase": "not_started"},
    )
    assert _pre(args=_args()) is None


def test_error_type_with_raising_value_attribute_does_not_raise_or_arm():
    _post(args=_args(), result="{}", status="error", error_type=_BadValue())
    assert _pre(args=_args()) is None


def test_non_timeout_structured_names_do_not_arm():
    for error_type in (
        "tool_error",
        "plugin_block",
        "guardrail_block",
        "invalid_tool_arguments",
        "keyboard_interrupt",
        "user_interrupt",
    ):
        plugin._reset_state()
        _post(args=_args(), result="{}", status="error", error_type=error_type)
        assert _pre(args=_args()) is None, error_type


@pytest.mark.parametrize(
    "error_type",
    [
        "DeadlineExceeded",
        "_PeerResponseDeadlineExceeded",
        "thread_missing_result",
        "RemoteDisconnected",
        "ServerDisconnectedError",
    ],
)
def test_deadline_disconnect_and_missing_result_error_types_arm(error_type):
    _post(args=_args(), result="{}", status="error", error_type=error_type)
    assert _pre(args=_args())["action"] == "block", error_type


def test_deadline_and_closed_connection_text_arms_without_structured_name():
    _post(
        args={"k": "deadline"},
        result='{"error": "rpc error: code = DeadlineExceeded desc = context deadline exceeded"}',
        status="error",
        error_type="tool_error",
    )
    assert _pre(args={"k": "deadline"})["action"] == "block"
    _post(
        args={"k": "closed"},
        result="Remote end closed connection without response",
        status="error",
        error_type="tool_error",
    )
    assert _pre(args={"k": "closed"})["action"] == "block"


def test_normalize_signal_and_name_never_raise():
    assert plugin._normalize_signal(None) == ""
    assert plugin._normalize_signal("timeout") == "timeout"
    assert plugin._normalize_signal(_EnumLike("timeout")) == "timeout"
    assert plugin._normalize_signal(_BadValue()) == ""
    assert plugin._normalize_signal(_BadStr()) == ""
    assert plugin._normalize_name("Timeout_Error") == "timeouterror"


# ---------------------------------------------------------------------------
# Text heuristic, unreadable results, and record clearing
# ---------------------------------------------------------------------------


def test_unreadable_result_still_arms_on_status_timeout():
    _post(args=_args(), result=_BadStr(), status="timeout")
    assert _pre(args=_args())["action"] == "block"


def test_unreadable_result_still_arms_on_structured_error_type():
    _post(args=_args(), result=_BadStr(), status="error", error_type="ConnectionResetError")
    assert _pre(args=_args())["action"] == "block"


def test_unreadable_result_still_scans_error_message():
    _post(args=_args(), result=_BadStr(), status="error", error_message="request timed out")
    assert _pre(args=_args())["action"] == "block"


def test_unreadable_clean_result_does_not_clear_live_record():
    _post(args=_args(), result="operation timed out")
    _post(
        args=_args(),
        result=_BadStr(),
        status="error",
        error_type="ValueError",
        error_message="bad input",
    )
    assert _pre(args=_args())["action"] == "block"


def test_clean_result_clears_warned_record():
    _post(args=_args(), result="connection reset")
    assert _pre(args=_args())["action"] == "block"
    _post(args=_args(), result='{"ok": true}', status="ok")
    assert _pre(args=_args()) is None
    assert plugin._state == {}


def test_non_string_error_message_is_ignored_without_raising():
    _post(args=_args(), result="{}", status="error", error_type="ValueError", error_message=object())
    assert _pre(args=_args()) is None


def test_invalid_tool_arguments_post_never_arms_or_clears_live_record():
    # agent/tool_executor.py emits this with status="error" and args={} when
    # the model's arguments failed JSON parsing: the tool never ran.
    invalid_text = (
        '{"error": "Invalid tool arguments", "message": "Tool arguments must '
        'be a valid JSON object; tool was not executed."}'
    )
    _post(
        args={},
        result=invalid_text,
        status="error",
        error_type="invalid_tool_arguments",
        error_message="Tool arguments must be a valid JSON object",
    )
    assert _pre(args={}) is None

    plugin._reset_state()
    _post(args={}, result="operation timed out")
    _post(
        args={},
        result='{"error": "Invalid tool arguments"}',
        status="error",
        error_type="invalid_tool_arguments",
        error_message="Tool arguments must be a valid JSON object",
    )
    assert _pre(args={})["action"] == "block"


# ---------------------------------------------------------------------------
# Cancellation shapes that are not plain dicts
# ---------------------------------------------------------------------------


def test_mappingproxy_in_flight_cancellation_arms_with_generic_result():
    _post(
        args=_args(),
        result="Tool execution cancelled.",
        status="cancelled",
        cancellation=MappingProxyType({"issuer": "user", "phase": "in_flight"}),
    )
    assert _pre(args=_args())["action"] == "block"


def test_mappingproxy_not_started_cancellation_ignores_timeout_text():
    _post(
        args=_args(),
        result="timed out",
        status="cancelled",
        cancellation=MappingProxyType({"issuer": "user", "phase": "not_started"}),
    )
    assert _pre(args=_args()) is None


def test_mappingproxy_not_started_cancellation_does_not_clear_live_record():
    _post(args=_args(), result="operation timed out")
    _post(
        args=_args(),
        result="Tool execution cancelled.",
        status="cancelled",
        cancellation=MappingProxyType({"issuer": "user", "phase": "not_started"}),
    )
    assert _pre(args=_args())["action"] == "block"


def test_mappingproxy_in_flight_cancellation_preserves_live_record():
    _post(args=_args(), result="operation timed out")
    _post(
        args=_args(),
        result="Tool execution cancelled.",
        status="cancelled",
        cancellation=MappingProxyType({"issuer": "user", "phase": "in_flight"}),
    )
    assert _pre(args=_args())["action"] == "block"


class _CancelTuple(NamedTuple):
    issuer: str
    phase: str


def test_phase_attribute_and_bare_string_cancellation_shapes():
    _post(
        args=_args(),
        result="Tool execution cancelled.",
        status="cancelled",
        cancellation=SimpleNamespace(issuer="user", phase="in_flight"),
    )
    assert _pre(args=_args())["action"] == "block"

    plugin._reset_state()
    _post(
        args=_args(),
        result="timed out",
        status="cancelled",
        cancellation=SimpleNamespace(issuer="user", phase="not_started"),
    )
    assert _pre(args=_args()) is None

    plugin._reset_state()
    _post(
        args=_args(),
        result="Tool execution cancelled.",
        status="cancelled",
        cancellation=_CancelTuple("user", "in_flight"),
    )
    assert _pre(args=_args())["action"] == "block"

    plugin._reset_state()
    _post(args=_args(), result="Tool execution cancelled.", status="cancelled", cancellation="in_flight")
    assert _pre(args=_args())["action"] == "block"

    plugin._reset_state()
    _post(args=_args(), result="timed out", status="cancelled", cancellation="not_started")
    assert _pre(args=_args()) is None

    plugin._reset_state()
    _post(
        args=_args(),
        result="Tool execution cancelled.",
        status="cancelled",
        cancellation=_EnumLike("in_flight"),
    )
    assert _pre(args=_args())["action"] == "block"


def test_weird_cancellation_shapes_do_not_raise():
    for bad in ([], ["in_flight"], 123, object(), {"phase": object()}, {"phase": _BadStr()}):
        plugin._reset_state()
        _post(args=_args(), result="{}", status="cancelled", cancellation=bad)
        _pre(args=_args())


# ---------------------------------------------------------------------------
# Warned state / expiry logic
# ---------------------------------------------------------------------------


def test_second_retry_allowed_and_rearms_on_new_uncertain_outcome():
    _post(args=_args(), result="timeout")
    assert _pre(args=_args())["action"] == "block"
    assert _pre(args=_args()) is None
    _post(args=_args(), result="timeout")
    assert _pre(args=_args())["action"] == "block"


def test_warned_record_allowed_until_expiry_then_pruned(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(plugin.time, "time", lambda: now["t"])
    _post(args=_args(), result="timeout")
    assert _pre(args=_args())["action"] == "block"
    now["t"] += plugin.WINDOW_SECONDS - 0.001
    assert _pre(args=_args()) is None
    now["t"] += 0.002
    assert _pre(args=_args()) is None
    assert plugin._state == {}


def test_exact_window_boundary_inclusive_then_pruned(monkeypatch):
    now = {"t": 2000.0}
    monkeypatch.setattr(plugin.time, "time", lambda: now["t"])
    _post(args={"k": "edge"}, result="timeout")
    now["t"] += plugin.WINDOW_SECONDS
    assert _pre(args={"k": "edge"})["action"] == "block"
    # the warned entry is allowed at the exact boundary too
    assert _pre(args={"k": "edge"}) is None
    now["t"] += 0.001
    assert _pre(args={"k": "edge"}) is None
    assert plugin._state == {}


def test_prune_removes_expired_entries_on_post(monkeypatch):
    now = {"t": 3000.0}
    monkeypatch.setattr(plugin.time, "time", lambda: now["t"])
    for i in range(5):
        now["t"] += 1
        _post(args={"i": i}, result="timeout")
    assert len(plugin._state) == 5
    now["t"] += plugin.WINDOW_SECONDS + 1
    _post(args={"fresh": True}, result="ok")
    assert len(plugin._state) == 0


# ---------------------------------------------------------------------------
# MAX_ENTRIES eviction
# ---------------------------------------------------------------------------


def test_max_entries_evicts_oldest_and_keeps_cap(monkeypatch):
    now = {"t": 4000.0}
    monkeypatch.setattr(plugin.time, "time", lambda: now["t"])
    for i in range(plugin.MAX_ENTRIES):
        now["t"] += 0.01
        _post(args={"i": i}, result="timeout")
    assert len(plugin._state) == plugin.MAX_ENTRIES
    assert _pre(args={"i": 0})["action"] == "block"
    now["t"] += 0.01
    _post(args={"new": 1}, result="timeout")
    assert len(plugin._state) <= plugin.MAX_ENTRIES
    assert _pre(args={"i": 0}) is None  # oldest (warned) entry evicted
    assert _pre(args={"new": 1})["action"] == "block"


def test_rewriting_existing_record_does_not_evict_other_entries(monkeypatch):
    now = {"t": 5000.0}
    monkeypatch.setattr(plugin.time, "time", lambda: now["t"])
    for i in range(plugin.MAX_ENTRIES):
        now["t"] += 0.01
        _post(args={"i": i}, result="timeout")
    now["t"] += 0.01
    _post(args={"i": 0}, result="timeout")
    assert len(plugin._state) == plugin.MAX_ENTRIES
    assert _pre(args={"i": 0})["action"] == "block"
    assert _pre(args={"i": 1})["action"] == "block"


def test_clean_post_frees_capacity(monkeypatch):
    now = {"t": 6000.0}
    monkeypatch.setattr(plugin.time, "time", lambda: now["t"])
    for i in range(plugin.MAX_ENTRIES):
        now["t"] += 0.01
        _post(args={"i": i}, result="timeout")
    now["t"] += 0.01
    _post(args={"i": 1}, result="ok")
    assert len(plugin._state) == plugin.MAX_ENTRIES - 1
    now["t"] += 0.01
    _post(args={"new": True}, result="timeout")
    assert len(plugin._state) == plugin.MAX_ENTRIES
    assert _pre(args={"i": 0})["action"] == "block"


# ---------------------------------------------------------------------------
# Non-JSON args, args=None, and canonical key stability
# ---------------------------------------------------------------------------


class _HashCollide:
    def __init__(self, n):
        self.n = n

    def __hash__(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, _HashCollide) and self.n == other.n

    def __repr__(self):
        return f"H({self.n})"


def _circular(order):
    d = {}
    for key in order:
        d[key] = 1
    d["self"] = d
    return d


def test_datetime_args_key_is_order_independent():
    a = {"b": datetime(2026, 12, 20, 7, 0, 0), "a": 1}
    b = {"a": 1, "b": datetime(2026, 12, 20, 7, 0, 0)}
    assert plugin._make_key("terminal", a) == plugin._make_key("terminal", b)
    _post(args=a, result="timeout")
    assert _pre(args=b)["action"] == "block"


def test_equal_sets_with_different_repr_share_key_and_block_retry():
    s1 = {_HashCollide(1), _HashCollide(2), _HashCollide(3)}
    s2 = {_HashCollide(3), _HashCollide(2), _HashCollide(1)}
    assert s1 == s2
    assert repr(s1) != repr(s2)  # guards the regression premise
    assert plugin._make_key("terminal", {"s": s1}) == plugin._make_key("terminal", {"s": s2})
    _post(args={"s": s1}, result="timeout")
    assert _pre(args={"s": s2})["action"] == "block"


def test_circular_args_key_ignores_insertion_order():
    a, b = _circular(["a", "b"]), _circular(["b", "a"])
    assert plugin._make_key("terminal", {"d": a}) == plugin._make_key("terminal", {"d": b})
    _post(args={"d": a}, result="operation timed out")
    assert _pre(args={"d": b})["action"] == "block"


def test_non_string_dict_keys_fallback_is_order_independent():
    a = {1: "a", "b": "c"}
    b = {"b": "c", 1: "a"}
    assert plugin._make_key("terminal", a) == plugin._make_key("terminal", b)
    _post(args=a, result="operation timed out")
    assert _pre(args=b)["action"] == "block"


def test_tuple_dict_key_fallback_is_order_independent():
    a = {("x", 1): "v", "b": 2}
    b = {"b": 2, ("x", 1): "v"}
    assert plugin._make_key("terminal", a) == plugin._make_key("terminal", b)


def test_circular_args_with_unreprable_value_do_not_raise():
    circular = {"bad": _BadRepr()}
    circular["self"] = circular
    assert plugin._make_key("terminal", circular) is None
    plugin._on_post_tool_call(tool_name="terminal", args=circular, result="timeout")
    assert plugin._on_pre_tool_call(tool_name="terminal", args=circular) is None


def test_args_none_is_unkeyable_while_empty_dict_is_keyed():
    assert plugin._on_post_tool_call(tool_name="terminal", args=None, result="timeout") is None
    assert plugin._on_pre_tool_call(tool_name="terminal", args=None) is None
    plugin._reset_state()
    plugin._on_post_tool_call(tool_name="terminal", args={}, result="timeout")
    assert plugin._on_pre_tool_call(tool_name="terminal", args={})["action"] == "block"


def test_non_dict_args_are_ignored_in_both_hooks():
    for bad in (None, ["x"], "x", 3, ("x",), {1, 2}):
        assert plugin._on_pre_tool_call(tool_name="terminal", args=bad) is None
        plugin._on_post_tool_call(tool_name="terminal", args=bad, result="timeout")
    assert plugin._state == {}


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------


def test_concurrent_pre_warns_exactly_once():
    args = {"command": "curl"}
    _post(args=args, result="timed out")
    barrier = threading.Barrier(8)
    lock = threading.Lock()
    results = []

    def worker():
        barrier.wait()
        resp = plugin._on_pre_tool_call(tool_name="terminal", args=dict(args), task_id="t1")
        with lock:
            results.append(resp)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    blocks = [r for r in results if isinstance(r, dict)]
    assert len(blocks) == 1
    assert blocks[0]["action"] == "block"
    assert len(results) == 8


def test_concurrent_posts_keep_state_bounded_and_consistent():
    errors = []
    barrier = threading.Barrier(6)

    def worker(base):
        try:
            barrier.wait()
            for i in range(plugin.MAX_ENTRIES // 3 + 25):
                args = {"worker": base, "i": i}
                plugin._on_post_tool_call(tool_name="terminal", args=args, result="timeout")
                plugin._on_post_tool_call(tool_name="terminal", args=args, result="ok")
        except Exception as exc:  # pragma: no cover - failure surfaces in assertion
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(plugin._state) <= plugin.MAX_ENTRIES


# ---------------------------------------------------------------------------
# Upstream hook payload contract
# ---------------------------------------------------------------------------


def test_upstream_payload_kwargs_are_tolerated_and_block_retry():
    args = {"command": "curl https://example.test"}
    ids = {
        "session_id": "s-1",
        "conversation_id": "c-1",
        "tool_call_id": "tc-1",
        "turn_id": "turn-1",
        "api_request_id": "req-1",
        "middleware_trace": [],
        "telemetry_schema_version": "hermes.observer.v1",
    }
    _post(
        args=args,
        result="{}",
        status=_EnumLike("timeout"),
        error_type="tool_timeout",
        error_message="deadline",
        cancellation={"issuer": "timeout", "phase": "in_flight"},
        **ids,
    )
    resp = _pre(args=args, **ids)
    assert resp == {"action": "block", "message": plugin._BLOCK_MESSAGE}
    assert (
        _post(
            args=args,
            result=resp["message"],
            status="blocked",
            error_type="plugin_block",
            error_message=resp["message"],
            **ids,
        )
        is None
    )


def test_result_non_string_shapes_are_scanned():
    _post(args={"x": 1}, result=b"operation timed out")
    assert _pre(args={"x": 1})["action"] == "block"
    plugin._reset_state()
    _post(args={"x": 2}, result={"error": "connection reset by peer"})
    assert _pre(args={"x": 2})["action"] == "block"
    plugin._reset_state()
    _post(args={"x": 3}, result=None)
    assert _pre(args={"x": 3}) is None
