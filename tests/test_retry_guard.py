"""Tests for the hermes-retry-guard plugin."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_plugin():
    name = "hermes_retry_guard"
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


class FakeCtx:
    def __init__(self):
        self.hooks = {}

    def register_hook(self, name, callback):
        self.hooks[name] = callback


@pytest.fixture(autouse=True)
def clean_state():
    plugin._reset_state()
    yield
    plugin._reset_state()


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


def test_register_registers_only_expected_hooks():
    ctx = FakeCtx()
    plugin.register(ctx)
    assert set(ctx.hooks) == {"pre_tool_call", "post_tool_call"}
    assert ctx.hooks["pre_tool_call"] is plugin._on_pre_tool_call
    assert ctx.hooks["post_tool_call"] is plugin._on_post_tool_call


def test_uncertain_result_blocks_identical_retry_with_directive_shape():
    args = {"command": "curl https://example.test"}
    _post(args=args, result="Error: operation timed out after 30s")
    resp = _pre(args=args)
    assert isinstance(resp, dict)
    assert resp["action"] == "block"
    assert isinstance(resp["message"], str)
    assert "uncertain outcome" in resp["message"]
    assert "verify the current state" in resp["message"]
    assert "change the arguments" in resp["message"]
    assert "\n" not in resp["message"]


def test_second_retry_is_allowed():
    args = {"command": "curl https://example.test"}
    _post(args=args, result="503 Service Unavailable")
    first = _pre(args=args)
    assert first is not None and first["action"] == "block"
    assert _pre(args=args) is None


def test_different_args_are_allowed():
    _post(args={"command": "curl https://a.test"}, result="connection reset by peer")
    assert _pre(args={"command": "curl https://b.test"}) is None
    # Same args in a different key order still counts as identical.
    _post(tool="other", args={"a": 1, "b": 2}, result="socket hang up")
    assert _pre(tool="other", args={"b": 2, "a": 1})["action"] == "block"


def test_successful_result_clears_entry():
    args = {"path": "/tmp/x"}
    _post(tool="read_file", args=args, result="504 Gateway Timeout")
    _post(tool="read_file", args=args, result="file contents ok")
    assert _pre(tool="read_file", args=args) is None


def test_identical_args_after_clean_success_are_allowed():
    args = {"command": "echo ok"}
    _post(args=args, result='{"output": "ok", "exit_code": 0}')
    assert _pre(args=args) is None
    _post(args=args, result="another clean result")
    assert _pre(args=args) is None


def test_unrelated_tool_with_same_args_is_allowed():
    args = {"command": "curl https://example.test"}
    _post(tool="terminal", args=args, result="operation timed out")
    assert _pre(tool="read_file", args=args) is None
    assert _pre(tool="terminal", args=args)["action"] == "block"


def test_rearms_after_second_retry_is_allowed():
    args = {"command": "curl https://example.test"}
    _post(args=args, result="connection reset by peer")
    assert _pre(args=args)["action"] == "block"
    assert _pre(args=args) is None
    _post(args=args, result="connection reset again")
    assert _pre(args=args)["action"] == "block"


def test_stale_entry_expires(monkeypatch):
    args = {"command": "sleep 1"}
    _post(args=args, result="Connection aborted")

    fake_now = {"t": plugin.time.time()}
    monkeypatch.setattr(plugin.time, "time", lambda: fake_now["t"])
    fake_now["t"] += plugin.WINDOW_SECONDS + 1.0
    assert _pre(args=args) is None


def test_warned_entry_expires(monkeypatch):
    args = {"command": "sleep 2"}
    _post(args=args, result="Connection aborted")
    assert _pre(args=args)["action"] == "block"

    fake_now = {"t": plugin.time.time()}
    monkeypatch.setattr(plugin.time, "time", lambda: fake_now["t"])
    fake_now["t"] += plugin.WINDOW_SECONDS + 1.0
    assert _pre(args=args) is None


def test_entry_live_at_exact_window_boundary(monkeypatch):
    now = {"t": plugin.time.time()}
    monkeypatch.setattr(plugin.time, "time", lambda: now["t"])
    _post(args={"k": "at"}, result="timeout")
    _post(args={"k": "past"}, result="timeout")
    now["t"] += plugin.WINDOW_SECONDS
    assert _pre(args={"k": "at"})["action"] == "block"
    now["t"] += 0.001
    assert _pre(args={"k": "past"}) is None


def test_blocked_post_does_not_arm_guard():
    # Upstream fires post_tool_call with status="blocked" when a pre hook vetoed
    # the call. The tool never ran, even if the block text mentions a timeout.
    args = {"command": "curl https://example.test"}
    _post(
        args=args,
        result="pre_tool_call plugin callback timed out or is still running",
        status="blocked",
        error_type="plugin_block",
        error_message="pre_tool_call plugin callback timed out",
    )
    assert _pre(args=args) is None


def test_blocked_post_does_not_clear_live_uncertainty():
    args = {"command": "curl https://example.test"}
    _post(args=args, result="operation timed out")
    _post(args=args, result="blocked by another guardrail: timeout", status="blocked")
    assert _pre(args=args)["action"] == "block"


def test_not_started_cancellation_ignored():
    args = {"command": "curl https://example.test"}
    _post(
        args=args,
        result="[Tool execution cancelled — terminal was skipped. timed out]",
        status="cancelled",
        cancellation={"issuer": "user", "phase": "not_started"},
    )
    assert _pre(args=args) is None

    # And it must not clear an existing live uncertain record either.
    _post(args=args, result="operation timed out")
    _post(
        args=args,
        result="cancelled",
        status="cancelled",
        cancellation={"issuer": "user", "phase": "not_started"},
    )
    assert _pre(args=args)["action"] == "block"


def test_in_flight_cancellation_arms_even_with_generic_text():
    args = {"command": "rm -rf build"}
    _post(
        args=args,
        result="Tool execution cancelled.",
        status="cancelled",
        cancellation={"issuer": "user", "phase": "in_flight"},
    )
    assert _pre(args=args)["action"] == "block"


def test_timeout_status_arms_even_with_generic_result():
    args = {"command": "slow-tool"}
    _post(args=args, result="{}", status="timeout")
    assert _pre(args=args)["action"] == "block"


def test_error_type_and_message_are_scanned():
    args = {"url": "https://example.test"}
    _post(
        args=args,
        result='{"error": "request failed"}',
        status="error",
        error_type="tool_timeout",
        error_message="request timed out after 30s",
    )
    assert _pre(args=args)["action"] == "block"


def test_upstream_payload_shape_is_accepted():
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
        result="Error executing tool 'terminal': timed out after 30.0s",
        status="timeout",
        error_type="tool_timeout",
        error_message="timed out after 30.0s",
        cancellation={"issuer": "timeout", "phase": "in_flight"},
        **ids,
    )
    resp = _pre(args=args, **ids)
    assert isinstance(resp, dict)
    assert resp["action"] == "block"
    assert isinstance(resp["message"], str) and resp["message"]
    # Blocked call's post_tool_call payload (status="blocked") must be tolerated.
    assert _post(args=args, result=resp["message"], status="blocked", error_type="plugin_block",
                 error_message=resp["message"], **ids) is None


def test_non_dict_and_unserializable_args_do_not_raise():
    assert _pre(args="not-a-dict") is None
    assert _pre(args=[1, 2, 3]) is None
    assert _pre(args=None) is None
    assert plugin._on_post_tool_call(tool_name="terminal", args=[1], result="timeout") is None
    assert plugin._on_post_tool_call(tool_name="terminal", args=None, result="timeout") is None

    weird = {"x": object()}
    plugin._on_post_tool_call(tool_name="terminal", args=weird, result="timed out")
    resp = plugin._on_pre_tool_call(tool_name="terminal", args=weird)
    assert resp is not None and resp["action"] == "block"


def test_callbacks_never_raise_on_weird_input():
    for bad in (None, 123, object(), {"a": {1, 2}}, "", b"bytes"):
        assert plugin._on_pre_tool_call(tool_name=bad, args=bad, task_id=bad) is None
        plugin._on_post_tool_call(tool_name=bad, args=bad, result=bad, task_id=bad)
    # Missing / odd kwargs.
    assert plugin._on_pre_tool_call() is None
    plugin._on_post_tool_call(result=object())
    plugin._on_post_tool_call(result=None)
    plugin._on_post_tool_call(tool_name="terminal", args={"k": "v"}, result="timeout", extra="ignored")
    assert plugin._on_pre_tool_call(tool_name="terminal", args={"k": "v"}, extra="ignored")["action"] == "block"


def test_case_insensitive_markers():
    for marker in ("TiMeD OuT", "ECONNRESET", "502 Bad Gateway", "could not resolve host", "INTERRUPTED"):
        plugin._reset_state()
        args = {"cmd": marker}
        _post(args=args, result=f"boom: {marker}")
        assert _pre(args=args)["action"] == "block", marker


def test_cap_evicts_oldest():
    for i in range(plugin.MAX_ENTRIES + 10):
        plugin._on_post_tool_call(tool_name="terminal", args={"i": i}, result="timeout")
    assert len(plugin._state) <= plugin.MAX_ENTRIES
    # The first inserted entry should have been evicted; a recent one retained.
    assert plugin._on_pre_tool_call(tool_name="terminal", args={"i": 0}) is None
    assert plugin._on_pre_tool_call(tool_name="terminal", args={"i": plugin.MAX_ENTRIES + 9})["action"] == "block"


class _EnumLike:
    def __init__(self, value):
        self.value = value


@pytest.mark.parametrize(
    "error_type",
    [
        "TimeoutError",
        "ConnectionResetError",
        "ConnectionAbortedError",
        "BrokenPipeError",
        "ConnectionError",
        "socket.timeout",
        "ReadTimeout",
        "ConnectTimeoutError",
        "Timeout Error",
        "connection_reset",
        "connection reset error",
        "TIMEDOUT",
    ],
)
def test_structured_error_type_arms_without_result_or_message_keywords(error_type):
    args = {"command": "curl https://example.test"}
    _post(args=args, result='{"ok": true}', status="error", error_type=error_type)
    assert _pre(args=args)["action"] == "block", error_type


def test_structured_status_name_arms_without_result_keyword():
    args = {"command": "slow"}
    _post(args=args, result="{}", status="Read_Timeout")
    assert _pre(args=args)["action"] == "block"


def test_non_uncertain_error_types_do_not_arm():
    for error_type in ("plugin_block", "tool_error", "invalid_tool_arguments", "user_interrupt"):
        plugin._reset_state()
        args = {"command": "echo ok"}
        _post(args=args, result="{}", status="error", error_type=error_type)
        assert _pre(args=args) is None, error_type


def test_enum_like_status_and_error_type_are_normalized():
    args = {"command": "slow"}
    _post(args=args, result="{}", status=_EnumLike("timeout"))
    assert _pre(args=args)["action"] == "block"

    plugin._reset_state()
    args = {"command": "reset"}
    _post(args=args, result="{}", status=_EnumLike("error"), error_type=_EnumLike("ConnectionResetError"))
    assert _pre(args=args)["action"] == "block"

    # Enum-like blocked status is still ignored even with timeout wording/error_type.
    plugin._reset_state()
    args = {"command": "blocked"}
    _post(
        args=args,
        result="timed out",
        status=_EnumLike("blocked"),
        error_type=_EnumLike("TimeoutError"),
        error_message="timeout",
    )
    assert _pre(args=args) is None

    # ...and does not clear a live uncertain record.
    _post(args=args, result="operation timed out")
    _post(args=args, result="blocked", status=_EnumLike("blocked"), error_type=_EnumLike("BrokenPipeError"))
    assert _pre(args=args)["action"] == "block"


def test_enum_like_cancellation_phase_is_normalized():
    args = {"command": "rm -rf build"}
    _post(
        args=args,
        result="Tool execution cancelled.",
        status=_EnumLike("cancelled"),
        cancellation={"issuer": "user", "phase": _EnumLike("in_flight")},
    )
    assert _pre(args=args)["action"] == "block"

    plugin._reset_state()
    args = {"command": "rm -rf other"}
    _post(
        args=args,
        result="timed out",
        status=_EnumLike("cancelled"),
        error_type=_EnumLike("ConnectionResetError"),
        cancellation={"issuer": "user", "phase": _EnumLike("not_started")},
    )
    assert _pre(args=args) is None


def test_make_key_uses_default_repr_before_raw_repr_fallback():
    class Thing:
        def __repr__(self):
            return "Thing<1>"

    args = {"thing": Thing(), "b": 2}
    key = plugin._make_key("terminal", args)
    assert key == ("terminal", '{"b":2,"thing":"Thing<1>"}')

    # Distinct instances with identical repr are treated as identical args.
    _post(args={"thing": Thing()}, result="timed out")
    assert _pre(args={"thing": Thing()})["action"] == "block"


def test_make_key_falls_back_to_none_when_repr_fails():
    class BadRepr:
        def __repr__(self):
            raise ValueError("no repr")

    args = {"bad": BadRepr()}
    assert plugin._make_key("terminal", args) is None
    plugin._on_post_tool_call(tool_name="terminal", args=args, result="timed out")
    assert plugin._on_pre_tool_call(tool_name="terminal", args=args) is None
