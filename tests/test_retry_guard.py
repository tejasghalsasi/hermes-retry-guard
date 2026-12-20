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


def _pre(tool="terminal", args=None, task_id="t1"):
    return plugin._on_pre_tool_call(tool_name=tool, args=args if args is not None else {"command": "ls"}, task_id=task_id)


def _post(tool="terminal", args=None, result="", task_id="t1", duration_ms=5):
    return plugin._on_post_tool_call(
        tool_name=tool,
        args=args if args is not None else {"command": "ls"},
        result=result,
        task_id=task_id,
        duration_ms=duration_ms,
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


def test_stale_entry_expires(monkeypatch):
    args = {"command": "sleep 1"}
    _post(args=args, result="Connection aborted")

    fake_now = {"t": plugin.time.time()}
    monkeypatch.setattr(plugin.time, "time", lambda: fake_now["t"])
    fake_now["t"] += plugin.WINDOW_SECONDS + 1.0
    assert _pre(args=args) is None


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
