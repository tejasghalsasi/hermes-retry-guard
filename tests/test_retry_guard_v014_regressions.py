"""Regression tests for remaining correctness issues found in the v0.1.3 audit."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_plugin():
    name = "hermes_retry_guard_v014"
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


def test_task_scopes_do_not_share_or_clear_state():
    args = {"command": "curl https://example.test"}

    plugin._on_post_tool_call(
        tool_name="terminal", args=args, result="operation timed out", task_id="task-a"
    )
    # A different task must not see task-a's uncertain record.
    assert plugin._on_pre_tool_call(
        tool_name="terminal", args=args, task_id="task-b"
    ) is None
    # ...and a clean call in task-b must not clear task-a's live record.
    plugin._on_post_tool_call(
        tool_name="terminal", args=args, result='{"ok": true}', task_id="task-b"
    )
    assert plugin._on_pre_tool_call(
        tool_name="terminal", args=args, task_id="task-a"
    )["action"] == "block"


def test_session_scopes_do_not_share_state_even_with_same_task_id():
    args = {"command": "curl https://example.test"}

    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="operation timed out",
        task_id="task-1",
        session_id="session-a",
    )
    assert plugin._on_pre_tool_call(
        tool_name="terminal", args=args, task_id="task-1", session_id="session-b"
    ) is None
    assert plugin._on_pre_tool_call(
        tool_name="terminal", args=args, task_id="task-1", session_id="session-a"
    )["action"] == "block"


def test_post_args_coerced_by_core_still_arm_key_from_pre_call_args():
    raw_args = {"path": "/tmp/x", "limit": "50"}
    coerced_args = {"path": "/tmp/x", "limit": 50}

    assert plugin._on_pre_tool_call(
        tool_name="read_file", args=raw_args, tool_call_id="call-1"
    ) is None
    plugin._on_post_tool_call(
        tool_name="read_file",
        args=coerced_args,
        result="operation timed out",
        tool_call_id="call-1",
    )
    assert plugin._on_pre_tool_call(
        tool_name="read_file", args=raw_args, tool_call_id="call-2"
    )["action"] == "block"


def test_late_clean_post_for_same_call_id_does_not_clear_uncertainty():
    args = {"command": "curl https://example.test"}

    plugin._on_pre_tool_call(
        tool_name="terminal", args=args, tool_call_id="call-1"
    )
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="Error executing tool 'terminal': timed out after 420.0s",
        status="timeout",
        tool_call_id="call-1",
    )
    # Core documents that an abandoned worker can finish later and emit a late
    # post_tool_call for the same tool_call_id; it must not replace the timeout.
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result='{"output": "done", "exit_code": 0}',
        status="ok",
        tool_call_id="call-1",
    )
    assert plugin._on_pre_tool_call(
        tool_name="terminal", args=args, tool_call_id="call-2"
    )["action"] == "block"


def test_late_uncertain_post_for_same_call_id_does_not_rearm_after_clean():
    args = {"command": "curl https://example.test"}

    plugin._on_pre_tool_call(
        tool_name="terminal", args=args, tool_call_id="call-1"
    )
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result='{"ok": true}',
        status="ok",
        tool_call_id="call-1",
    )
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="timed out",
        status="timeout",
        tool_call_id="call-1",
    )
    assert plugin._on_pre_tool_call(
        tool_name="terminal", args=args, tool_call_id="call-2"
    ) is None


def test_duplicate_post_without_pre_hook_still_keeps_first_outcome():
    args = {"command": "curl https://example.test"}

    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="timed out",
        status="timeout",
        tool_call_id="call-1",
    )
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result='{"ok": true}',
        status="ok",
        tool_call_id="call-1",
    )
    assert plugin._on_pre_tool_call(
        tool_name="terminal", args=args
    )["action"] == "block"


def test_call_correlation_state_is_bounded():
    for i in range(plugin.MAX_ENTRIES + 10):
        call_id = f"call-{i}"
        args = {"i": i}
        plugin._on_pre_tool_call(tool_name="terminal", args=args, tool_call_id=call_id)
        plugin._on_post_tool_call(
            tool_name="terminal", args=args, result="ok", tool_call_id=call_id
        )
    assert len(plugin._calls) <= plugin.MAX_ENTRIES


def test_same_tool_call_id_on_two_tools_does_not_correlate():
    args_a = {"command": "echo hi"}
    args_b = {"path": "a.txt"}

    plugin._on_pre_tool_call(tool_name="terminal", args=args_a, tool_call_id="call-1")
    plugin._on_pre_tool_call(tool_name="read_file", args=args_b, tool_call_id="call-1")
    # terminal's outcome must resolve against terminal's own pre record, not read_file's.
    plugin._on_post_tool_call(
        tool_name="terminal", args=args_a, result="timed out", status="timeout",
        tool_call_id="call-1",
    )

    assert plugin._on_pre_tool_call(tool_name="terminal", args=args_a)["action"] == "block"
    assert plugin._on_pre_tool_call(tool_name="read_file", args=args_b) is None


def test_settled_call_records_prune_after_window():
    args = {"command": "echo hi"}
    plugin._on_pre_tool_call(tool_name="terminal", args=args, tool_call_id="call-1")
    plugin._on_post_tool_call(tool_name="terminal", args=args, result="ok", tool_call_id="call-1")
    assert plugin._calls
    plugin._prune_locked(plugin.time.time() + plugin.WINDOW_SECONDS + 1)
    assert plugin._calls == {}
