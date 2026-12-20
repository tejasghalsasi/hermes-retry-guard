"""Regression tests for the two Low findings in the wave 20 adversarial review.

1. The result-text heuristic must not arm the guard for ordinary strings that
   merely contain ``504`` as a digit substring (``1504``, ``5040``), a bare
   line number (``line 504: ok``), or the word ``uninterrupted``; real HTTP 504
   status contexts and the whole word ``interrupted`` must still match.
2. A clean ``post_tool_call`` from a concurrent sibling whose ``pre_tool_call``
   happened before the uncertain outcome was armed must not clear that record;
   a genuinely later call that started after the arm still clears it.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_plugin():
    name = "hermes_retry_guard_v015"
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


# ---------------------------------------------------------------------------
# Finding 1: result-text regex boundaries / 504 status context
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result",
    [
        '{"content": "line 1504: ok"}',
        "processed 5040 bytes",
        "id=2504",
        "version 1504.2",
        "line 504: ok",
        '{"content": "section 504 notes"}',
        "connection uninterrupted",
        "the uninterrupted stream ended cleanly",
    ],
)
def test_bare_504_and_uninterrupted_text_do_not_arm_guard(result):
    args = {"path": "/tmp/log.txt"}
    plugin._on_post_tool_call(
        tool_name="read_file", args=args, result=result, status="ok"
    )
    assert plugin._state == {}
    assert plugin._on_pre_tool_call(tool_name="read_file", args=args) is None


@pytest.mark.parametrize(
    "result",
    [
        "HTTP 504",
        "HTTP/1.1 504 Gateway Time-out",
        "upstream returned HTTP 504 Gateway Timeout",
        "HTTP status 504",
        "gateway timeout 504",
        "Gateway Time-out (504)",
        "504 Gateway Timeout",
        "upstream status: 504",
        '{"status": 504}',
        "status_code=504",
        "response error_code: 504",
        "connection interrupted",
        "Tool execution interrupted — effects unknown",
        "INTERRUPTED",
    ],
)
def test_http_504_context_and_whole_word_interrupted_still_arm_guard(result):
    args = {"command": "curl https://example.test"}
    plugin._on_post_tool_call(tool_name="terminal", args=args, result=result)
    assert plugin._on_pre_tool_call(tool_name="terminal", args=args)["action"] == "block"


def test_clean_504_substring_result_still_clears_live_uncertainty():
    args = {"path": "/tmp/log.txt"}
    plugin._on_post_tool_call(
        tool_name="read_file", args=args, result="operation timed out"
    )
    assert plugin._on_pre_tool_call(tool_name="read_file", args=args)["action"] == "block"

    plugin._reset_state()
    plugin._on_post_tool_call(
        tool_name="read_file", args=args, result="operation timed out"
    )
    # A clean result that merely contains 1504/uninterrupted is definitive and
    # must still clear the armed record instead of re-arming it.
    plugin._on_post_tool_call(
        tool_name="read_file",
        args=args,
        result='{"content": "line 1504: ok, uninterrupted"}',
        status="ok",
    )
    assert plugin._state == {}
    assert plugin._on_pre_tool_call(tool_name="read_file", args=args) is None


# ---------------------------------------------------------------------------
# Finding 2: concurrent sibling clean post must not clear uncertain record
# ---------------------------------------------------------------------------


def test_concurrent_sibling_clean_post_does_not_clear_uncertain_record():
    args = {"url": "https://example.test"}

    plugin._on_pre_tool_call(tool_name="fetch", args=args, tool_call_id="call-a")
    plugin._on_pre_tool_call(tool_name="fetch", args=args, tool_call_id="call-b")
    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result="Error executing tool 'fetch': timed out after 30.0s",
        status="timeout",
        tool_call_id="call-a",
    )
    # B's pre_tool_call happened before A armed the uncertain record; B is a
    # concurrent sibling, not a verification of A's outcome.
    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result='{"ok": true}',
        status="ok",
        tool_call_id="call-b",
    )

    assert plugin._on_pre_tool_call(
        tool_name="fetch", args=args, tool_call_id="call-c"
    )["action"] == "block"


def test_sibling_clean_post_before_uncertain_arm_still_arms_guard():
    args = {"url": "https://example.test"}

    plugin._on_pre_tool_call(tool_name="fetch", args=args, tool_call_id="call-a")
    plugin._on_pre_tool_call(tool_name="fetch", args=args, tool_call_id="call-b")
    # Sibling B finishes clean before A's timeout is reported; A must still arm.
    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result='{"ok": true}',
        status="ok",
        tool_call_id="call-b",
    )
    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result="operation timed out",
        status="timeout",
        tool_call_id="call-a",
    )

    assert plugin._on_pre_tool_call(
        tool_name="fetch", args=args, tool_call_id="call-c"
    )["action"] == "block"


def test_later_verification_call_after_arm_still_clears_record():
    args = {"url": "https://example.test"}

    plugin._on_pre_tool_call(tool_name="fetch", args=args, tool_call_id="call-a")
    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result="operation timed out",
        status="timeout",
        tool_call_id="call-a",
    )

    # First identical retry is blocked and warns; core's blocked post is ignored.
    blocked = plugin._on_pre_tool_call(
        tool_name="fetch", args=args, tool_call_id="call-b"
    )
    assert blocked["action"] == "block"
    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result=blocked["message"],
        status="blocked",
        error_type="plugin_block",
        tool_call_id="call-b",
    )

    # Second retry starts after the arm and is allowed; its clean result is a
    # genuine later verification and clears the record.
    assert (
        plugin._on_pre_tool_call(
            tool_name="fetch", args=args, tool_call_id="call-c"
        )
        is None
    )
    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result='{"ok": true}',
        status="ok",
        tool_call_id="call-c",
    )
    assert plugin._state == {}
    assert (
        plugin._on_pre_tool_call(
            tool_name="fetch", args=args, tool_call_id="call-d"
        )
        is None
    )


def test_ordering_uses_pre_post_sequence_not_timestamp(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(plugin.time, "time", lambda: now["t"])
    args = {"command": "echo same"}

    plugin._on_pre_tool_call(tool_name="terminal", args=args, tool_call_id="call-a")
    plugin._on_pre_tool_call(tool_name="terminal", args=args, tool_call_id="call-b")
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="timed out",
        status="timeout",
        tool_call_id="call-a",
    )
    # Same frozen timestamp, but B's pre happened before the arm.
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="ok",
        status="ok",
        tool_call_id="call-b",
    )
    assert plugin._on_pre_tool_call(
        tool_name="terminal", args=args, tool_call_id="call-c"
    )["action"] == "block"

    # A later call also at the same frozen timestamp did start after the arm.
    assert (
        plugin._on_pre_tool_call(
            tool_name="terminal", args=args, tool_call_id="call-d"
        )
        is None
    )
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="ok",
        status="ok",
        tool_call_id="call-d",
    )
    assert plugin._state == {}


def test_clean_post_without_observed_pre_still_clears_record():
    args = {"url": "https://example.test"}

    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result="timed out",
        status="timeout",
        tool_call_id="call-a",
    )
    plugin._on_post_tool_call(
        tool_name="fetch",
        args=args,
        result='{"ok": true}',
        status="ok",
        tool_call_id="call-b",
    )
    assert plugin._state == {}
    assert plugin._on_pre_tool_call(tool_name="fetch", args=args) is None
