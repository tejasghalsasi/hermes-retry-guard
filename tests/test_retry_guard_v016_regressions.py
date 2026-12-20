"""Regression tests for the two defects in the wave 22 adversarial review.

Both were introduced by the v0.1.5 504/interrupted regex tightening:

1. ``504`` context matching dropped common real HTTP 504 result forms
   (curl's ``returned error: 504``, ``HTTP error 504``, ``HTTP response 504``,
   ``HTTP/1.1" 504`` access-log lines, ``{"http_code": 504}``, ``Error: 504``)
   while the bare digit-substring and benign controls must stay unarmed.
2. The whole-word ``interrupted`` rule stopped matching structured
   ``error_type`` names such as ``InterruptedError`` / ``tool_interrupted``;
   literal ``uninterrupted`` text must still not arm.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_plugin():
    name = "hermes_retry_guard_v016"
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
# Finding 1: common real HTTP 504 result forms must arm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "result",
    [
        "curl: (22) The requested URL returned error: 504",
        "HTTP error 504",
        "HTTP error 504 from upstream",
        "HTTP response 504",
        '127.0.0.1 - - "GET /api HTTP/1.1" 504 166',
        '{"http_code": 504}',
        "Error: 504",
    ],
)
def test_real_http_504_result_forms_arm_guard(result):
    args = {"command": "curl https://example.test"}
    plugin._on_post_tool_call(tool_name="terminal", args=args, result=result)
    assert plugin._on_pre_tool_call(tool_name="terminal", args=args)["action"] == "block"


@pytest.mark.parametrize(
    "result",
    [
        '{"content": "line 1504: ok"}',
        "processed 5040 bytes",
        "line 504: ok",
        '{"content": "status of 504 files"}',
        "exit status 0; 504 files scanned",
    ],
)
def test_benign_504_text_still_does_not_arm_guard(result):
    args = {"path": "/tmp/log.txt"}
    plugin._on_post_tool_call(tool_name="read_file", args=args, result=result, status="ok")
    assert plugin._state == {}
    assert plugin._on_pre_tool_call(tool_name="read_file", args=args) is None


# ---------------------------------------------------------------------------
# Finding 2: structured interrupted error_type names must arm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error_type",
    ["InterruptedError", "tool_interrupted", "ToolExecutionInterrupted", "interrupted"],
)
def test_structured_interrupted_error_type_arms_guard(error_type):
    args = {"command": "sleep 1"}
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="",
        status="error",
        error_type=error_type,
    )
    assert plugin._on_pre_tool_call(tool_name="terminal", args=args)["action"] == "block"


def test_uninterrupted_result_text_still_does_not_arm_guard():
    args = {"command": "sleep 1"}
    plugin._on_post_tool_call(
        tool_name="terminal",
        args=args,
        result="connection uninterrupted",
        status="ok",
    )
    assert plugin._state == {}
    assert plugin._on_pre_tool_call(tool_name="terminal", args=args) is None
