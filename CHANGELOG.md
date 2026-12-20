# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.6] - 2026-12-20

### Added

- 17 regression tests in `tests/test_retry_guard_v016_regressions.py`
  (152 tests pass).

### Fixed

- The v0.1.5 `504` context regex no longer drops common real HTTP 504
  result forms: curl's `returned error: 504`, `HTTP error 504`,
  `HTTP response 504`, nginx-style `HTTP/1.1" 504`, JSON
  `{"http_code": 504}` and `Error: 504` all arm the guard again. Bare
  digit substrings (`1504`, `5040`) and benign text (`line 504: ok`,
  `status of 504 files`) still do not.
- Structured `error_type` names containing `interrupted`
  (`InterruptedError`, `tool_interrupted`, `ToolExecutionInterrupted`)
  arm the guard again; literal `uninterrupted` result text still does
  not.

## [0.1.5] - 2026-12-20

### Added

- 28 regression tests in `tests/test_retry_guard_v015_regressions.py`
  (135 tests pass).

### Fixed

- Result-text heuristic no longer treats a bare `504` digit substring (`1504`,
  `5040`, an ordinary `line 504: ok` file line) or `uninterrupted` as an
  uncertain outcome. `504` must appear as an HTTP/status code (`HTTP 504`,
  `504 Gateway Timeout`, `gateway timeout 504`, `status: 504`,
  `status_code=504`), and `interrupted` must be a whole word.
- A clean `post_tool_call` from a concurrent sibling call whose `pre_tool_call`
  happened before the uncertain record was armed no longer clears that record.
  Only a call that started after the arm (a genuine later verification) clears
  it; a clean post with no observed pre keeps the previous clear-on-clean
  behavior.

## [0.1.4] - 2026-12-20

### Added

- 9 regression tests in `tests/test_retry_guard_v014_regressions.py`
  (107 tests pass).

### Fixed

- Retry state is scoped per `(session_id, task_id, tool_name, normalized_args)`
  instead of one global `(tool_name, normalized_args)` record, so concurrent
  sessions and tasks no longer share or clear each other's uncertain records.
- `pre_tool_call` and `post_tool_call` are correlated by `(tool_name, tool_call_id)`
  within the same session/task scope: the pre-call key is kept and used for the post
  update, so core coercing arguments or a modifying hook cannot bypass the guard.
  Call-correlation state is bounded to `MAX_ENTRIES` and settled entries expire
  after the window.
- The first terminal `post_tool_call` per `tool_call_id` wins; a late duplicate
  post is ignored and can neither clear a live uncertain record nor re-arm one
  after a clean result.

## [0.1.3] - 2026-12-20

### Added

- Structured outcome detection also recognizes `DeadlineExceeded`
  (`_PeerResponseDeadlineExceeded`), disconnect-family names
  (`RemoteDisconnected`, `ServerDisconnectedError`) and `thread_missing_result`;
  the text heuristic also matches `deadline exceeded` and `closed connection`.
- `cancellation` is accepted as a dict/Mapping, an object exposing a `phase`
  attribute, or a bare phase string (`in_flight` / `not_started`).
- 58 edge-case regression tests in `tests/test_retry_guard_edges.py`.

### Fixed

- A tool result whose string conversion raises no longer drops structured
  `status` / `error_type` / `error_message` signals, and an unreadable clean
  result no longer clears a live uncertain record.
- `invalid_tool_arguments` parse failures (the tool was never dispatched) are
  ignored like blocked / `not_started` paths; they no longer clear a live
  uncertain record.
- Argument keying is deterministic for values JSON cannot serialize (sets,
  cycles, non-JSON dict keys), so identical arguments still block the retry.

## [0.1.2] - 2026-12-20

### Added

- Structured outcome detection on `post_tool_call`: a `status` or `error_type`
  whose name belongs to the timeout/connection family (for example `TimeoutError`,
  `ConnectionResetError`, `ConnectionAbortedError`, `BrokenPipeError`,
  `ConnectionError`, `socket.timeout`, `ReadTimeout`, or `ConnectTimeoutError`)
  now arms the guard even when the result text has no uncertain wording. Names
  are lowercased and stripped of non-alphanumerics before token matching.
- Enum-like `status`, `error_type`, and `cancellation.phase` values that expose a
  `.value` attribute are normalized to strings before comparison.

### Changed

- `_make_key` canonicalizes arguments as sorted-key JSON with `default=repr`, so
  values that are not JSON-serializable still produce a stable per-argument key
  instead of falling back to a raw `repr(args)`; raw `repr(args)` remains the
  final fallback, and arguments that cannot be keyed are ignored.
- Added tests for structured error types and status names, non-uncertain error
  types, enum-like status/error_type/cancellation phase values, and the
  `default=repr` key fallback (40 tests pass).

## [0.1.1] - 2026-12-20

### Added

- `post_tool_call` accepts the observer fields Hermes passes on the hook:
  `status`, `error_type`, `error_message`, and `cancellation`.
- `status="timeout"` and `cancellation` with `phase="in_flight"` count as
  uncertain even when the result text is generic.
- `error_message` and `error_type` are scanned alongside the result text.

### Changed

- Calls that never reached their tool are ignored: `status="blocked"` and
  `cancellation` with `phase="not_started"` neither arm the guard nor clear a
  live uncertain record.
- Added edge-case tests for blocked, cancelled, and observer-payload shapes
  (22 tests pass).

## [0.1.0] - 2026-12-20

### Added

- Initial release: standalone Hermes plugin registering only the `pre_tool_call`
  and `post_tool_call` hooks.
- `post_tool_call` records `(tool_name, normalized_args)` when a tool result
  matches a best-effort uncertain-outcome heuristic (timeout, connection reset,
  broken pipe, HTTP 502-504, interrupted, and similar).
- `pre_tool_call` blocks the first identical retry within a 120-second window
  with guidance to verify state or change the arguments; a second identical retry
  is allowed so the agent is never trapped.
- A clean later result clears the record; state is in-memory per process, bounded
  to 512 entries, and expires after the window.
- No third-party dependencies, no network calls, no file writes.
- Test suite, GitHub Actions CI workflow, README, and MIT license.
