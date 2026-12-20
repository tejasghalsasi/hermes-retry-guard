# hermes-retry-guard

A standalone Hermes plugin that makes retrying an uncertain tool call deliberate.
When a tool call ends with a result that looks like an uncertain outcome (timeout,
connection reset, broken pipe, HTTP 502-504 status context, the whole word
`interrupted`) or Hermes reports an
uncertain structured status (`status="timeout"`, an in-flight cancellation, or a
timeout/connection-family `status`/`error_type` name), the plugin remembers the
tool name and normalized arguments. If the agent then retries the same tool with the
same arguments within the window (default 120 seconds), `pre_tool_call` returns a
block directive asking the agent to verify the current state (read it back) or change
the arguments. After one warning the identical retry is allowed, so the agent is
never trapped. The plugin registers only hooks, has no third-party dependencies, and
makes no network calls or file writes.

## How it works

- Registers only two hooks: `pre_tool_call` and `post_tool_call`. No tools, no
  middleware, no environment variables, no dependencies.
- `post_tool_call` inspects the tool result with a best-effort string heuristic for
  uncertain outcomes (timeout, deadline exceeded, connection reset, closed
  connection, broken pipe, 502, 503, and 504 in an HTTP/status-code context such
  as `HTTP 504`, `504 Gateway Timeout`, or `status: 504`; the whole word
  `interrupted`; and similar), and uses the observer fields Hermes passes on the
  hook too (`status="timeout"`, a
  `cancellation` with `phase="in_flight"`, or a timeout/connection-family
  `status`/`error_type` name such as `TimeoutError`, `DeadlineExceeded`,
  `ConnectionResetError`, `RemoteDisconnected`, `BrokenPipeError`,
  `thread_missing_result`, or `socket.timeout`; names are lowercased and
  stripped of non-alphanumerics before token matching, and string or enum-like
  values — anything exposing a `.value` — are normalized first). `cancellation`
  may be a dict/Mapping, an object with a `phase` attribute, or a bare phase
  string. Matching calls are recorded as `(session_id, task_id, tool_name,
  normalized_args)` in memory, so separate sessions and tasks never share or
  clear each other's uncertain records. Arguments are canonicalized as sorted-key
  JSON with a deterministic fallback for values JSON cannot serialize (sets,
  cycles, non-JSON dict keys), so equal arguments keep the same key; unkeyable
  arguments are ignored.
  Hermes also fires `post_tool_call` for blocked calls, `invalid_tool_arguments`
  parse failures, and cancelled calls that never reached the tool
  (`status="blocked"` or `cancellation.phase="not_started"`); those are ignored
  so they neither arm the guard nor clear a live record. A result object whose
  string conversion raises never clears a live record.
- `pre_tool_call` checks whether the same tool is being called with the same
  arguments in the same session/task scope while an uncertain record is live
  (default 120 s) and has not yet been warned about. The first such retry returns
  a block directive with guidance and marks the record as warned.
- `pre_tool_call` remembers its argument key under `(session_id, task_id,
  tool_name, tool_call_id)` and `post_tool_call` uses that key, so arguments
  coerced by core or rewritten by another hook between the two calls cannot
  bypass the guard, and the same id reused for another tool cannot cross-wire
  the two calls.
- A second identical retry is allowed, so a loop cannot trap the agent.
- A clean later result from `post_tool_call` clears the record for that tool and
  arguments when the call started after the uncertain outcome was recorded. Core
  runs identical calls from one assistant message in parallel, so a clean result
  from a concurrent sibling whose `pre_tool_call` happened before the uncertain
  record was armed does not clear it; a clean post with no observed pre keeps
  the clear-on-clean behavior. Only the first terminal `post_tool_call` per
  `tool_call_id` is applied; a late duplicate post is ignored and can neither
  clear nor re-arm an uncertain record.
- State is in-memory per process, bounded to 512 entries per map (retry records and
  call correlations). Retry records and posted call correlations expire after the
  window; unposted call correlations are evicted only by the 512-entry cap.

## Install

```bash
hermes plugins install tejasghalsasi/hermes-retry-guard
```

Or, once listed in the Hermes plugin catalog, by name:

```bash
hermes plugins install hermes-retry-guard
```

## What it blocks

Block directive returned from `pre_tool_call` (verbatim):

```json
{
  "action": "block",
  "message": "The previous identical call ended in an uncertain outcome and may have taken effect; verify the current state by reading it back or change the arguments before retrying."
}
```

## Configuration

No `config_schema` and no environment variables. Two module constants in
`__init__.py` control behavior:

- `WINDOW_SECONDS = 120` — how long an uncertain record stays live.
- `MAX_ENTRIES = 512` — maximum number of records kept in memory.

## Limitations

- Best-effort string heuristic on the tool result: it can miss an uncertain outcome
  worded differently and can flag a clean result that mentions one of the phrases
  in HTTP/status context (or the whole word `interrupted`). A bare `504` with no
  status wording is not treated as uncertain. Structured `status`/`error_type`
  matching is likewise name-based, so an unfamiliar error class name can be
  missed.
- It does not know whether a side effect actually happened.
- State is per process and scoped per session/task; it is never shared across
  processes or sessions.
- After one warning the identical retry is allowed by design; this is a guard rail,
  not a hard lock.

## Security and privacy

- No network calls, no file writes, no secrets or credentials, no telemetry.
- No third-party dependencies.
- No self-update logic; the catalog's exact commit SHA pin is the trust model.
- No runtime overrides of Hermes core; it only uses the public hook API.

## Development

```bash
pip install pytest pyyaml
pytest tests -q
hermes plugins validate .
```

The GitHub Actions workflow runs the test suite on push and pull request. `hermes plugins validate .` needs a hermes-agent v1.0.x checkout: the last PyPI release of hermes-agent (0.19.0) predates the command, and hermes-agent does not build a wheel or sdist for pip, so CI runs the tests only.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release notes (0.1.0, 0.1.1, 0.1.2, 0.1.3, 0.1.4, 0.1.5, 0.1.6).

## License

MIT
