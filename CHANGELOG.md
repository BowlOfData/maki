# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

### Added

- `MakiLlamaCpp` can hold replies to JSON (`response_format="json"` or a JSON schema, `json_format=True`) and
  switch the model's thinking (`think=`), like the Ollama backend. `generate_structured()`, loop judges,
  `think:` in the `maki serve` YAML and `maki eval --no-think` / `--judge` now work with it. A `think:` that a
  `backend: llamacpp` config already had was ignored until now and takes effect
- `LLMResponse.truncated`: the model stopped at its output limit (`max_tokens`)
- `MakiTokenLimitError`, a `MakiAPIError`. `maki serve` answers 422 with its message; on `/stream` the error event
  carries `"status": 422`, and `AgentProxy` raises it as a `MakiAPIError`, not as a network error worth retrying
- `max_tokens:` in the `maki serve` YAML, for the agent, `fallback:` entries and `judge:`. The key was ignored until now

### Fixed

- An `Agent` no longer returns an empty text when the model spent its whole output limit without answering,
  typically on thinking. It raises `MakiTokenLimitError`, so a workflow task fails instead of passing nothing on.
  Unfinished thinking, which the Ollama backend returns when there is no answer, counts as no answer too
- `maki eval --no-think` and `--judge` ignored a backend without a model (`ollama`) or in capitals and left thinking on
- `generate_structured()` now says when a reply was cut at the output limit, and its error names the last problem
- `MakiLlamaCpp` now finds the context window on a llama.cpp server with several models. It asked without
  naming the model and got no window. The question never makes the server load a model, and is repeated
  while the model is not loaded yet
- A model reloaded with a larger context window no longer causes a false "prompt was probably dropped"
  warning (or a `MakiContextError` with `on_truncation="error"`), and changing a llama.cpp or vLLM backend's
  `model` no longer keeps the previous model's window

## [0.10.0] - 2026-12-19

Private data stays off hosted models, and async calls through a fallback chain keep their history and system prompt.

### Added

- Private data stays off hosted models (`maki.privacy`). `Agent(private=True)` uses local models only;
  `Agent(private_tools=["file_reader__*"])` switches to local models for good when such a tool is called, and
  blocks the tool when there is no local model. It covers failover in a `FallbackBackend`, streaming, reasoning,
  summaries, saved state and resume, and results passed on by workflows, synthesis, verifiers, loops and
  agents used as tools. Violations raise `PrivateDataError` and nothing is sent. Off by default; what it does
  not cover is listed in `docs/user/privacy.md`
- `LLMBackend.is_local`: whether prompts stay on this machine or a private network. Settable, to vouch for a
  server reached by host name; a backend maki cannot judge counts as hosted
- `maki serve` YAML: `private`, `private_tools` and `local` (also in `fallback:` mappings and `judge:`)

### Changed

- **`maki serve` now honours `base_url` for Ollama**, also in `fallback:` and `judge:`. It was ignored, although
  the documented example uses it. A config that already sets one starts using that server: check it before
  upgrading. Without `base_url` nothing changes (`MAKI_OLLAMA_BASE_URL`, or the local Ollama)

### Fixed

- `FallbackBackend.async_chat` dropped `history`, `config` and `system` (only the prompt and images reached the
  backend), so async callers lost the conversation, the system prompt and their generation settings. Present
  since 0.6.0
- The "does not support native tool calling" error, the callback docs and a `FallbackBackend` comment still
  described the untyped tool loop removed in 0.9.0

## [0.9.0] - 2026-12-19

### Removed

- The untyped native tool loop (the `chat_with_tools` / `append_tool_results` round trip in
  `execute_with_native_tools`). Every built-in backend already ran the typed-message loop, so this
  only affects a custom backend that sets `supports_native_tools = True` without
  `supports_typed_messages = True`: it now raises `MakiValidationError` instead of running its tool
  calls outside the typed loop. Implement `to_wire_messages()` and set `supports_typed_messages = True`
  (see the backend guide), or clear `supports_native_tools` to use `TOOL:` directives.

## [0.8.1] - 2026-12-01

Packaging fixes, and Qdrant search working again with current qdrant-client.

### Fixed
- `rag_memory` on Qdrant: search called `QdrantClient.search`, which current qdrant-client releases no longer have, so every search failed with `AttributeError`. It now uses `query_points` (qdrant-client 1.10 or later)
- `rag_memory` on Qdrant: ids that are not UUIDs (`upsert(..., id="doc-1")`, `reindex()` with your own ids) failed with "not a valid UUID", since Qdrant only takes UUID or integer point ids. Such an id is now stored under a UUID derived from it and handed back exactly as given (it is kept in the payload as `_rag_id`); UUID ids keep their point ids, so existing data is found as before
- `rag_memory` on Qdrant: search, get and delete on a collection that does not exist yet raised; they now return nothing (`[]`, `{}`, `False`) like the other stores, and `delete` reports `False` for a record that is not there
- Tests for all of this run against qdrant-client's in-process mode, and CI now installs the `qdrant` extra so they run there too

### Added
- A `qdrant` install extra: `pip install "maki-framework[qdrant]"` installs `qdrant-client>=1.10.0`, which also clears advisory GHSA-7m75-x27w-r52r (fixed in 1.9.0); the missing-package error and the docs point to it

### Changed
- Each plugin's tests now live in `maki/plugins/<name>/tests/` and are no longer in the wheel (they stay in the sdist), as `pyproject.toml` already intended for the test suite
- CI fails the package check if any test file ends up in the wheel
- The `dev` extra adds `httpx2>=2.12.0`, which Starlette 1.10's `TestClient` uses instead of `httpx` (without it the server tests print a deprecation warning)

## [0.8.0] - 2026-12-01

Tool approval: a person approves tool calls before they run, in the terminal, from another process or over HTTP, with a separate approver key on servers.

### Added
- Per-call tool approval (`maki.tool_approval`): `ToolApproval` is an interceptor that holds a tool call until a person approves it, through `ask=` (a function; `ask_on_console` asks in the terminal) or `store=` (an `ApprovalStore` answered from elsewhere, with `timeout=`). By default it covers the methods plugins mark as dangerous; `tools=` takes glob patterns. Each approval is bound to the call's content and used once, only a decision made while the call waits counts (a late answer to a timed-out call cannot approve a later one), and spent requests are removed; a refusal (with the person's reason), a timeout or a failing `ask` blocks the call and tells the model why. Calls the agent would refuse anyway are refused without asking. Summaries escape characters that could disguise a call (terminal escapes, text-direction overrides) and show up to 20,000 characters; `ToolApproval.answer()` decides atomically with the waiting call, so an answer racing the timeout is either used or refused, never accepted and then lost. New CLI `maki approvals list|approve|reject` answers requests in a `LocalApprovalStore`. Docs: `docs/user/middleware.md`
- Tool approval on `maki serve`: an `approvals:` YAML section (`tools`, `timeout`) makes a person approve tool calls over HTTP. Tasks then run in the background (`POST /tasks`, `GET /tasks/{id}` with status, result or error, and the pending approvals); people answer with `GET /approvals` and `POST /approvals/{id}` (`approve`, `note`); `/execute` and `/stream` answer 409 there. `/info` reports `approvals`, and `AgentProxy.execute_task` switches to submit-and-poll by itself (`list_approvals()`, `answer_approval()`). Approvers get their own key: see the approver key entry below. `maki serve` refuses `approvals:` off-loopback without both keys. `AgentProxy.answer_approval()` refuses ids that are not approval ids (they become part of the URL). `/tasks` also works without approvals
- Approver key: with `MAKI_APPROVER_KEY` (or `maki serve --approver-key`; `create_app(approver_key=)`, `AgentProxy(approver_key=)`) set, tool approvals (`GET/POST /approvals`) and loop approvals (`POST /loop/{id}/approval`) accept only that key, so whoever submits a task or starts a loop cannot approve it, and the approver key cannot run tasks or start, steer or resume loops. `AgentProxy` sends it to `list_approvals()`, `answer_approval()` and `approve_loop()` only. `maki serve` refuses an approver key equal to the API key; a loop server without one still starts (as in 0.7.0) but warns that callers can approve their own loops
- `loop: require_approval: true` in the `maki serve` YAML (`LoopCaps.require_approval`): every remote loop waits for a person before each iteration, whatever the caller's `require_approval` says, and loops resumed later are gated too. Without it a caller decides, and can start an ungated loop. Off-loopback it needs an approver key
- `ToolPolicy(text_tool_calls=True)` (YAML `tool_policy: text_tool_calls: true`): the native tool loop also runs tool calls a local model template writes into the reply text as `<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` or `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, including a last block without its closing tag. Off by default, since with it on any text the model repeats can call a tool. Only calls naming an offered tool run, through the same checks, interceptors and approvals as native calls; each gets a fresh id, its markup is removed from the stored turn, callbacks see it as the round's tool call, and it counts against the round limit. Array and object arguments are JSON-decoded when the tool declares them so. Markup in the forced final answer is removed, not run, with a warning (from BowlOfData/maki#19)
- `rag_memory` on Qdrant: `api_key=` (or `QDRANT_API_KEY`) and `https=` (or `?https=true` in the DSN), through `RagMemory(...)`, `register_plugin(...)` and `agent.load_plugin("rag_memory", ...)`. An API key in the DSN is refused, since DSNs reach logs. A backend option the chosen store does not take is a `ValueError` naming it (from BowlOfData/maki#19)
- `ApprovalStore.close(workflow_id, task, status)` marks a request finished so the next `check` opens a new one; `ApprovalStore.forget(workflow_id, task)` removes one (in-memory and local stores delete it)

### Changed
- `rag_memory` stores each record's id in its metadata as `_rag_id` (on `upsert` and `update`), so search filters can match it; `get`/`search` results now include that key. The caller's metadata dict is copied, never changed
- The `RagMemory` start-up log line shows the DSN without credentials or query options
- `LocalApprovalStore` also locks its folder across processes (`base_dir/.lock`), so the agent and `maki approvals` (or two workers) updating the same workflow file at once no longer lose one another's update

## [0.7.0] - 2026-11-28

Interceptors: rules that see every model and tool call and can change or block it, fail-closed.

### Added
- Interceptors (`maki.middleware`): `Agent(middleware=[...])` runs `Interceptor` objects around every model call and tool call: `before_model`, `after_model` and `before_tool` can change or `Block` what they see. Unlike callbacks they fail closed: a hook that raises stops the call (a blocked tool call is reported to the model as a tool result with the reason and a note not to retry; a blocked model call raises `InterceptorBlocked`, a failing hook `InterceptorError`). They run before the agent's own tool checks, so they can narrow but never widen what a tool may do. Built-ins `Redact`, `DenyTools`, `MaxArgChars`, also selectable by name in the `maki serve` YAML (`middleware:`; nothing is imported from the config). Over `maki serve`, a blocked model call answers 403 with the interceptor's reason, a failing interceptor 500, and `/stream` answers 409 when an interceptor checks responses. `AgentManager.add_agent(..., middleware=)`. Docs: `docs/user/middleware.md`
- Links to the Learning course (https://bowlofdata.net/learning/, code in https://github.com/BowlOfData/maki-learning) in the README, the docs home and quickstart, the landing page, and the PyPI project URLs

### Changed
- The model span of a tool loop is now closed when the model call fails (`on_model_end(None, None)`), as it already was for plain tasks

## [0.6.1] - 2026-11-11

Run traces, checkpoints and resume, a production guide and CI updates.

### Added
- Checkpoints and resume (`maki.checkpoint`): `Agent(checkpoint="agent.db")` saves the agent's state after every task and the unfinished task after every completed tool round (stdlib `sqlite3`, `0600` file, schema version, credentials redacted before writing); `agent.resume()` restores the state and continues a native tool loop at its last round without running finished tools again; an existing checkpoint is never overwritten until `resume()` or `discard_checkpoint()`. Docs: `docs/user/checkpoint.md`
- Run traces (`maki.trace`): `Agent(trace="runs.jsonl")` or `TraceCallback` records every task, model round and tool call as JSON lines with span and parent ids; `maki trace list|show FILE...` prints them as a tree. Files are `0600`, text is clipped, credential-looking tool arguments are masked, and the file rolls over at 50 MB. The trace id crosses `maki serve` (`X-Maki-Trace-Id`, `X-Maki-Parent-Span`; an `AgentProxy` call inside a traced run joins the caller's trace), so client and server files join into one tree; `trace:` in the server YAML. Docs: `docs/user/trace.md`
- `maki serve` accepts only plain trace ids (`[A-Za-z0-9._-]`, up to 64 characters) from `X-Maki-Trace-Id` and invents its own otherwise (the id is written to logs and trace files)
- Run traces follow work across threads and agents: the tasks of `run_workflow` (parallel ones included), `coordinate_agents` and `collaborative_task` share one trace, and an agent run by a tool of another agent hangs under that tool's span; a loop started over HTTP runs in its request's trace; a trace file rotated, deleted or truncated by another tool is picked up again; text with lone surrogates (a cut emoji) is recorded instead of dropping the event; `maki trace show|list` neutralise terminal escape sequences and newlines in recorded text, tolerate records with wrong field types, and a task text run twice at once is closed innermost first
- `AgentManager.add_agent(..., trace=)`, `run_eval(..., trace=)` and `maki eval --trace FILE`: eval runs are recorded one trace per run, `RunResult.trace_id` (and the JSON report) say which, and a failed case prints `[trace <id>]`

### Changed
- `Agent.execute_with_native_tools` takes an optional `resume=` message list; `Agent._load_state` is shared by `from_dict` and `resume`
- `AgentCallback.on_model_start`/`on_model_end` now also fire for a plain task and for a streamed task (one round each; no token counts while streaming), so run traces show model time and tokens for tasks without tools

### Fixed
- Task callbacks are paired for streams too: `stream_task` now always fires `on_task_end` (or `on_task_error`) after `on_task_start`, also when the stream is empty, abandoned before its first chunk, or the backend cannot stream; before, such a task never closed

### Documentation
- New guide, [Running Maki in production](docs/user/production.md): pre-requirements, the difference between the server key (`MAKI_API_KEY`) and model-provider keys, llama.cpp as the suggested self-hosted backend (with `--api-key`), service setup on Linux (systemd), macOS (launchd) and Windows (NSSM), TLS and rate limiting through a reverse proxy, verification steps and key rotation
- `configuration.md` lists `MAKI_API_KEY` and the provider keys, and says where a `.env` file is found (searched upward from the installed package, not the working directory; real environment variables win)
- Fixed the `AgentProxy` example in `serving.md` (the first argument is the endpoint URL); noted that `maki.test.load_check` is not in the wheel
- The README no longer hard-codes a release number

### CI
- CI also runs the suite on Python 3.14 (classifier added)
- GitHub Actions updated: `actions/checkout` 7, `actions/setup-python` 7, `actions/upload-artifact` 7, `actions/download-artifact` 8, `actions/deploy-pages` 5

## [0.6.0] - 2026-11-10

Highlights: `maki.eval` (compare models through the whole agent), context-window awareness for local models, Agent Skills, a production-hardening pass on the connector and `maki serve`, much deeper tests, and a cleaner package (no tests in the wheel, mypy-clean, stricter CI).

**Upgrade notes**
- Content-derived URLs (web plugins) can no longer reach loopback; set `MAKI_ALLOW_LOOPBACK_URLS=1` to allow it (see Security)
- Minimum dependency versions are higher (see Changed)
- The wheel no longer ships `maki/test`; use a source checkout or the sdist to run the suite or the dev tools

### Packaging and project
- The wheel no longer contains the test suite and dev tools (`maki/test`); the sdist still does. `include-package-data` is off, so only declared data (`py.typed`, the GUI's QML) ships
- SPDX `license = "MIT"` with `license-files` (needs setuptools >= 77); `Development Status :: 4 - Beta` classifier
- CI: coverage floor (85%), `pip-audit`, a package job (build, `twine check`, install the wheel and import it); publishing now runs the test suite first and `twine check`s the artifacts. Dependabot for pip and GitHub Actions
- Type checking: the shipped package is clean under `mypy maki` (config in `pyproject.toml`; the test suite and dev tools are excluded) and CI runs it. Fixes were annotations and implicit-`Optional` defaults, plus two small behaviour-neutral guards; `Decision.CONTINUE/STOP` are declared `ClassVar`s and `aiterate` is typed as an `AsyncGenerator`
- Added `SECURITY.md`, `CONTRIBUTING.md` (with the stability and deprecation policy), `CODE_OF_CONDUCT.md`, `CODEOWNERS`, issue and PR templates; `.vscode/` is no longer tracked

### Testing
- Mutation check (`python -m maki.test.mutation_check FILE --tests ...`): changes one thing at a time in a source file (a comparison flipped, `and`/`or` swapped, a `not` dropped, a constant changed, a `raise` removed, a return value replaced) inside throw-away copies of the package and reports which changes no test noticed. Used to find and close gaps in the SSRF validators, the connector and the server
- Load and soak check (`python -m maki.test.load_check`): the real server stack over real sockets with a mixed workload (valid calls plus malformed JSON, oversized bodies, missing and wrong credentials, unknown paths, wrong methods) that samples memory, threads and file descriptors and fails on errors, hangs or drift
- Adversarial tests: every file plugin against 30 hostile paths (traversal, symlinks out, a sibling directory sharing the base's prefix, NUL bytes, odd separators) with a check that nothing outside `base_dir` changes; SSRF differential and fuzz tests against an independent oracle (every IANA special-purpose range, IPv6 forms that embed IPv4, thousands of spellings of 127.0.0.1 and 169.254.169.254); a check that every server route rejects missing or wrong credentials; concurrency stress tests for the shared usage ledger, a shared fallback chain, one agent used from many threads, the served app and async fan-out with cancellations
- Tests for connector edge cases (TLS settings, request-body replay, mid-stream failures, async error classes), server error reporting and response shapes, and the request-size limiter

### Fixed
- The SSRF guard now refuses multicast, the whole 6to4 range (including `2002:7f00:1::`, which stands for 127.0.0.1, and the metadata address), Teredo, documentation and other non-global ranges, and judges IPv6 forms that embed an IPv4 address (mapped, NAT64, IPv4-compatible) on the IPv4 address they carry. These were found by the differential test; the 6to4 and Teredo cases only matter on hosts with such tunnels, but a guard like this should not depend on that
- A malformed URL such as `http://[::1` raised a bare `ValueError` instead of `MakiValidationError`
- `POST /loop/{id}/resume` on a loop that was still running answered 404 "Loop not found" when it had no checkpoint yet; it now answers 409 "this loop is still running"
- A 429 retry could resend an already-consumed file upload as an empty body when `files=` was given in the list form `[(name, (filename, fileobj))]`

### Security
- **Content-derived URLs can no longer reach loopback.** The connector used by the web plugins refused private ranges but allowed `127.0.0.1` and `localhost`, so a prompt-injected page could point an agent at services on the same machine (Ollama, a database console, an unauthenticated `maki serve`). Loopback is now refused, including `::ffff:127.0.0.1` and legacy spellings (`127.1`, `2130706433`) that resolve to it. Set `MAKI_ALLOW_LOOPBACK_URLS=1` to permit it. Endpoints you configure yourself (Ollama, llama.cpp, vLLM, remote agents, RAG) are unaffected. **Behaviour change:** a web plugin can no longer fetch a page served from the same machine unless you set the switch
- `maki serve`: every request body is now capped (default 4 MiB, `--max-body-mb`; 413 beyond it, including chunked uploads without a Content-Length), where before only `/loop` was
- `maki serve`: the API key can come from `MAKI_API_KEY` (the `--api-key` flag still works but now warns that it is visible in the process list); a server listening off-loopback without a key, or without TLS and a key, prints a warning
- `maki serve`: with an API key set, `/docs`, `/redoc` and `/openapi.json` are switched off (they were served unauthenticated)
- Connector error messages and retry log lines mask credential-looking query parameters (`?api_key=`, `?token=`, `?key=`, ...)
- `Agent.remember()` (and so `POST /memory/set`) refuses new keys beyond `Agent.MAX_MEMORY_ENTRIES` (10,000) and keys over 512 characters, so a caller cannot grow an agent's memory without end

### Changed
- Minimum dependency versions raised to the oldest releases with no published security advisory (`pip-audit`; the suite passes on exactly these): `requests>=2.33.0`, `httpx>=0.28.1`, `python-dotenv>=1.2.2`. The old floors (`requests>=2.25.0` and the like) allowed versions with dozens of advisories. `urllib3>=2.8.0` is now declared because the connector imports it directly (it was only an undeclared transitive dependency)
- `maki serve`: `/health` is an `async` endpoint and answers while every worker thread is busy waiting for the agent (verified: 40 of 40 probes in 10 ms with 60 queued tasks); new `--max-concurrency` (503 beyond N requests in flight) and `--graceful-timeout` (default 30 s for in-flight requests on shutdown); the OpenAPI version now reports the real maki version instead of `0.1.0`

### Added
- `maki.eval`: `run_eval(cases, models, runs=)` compares models on tasks run through the whole agent (tools, memory, policies) and reports pass rate, median time and tokens per model, plus a per-case matrix and JSON. Cases check with `contains`, a `check(answer[, agent])` callable, or a judged `criteria`; each run gets a fresh agent, runs are grouped by model and a warm-up keeps local model load time out of the timings. Built-in suites `basic`, `tool_calling`, `long_context` and `memory` (`maki.eval_suites`); CLI `python -m maki eval --suite ... --models ... --runs N [--no-think] [--judge] [--json]`
- Context-window awareness (`maki.context`): a local server that silently cuts a prompt is now noticed. Ollama, llama.cpp and vLLM backends compare the prompt tokens the server reports with what was sent and, on a large shortfall, log it (`last_truncation`) or raise `MakiContextError` (`on_truncation="warn" | "error" | "ignore"`). Verified live: Ollama at `num_ctx` 2048 evaluated 1,027 of about 7,900 tokens
- `MakiLLama(num_ctx=..., num_ctx_cap=...)`: an integer sets Ollama's context window; `"auto"` picks one value per model (reusing an already loaded window, else the smallest of 8k/16k/32k that fits the agent's budget with headroom, capped) and keeps it, since changing it reloads the model. `Agent` hints its history budget to the backend. `context_info()` reports a server's context: Ollama (`/api/show`, `/api/ps`), llama.cpp (`/props`), vLLM (model list `max_model_len`)
- Agent Skills (`maki.skills`): `Agent(skills=True | folders | SkillRegistry)` adds the open `SKILL.md` format shared with Claude Code and Codex. The model sees a size-capped catalog and two read-only tools, `skills.load` and `skills.read` (confined to the skill's folder); skills are looked up in explicit folders, then project `.maki`/`.agents`/`.claude` skills folders up to the git root (**opt-in with `trust_project=True`**), then the same under `~`. Skill scripts are never executed and `allowed-tools` is ignored. `skills:` is also an agent YAML section

## [0.5.0] - 2026-11-07

### Added
- Typed messages: `Message` can carry `tool_calls`, a tool result (`role="tool"` with `tool_call_id` and `name`) and a stored `tool_trace`; `ToolCall` and `LLMResponse` (new `tool_calls` field) serialise them. New fields are written only when set, so plain messages and old snapshots are unchanged
- `LLMBackend.chat_turn(messages, tool_specs, system=, config=)`: one tool-aware round over typed messages that returns an `LLMResponse` with `tool_calls` (every call gets an id, invented when the provider has none) and real token counts on tool rounds. Implemented by the Ollama, OpenAI, OpenRouter, llama.cpp, vLLM and Anthropic backends (`supports_typed_messages`, `to_wire_messages`); the dict-based `chat_with_tools` / `append_tool_results` still work for custom backends
- The agent's native tool loop runs on typed messages for those backends, and a `FallbackBackend` of typed backends hands a half-finished tool loop to the next backend as it is (no flattening to text)
- `MemoryPolicy(tool_history=True)` (needs `history_mode="messages"`): the tool calls and results behind each answer are remembered, clipped to `tool_result_chars`, counted against the token budget, replayed ahead of that answer and described to the summariser. Also settable under `memory:` in agent YAML
- Conformance suite: typed-turn contract tests for every backend adapter; live typed tool-round and tool-history checks against Ollama and OpenRouter

### Changed
- Tool-call rounds are now counted in `agent.usage` (they were not before: only text answers were)
- With a typed backend, `AgentCallback.on_model_start` receives typed `Message` objects instead of provider dicts, and `on_model_end` receives the response (with token counts) on tool rounds instead of None
- The agent's closing round after `ToolPolicy.max_rounds` now offers the tools with `tool_choice="none"` (Anthropic insists on tool definitions while the history holds tool blocks) and carries a short "answer now" instruction, because some local models return nothing when simply asked to continue after a tool exchange (seen with `gemma4`). The instruction is not stored in the remembered trace
- The async per-agent gate also works on event loop implementations that cannot be weakly referenced
- Anthropic: an empty tool result is sent as "(no output)" because empty `tool_result` content is not reliably accepted
- Remembered tool-call arguments are clipped to `tool_result_chars` like results, so a large write is not replayed whole
- Anthropic: the text of a response is the join of its text blocks (a response that opens with a `tool_use` or thinking block no longer raises)

## [0.4.6] - 2026-11-04

### Added
- Async API: `Agent.aexecute_task`, `aexecute_task_with_retry`, `astream_task` and `arun_loop`; `AgentManager.aassign_task`, `agather_tasks` (concurrent across agents, results in order, optional `return_exceptions`), `acollaborative_task` and `arun_workflow`; `AgentProxy.aexecute_task` and `astream_task`. They run the existing synchronous code on worker threads (`maki/aio.py`), so memory, tool policies and callbacks behave as before; one agent still runs one task at a time and different agents overlap. Closing `astream_task` early stops the stream and frees the agent. Context variables (trace ids, logging context) reach the worker thread, and calls queued on one busy agent wait on the event loop rather than each holding an executor thread, so they cannot starve other agents
- 429 handling: the HTTP backends (`Connector` and `AsyncConnector`) retry a 429 up to `MAKI_RATE_LIMIT_RETRIES` times (default 2), waiting the server's `Retry-After` or a 1s/2s/4s backoff, and raise at once when `Retry-After` exceeds `MAKI_RATE_LIMIT_MAX_WAIT` (default 30s). `MakiAPIError.retry_after` carries the server's value for every backend (SDK ones included), and `FallbackBackend` keeps a rate-limited backend out of rotation at least that long. `Retry-After` accepts seconds or an HTTP date (a zone-less date is read as UTC). A request whose body is a stream or file is never replayed, so it is not retried
- `AgentManager.add_agent()` accepts `stateful`, `allow_dangerous_tools`, `memory`, `tool_policy` and `callbacks` (keyword-only) and passes them to `Agent`, so a manager-created agent no longer needs them set afterwards

## [0.4.5] - 2026-11-03

### Added
- `maki/test/test_backend_live_openrouter.py`: nine contract checks against the real OpenRouter API (chat, history, streaming, async, usage, the native tool loop, a typed plugin through an `Agent`, an unknown model, fallback from a dead backend), deselected by default and skipped without `OPENROUTER_API_KEY`; run with `pytest -m network`
- `FallbackBackend([...])`: tries backends in order and moves to the next on a transient failure (network error, timeout, 408/429; configurable with `on=`). Spec strings such as `"openai:gpt-4o"` are accepted, streaming falls back before the first chunk, and a native tool loop can switch backend mid-turn without running a tool twice. Agent YAML accepts a `fallback:` list of `provider:model` strings or backend mappings (`base_url`, `temperature`, ...). A backend that just failed is tried last for `cooldown` seconds (default 30) so a dead primary does not cost its full timeout on every call; `async_chat()` and `session()` are supported

### Changed
- README and the architecture and backends docs describe `init_backend`, `FallbackBackend`, typed tool schemas and policies, and the summary memory tier

## [0.4.4] - 2026-11-03

### Added
- `maki/test/test_backend_live.py`: ten contract checks against a real Ollama server (chat, system/history, streaming, async, usage, the native tool loop, a typed plugin through an `Agent`, 404 and unreachable-server errors), deselected by default; run with `pytest -m network`
- `python -m maki.test.summary_bench`: a live benchmark of the summary tier. On `gemma4:26b` it recalled 4/4 early facts where dropping turns recalled 0/4, with 42% fewer prompt tokens than keeping everything (see `docs/user/agent-memory.md`)
- Shared backend conformance suite (`maki/test/backend_conformance.py`, run by `test_backend_conformance.py`): one set of contract tests applied to Ollama, OpenAI, Anthropic, OpenRouter, llama.cpp and vLLM through per-backend transport fakes. New backends join by writing an `Adapter`
- Summary memory tier: `MemoryPolicy(summarize_older=True, summary_chars=...)`. Turns evicted from a stateful agent's conversation are folded by the model into a running summary kept at the top of the history (sent as text or as structured history), instead of being dropped. It runs before the next task, counts against `token_budget`, falls back to the `[N earlier turn(s) dropped]` note if the summary call fails, can be replaced with `agent.summarizer`, and is saved by `to_dict`/`from_dict`. Also settable under `memory:` in `maki serve` YAML
- Typed tool schemas: native tool specs are now built from a plugin method's type hints (`int`, `float`, `bool`, `list[T]`, `Optional`, `Literal`, `Enum`) and the `Args:` section of its docstring, instead of treating every parameter as a string. Unannotated parameters stay strings
- Tool-call argument validation: the model's arguments are checked against the method signature on both the native and `TOOL:` paths (`"3"` becomes `3`, enum values become enum members, also inside lists; unknown, missing or mistyped arguments, and a null for a required parameter, return a message the model can correct and the method is not called; a null for a parameter with a default uses the default)
- `ToolPolicy` and `Agent(tool_policy=...)`: `max_rounds`, per-tool `retries` for transient errors with exponential backoff and jitter, and opt-in `parallel` execution of one turn's tool calls (results keep the model's order). Methods in a plugin's `DANGEROUS_METHODS` are never retried (unless `retry_dangerous=True`) and a turn containing one runs sequentially. Serialised by `to_dict`/`from_dict`; also settable under `tool_policy:` in `maki serve` YAML
- Tool descriptions use the docstring's summary paragraph instead of only its first line, and `async def` plugin methods (e.g. `image_classifier.classify_image_async`) are now awaited instead of returning a coroutine's repr. Values for unannotated parameters are passed through unchanged. Tokens a plugin spends on helper threads (parallel tools, async tools) count toward the calling thread, so loop token caps see them; `nan`/`inf` are rejected as numeric arguments; one unresolvable annotation no longer disables validation of the others
- `init_backend("provider:model")`: build any backend from one string (`"ollama:gemma4:26b"`, `"openai:gpt-4o"`, or a bare provider for its default model), with a `temperature=` shorthand. Agent YAML accepts the same form in `model:` when no `backend:` is given
- `AgentCallback`, `LoggingCallback` and `Agent(callbacks=[...])`: task, model and tool events (`on_tool_start/end/error/retry`, `on_model_start/end`, `on_task_start/end/error`). A callback that raises is logged and skipped

### Changed
- OpenAI, Anthropic, OpenRouter, llama.cpp and vLLM now classify HTTP errors exactly as the Connector (and so Ollama) always did, through the new `maki.exceptions.error_for_status`: 5xx become `MakiNetworkError` and 408/504 `MakiTimeoutError` (both retried by `execute_task_with_retry`, and a `maki serve` backend failure answers 502/504), while 4xx stay `MakiAPIError` with `status_code`. Before, every status from those SDKs was a `MakiAPIError`: a provider outage was neither retried nor reported as an unavailable backend. 429 (rate limit) is still a `MakiAPIError` everywhere

### Fixed
- `from maki import *` no longer fails when `transformers` is not installed: `HFBackend` is still importable by name but no longer listed in `__all__`
- The live Ollama tests no longer contact the server while pytest merely collects them
- The `HFBackend` tests now skip when `transformers` is missing (they only checked for `torch`), and the Ollama async error path is tested through the real `AsyncConnector`

## [0.4.3] - 2026-11-02

### Added
- `MakiLLama.chat_collect()` accepts `response_format` (`"json"` or a JSON-schema dict), like `chat()`. A structured reply never falls back to the thinking trace

## [0.4.2] - 2026-11-01

### Added
- `MemoryPolicy` and `Agent(memory=...)`: opt-in limits on what an agent keeps and sends, all off by default. `history_mode="messages"` sends a stateful agent's prior turns as structured chat history (backends declare `supports_history`; the others keep the text form), `token_budget` sets the conversation budget, `tool_result_chars` clips plugin results on both the native and `TOOL:` paths, and `history_entry_chars` bounds what `task_history` and `reasoning_history` store. `maki serve` YAML accepts the same fields under `memory:`; `to_dict`/`from_dict` round-trip the policy
- Tiered memory: `MemoryPolicy(pinned_chars=..., recent_turns=..., older_turn_chars=...)`. `agent.remember(key, value, pin=True)` puts a fact in the system message of every call and never evicts it (operator-only and size-capped: a plain `remember()` on a pinned key raises, `/memory/set` answers 409, and neither `clear_memory()` nor `DELETE /memory` removes pins, only `unpin()` does; pins survive `reset_conversation()` and `to_dict()`); the last `recent_turns` turns stay verbatim and older messages are cut to `older_turn_chars`, and cut turns count at their shortened size against the budget. When turns are evicted the first remaining message is prefixed `[N earlier turn(s) dropped]`
- `LLMResponse.cached_tokens` and `Usage.cached_tokens`: prompt tokens served from the provider's cache, reported by the Anthropic and OpenAI backends and by streaming `chat_collect()` on OpenAI-compatible servers such as vLLM and llama.cpp (0 elsewhere)
- `maki/test/memory_bench.py`: an offline benchmark of prompt tokens, recall and history size (`python -m maki.test.memory_bench`)

### Documentation
- New guide `docs/user/agent-memory.md`: what goes wrong in long conversations, the `MemoryPolicy` settings, pinned facts and how to choose values, with measured results. In a live test on Ollama `gemma4:26b` (4096-token window, one run per setting), a 13-message chat that stated a codename in message 1 was answered wrongly by the default setup (`Response: Response: Response:`) and correctly by both policy settings, which sent about 45% less text (108,670 to 59,462 characters). Offline: 51% fewer prompt tokens over 20 turns, and 90% less in a large-tool-result run and in stored history. The token estimate (`len // 4`) ran low on log text, so keep `token_budget` near half of the model's window
- `memory.md` now covers only Obsidian and RAG and links to the new guide; the README, docs index, nav and `agents.md` link to it

## [0.4.1] - 2026-11-01

### Added
- `file_mover` plugin: `move(src, dst, overwrite=False, dry_run=False, create_dirs=False)`, `undo_last()` and `list_moves()` move and rename files and directories identically on Linux, macOS and Windows (pure Python, no shell). Atomic rename on one volume; across volumes it copies, verifies size and SHA-256, moves the copy into place and only then removes the source. Case-only renames work on case-insensitive disks; symlinks move as links. `dst` is always the full new path; conflicts are refused and `overwrite=True` replaces a file with a file only (and cannot be undone). Scope is the operator's: `base_dir` by default, plus `allowed_roots`, or `allow_any_path=True`; the model cannot widen it. Every move is written to a monthly journal in `~/.maki/moves` (`retention_months`, default 12) and `undo_last()` reverses only the latest move, refusing if the item changed since. Windows file-name rules apply on a Windows host, or everywhere with `strict_names=True`. `move` and `undo_last` need `Agent(allow_dangerous_tools=True)`. `list_moves` and `undo_last` only see journal entries inside the plugin's own scope, so agents with different scopes can share a journal safely
- `Agent.load_plugin(name, plugin_path=None, **options)` forwards options to the plugin's `register_plugin(maki, **options)`
- CI runs the `file_mover` tests on macOS and Windows (Windows is best effort)

### Documentation
- `docs/user/plugins.md` lists `file_mover` and `postgres_store` and describes `load_plugin` options; plugin count corrected to 18 in the README and index
- `docs/user/loops.md` and `examples/loop_fix_tests.py`: `on_iteration` is not called for the iteration that ends the loop; the example prints that last event from `result.events`

## [0.4.0] - 2026-10-30

### Added
- Agent loops: `agent.run_loop(goal, requirements, judge)` iterates an agent until every requirement is confirmed. Requirements are checked by one batched call to a separate, stateless judge agent (JSON mode, thinking off, one retry, fail closed), by a user-written argv command (exit code; **not sandboxed**) or by a callable. A loop stops on success, `max_iterations`, `max_seconds`, `max_tokens` (`token_budget`), stall detection (default 3 non-improving iterations; judge-error iterations are skipped), a judge `block`, an agent error or a human `Decision.STOP` from the `on_iteration` hook. Context is `"shared"` (stateful agent) or `"fresh"`; long artifacts are clipped for the judge and the next prompt (`max_artifact_chars`). A human-editable scratchpad and a JSON checkpoint are written every iteration; `resume_loop()` continues after a crash, a cap or an error, an exclusive run lock prevents two runs of one loop, and `run_loop` refuses to overwrite an unfinished loop unless `overwrite=True`. With an `ApprovalStore` the loop suspends before each iteration until approved (reject with a note continues with that note). Agent-drafted requirements are text only and need `approve_requirements()` first. Exported: `Requirement`, `LoopSpec`, `LoopTask`, `LoopEvent`, `LoopResult`, `StopReason`, `Decision`, `run_loop`, `resume_loop`, `approve_requirements`, `draft_requirements`, `LoopBusyError`
- Loops over HTTP: a `judge:` section (and optional `loop:` caps) in the `maki serve` YAML enables `POST /loop` (text requirements only; 202 + server-chosen id), `GET /loop[/{id}]`, replayable `GET /loop/{id}/events` (SSE), `DELETE /loop/{id}` (cancel between iterations), `POST /loop/{id}/resume` and `POST /loop/{id}/approval` (for loops started with `require_approval`). One loop runs at a time; finished loops are pruned after `loop.retention_days` (default 14). `AgentProxy.run_loop()`, `resume_loop()`, `approve_loop()`, `loop_status()` and `cancel_loop()` are the client. `maki serve` refuses to start loops on a non-loopback host without `--api-key`; loop request bodies are limited to 256 KiB. `maki serve` configs also accept `think:` for Ollama
- `WorkflowTask(loop=LoopTask(judge=..., requirements=...))`: the task completes only when its loop succeeds, otherwise it fails and its dependents are skipped. Local agents only; exclusive with `verify=`
- Token usage: `Agent.usage` (prompt, completion, total tokens and calls) counts every backend response, and `LoopSpec.max_tokens` budgets a loop. A counted backend can still be copied and pickled
- New guide `docs/user/loops.md`; loops added to the README, index, agents, workflows and serving docs; examples `loop_fix_tests.py`, `loop_server.yaml`, `loop_remote.py`, `loop_workflow.py`

- Verified workflows (maker/checker): `WorkflowTask(verify=VerifySpec(verify=..., max_revisions=2))`. The result must be accepted by an independent verifier (a callable returning `VerifyResult(Verdict.ACCEPT|REVISE|BLOCK, evidence, fixes)` or a bool, or `agent_verifier(agent_name, criteria)` which asks a *different* agent for a JSON verdict and fails closed) before the task is `COMPLETED`. `REVISE` re-runs the task with `__verification_feedback`/`__previous_result` in its context up to `max_revisions`; `BLOCK`, an exhausted budget or any verifier error fails the task and skips its dependents. Verdict, evidence and history are stored in `WorkflowState.tasks[name]["verification"]` and survive checkpoint/resume. A verifier agent equal to the producing agent is rejected with `ValueError`
- Structured outputs for Ollama: `MakiLLama.chat()`/`async_chat()` accept `response_format` (`"json"` or a JSON-schema dict, sent as Ollama's `format`) and a per-call `think` override; the constructor accepts `keep_alive`. Structured replies never fall back to the thinking trace. New `maki.structured.generate_structured(backend, PydanticModel, prompt)` validates with pydantic and retries with the validation errors fed back, raising `StructuredOutputError` (a `MakiValidationError`) when the budget is exhausted (extra: `structured`)
- Human-approval gate for workflows: `WorkflowTask(approval=ApprovalSpec(key_fn=...))` parks the task as `TaskStatus.AWAITING_APPROVAL` instead of skipping it; downstream tasks stay `PENDING`, `run_workflow(..., approval_store=...)` returns with `last_workflow_state.status == "awaiting_approval"`, and re-running with the same `workflow_id` after `store.approve(...)` resumes. Approval is bound to a content key (a changed key invalidates it), supports expiry and rejection, and fails closed. `LocalApprovalStore` (JSON files) and `InMemoryApprovalStore` provided
- `TaskOutput(text, data)`: an agent may return it from `execute_task_with_retry`; `data` is stored on `WorkflowTask.data` and reaches dependents in their context (previously nothing in Maki populated `WorkflowTask.data`)
- `GateResult(ok, reason)`: conditions may return it; the reason is recorded in `WorkflowState` (`tasks[name]["reason"]`) and `WorkflowTask.gate_reason`
- `MakiLlamaCpp` backend for llama.cpp's `llama serve` (extra: `llamacpp`). Subclasses `MakiOpenAI`, so chat, streaming, async, vision and native tool calling work unchanged; adds `top_k`/`repeat_penalty` passthrough, `reasoning_content` capture, a streaming `chat_collect()` (per-chunk timeout for long local generations), and `health()`, `embed()`/`embed_batch()` (usable as `RagMemory(embedder=llm.embed)`) and `rerank()`. API key optional (`LLAMACPP_API_KEY`); base URL defaults to `http://127.0.0.1:8080/v1` (`MAKI_LLAMACPP_BASE_URL`)
- `MakiVllm` backend for vLLM servers (extra: `vllm`). Subclasses `MakiOpenAI` (chat, streaming, async, vision, native tools unchanged); adds `top_k`/`repetition_penalty` passthrough, structured outputs (`chat_json()` with a JSON schema or pydantic model, `chat_choice()`, `chat_regex()`), concurrent `chat_batch()`/`async_chat_batch()`, `reasoning` capture, `chat_collect()`, and `health()`, `models()`, `embed()`/`embed_batch()` and `rerank()`. LoRA adapters are selected via `model=`. API key optional (`VLLM_API_KEY`); base URL defaults to `http://127.0.0.1:8000/v1` (`MAKI_VLLM_BASE_URL`); model defaults to `Qwen/Qwen2.5-1.5B-Instruct` (`MAKI_VLLM_MODEL`); `maki serve` configs accept `backend: vllm`
- `LLMResponse.reasoning`: optional thinking text for backends that return it separately
- `maki serve` YAML configs accept `backend: llamacpp` (with optional `base_url`) and `backend: openrouter`, which was previously missing

### Documentation
- New guide `docs/user/memory.md` with worked examples for the `obsidian_memory` and `rag_memory` plugins (agent memory across runs, document Q&A, reranking, indexing a vault for semantic search) using vLLM for chat and embeddings; vLLM added to the README, index and quickstart backend lists

### Changed
- `maki serve` builds its agent through `load_server_config()` (the served agent, the optional loop judge and the loop caps); `load_agent_from_config()` is unchanged
- `create_app()` accepts `judge=` and `loop_caps=`; its routes are now module-level handlers on one router, and `_build_backend` is table-driven (no change in behaviour)
- `MakiLlamaCpp` and `MakiVllm` share a new abstract base, `OpenAICompatServer` (`maki/makiOpenAICompat.py`), holding the constructor, `chat_collect()`, reasoning capture, `health()`, `embed()`/`embed_batch()` and `rerank()`; each backend now only declares its defaults and `_server_extra_body()`. Public behaviour is unchanged
- `MakiOpenAI` gained `_request_kwargs()` and `_backend_type` hooks; `MakiOpenRouter` uses them instead of duplicating `_parse_response()`

### Security
- `web_to_md` now fetches with the full SSRF-protected connector. It previously ran with `ssrf_protect=False`, so only IP *literals* in the first URL were checked: a hostname whose DNS pointed at a private or metadata address (e.g. `169.254.169.254`) was fetched, and redirects (`allow_redirects=True`) were never re-validated, so a public page could bounce the fetch to an internal host. Every hostname, including each redirect hop, is now resolved and validated at connect time

### Fixed
- Pinned (SSRF-protected) HTTPS connections sent `Host: <ip>` instead of the real hostname: the connect-time IP swap on `conn._dns_host` was never undone, and urllib3 connects HTTPS connections before writing the request. CDNs such as Fastly answered `421 Misdirected Request` (and Cloudflare/GitHub Pages `403`/`404`) because the Host header no longer matched the SNI name. This was the real cause of the "DNS pinning breaks CDN-hosted sites" workaround (`ssrf_protect=False`) used in several plugins. Verified against pypi.org, docs.python.org, raw.githubusercontent.com, reddit.com, theverge.com, bbc.com, blog.cloudflare.com and GitHub Pages, all of which now return 200 with pinning on

## [0.3.2] - 2026-10-23

### Changed
- New project logo (`img/logo.png`), used by the PyPI page and the documentation site

## [0.3.1] - 2026-10-23

### Fixed
- PyPI project page: the logo did not render because the README used a relative image path. The README is now a short landing page with absolute image and link URLs

### Added
- User documentation site (MkDocs Material) at https://bowlofdata.github.io/maki/docs/, and `[project.urls]` metadata

## [0.3.0] - 2026-09-08

### Added
- RAG support and initial refactoring toward a provider-agnostic architecture
- Equity market data support (`alpaca_data.get_equity_bars`/`get_equity_latest_quote`) and forex market data support (`get_forex_bars`/`get_forex_latest_quote`, via Yahoo Finance) — all four now exposed to LLM tool-calling via `ALLOWED_METHODS` (previously implemented but unreachable through the tool layer, and forex/equities were undocumented)
- Optional-dependency extras: `gui`, `ftp`, `web`, `trends`, `alpaca`, `distributed-redis`, `all`
- `maki/py.typed` marker so downstream type checkers pick up maki's type hints
- `maki.__version__`, resolved from installed package metadata
- `LICENSE` file (MIT), matching what `pyproject.toml` and `README.md` already declared
- `.github/workflows/publish.yml` — PyPI publish workflow via Trusted Publishing (OIDC); requires one-time trusted-publisher setup on pypi.org before it can actually publish

### Changed
- **Packaging**: PyPI distribution renamed from `maki` to `maki-framework` — the name `maki` was already taken on PyPI by an unrelated abandoned package. The import path is unchanged (`import maki` still works); only the `pip install` target and extras syntax change (e.g. `pip install "maki-framework[alpaca]"`)
- `alpaca_trading`'s live-trading gate env var renamed `TRANDING_ALLOW_LIVE` → `MAKI_ALPACA_ALLOW_LIVE` (old name kept as a deprecated, warning-emitting alias)
- **Security**: `Connector` reworked into the single hardened HTTP layer for the whole framework — it owns URL validation, DNS resolution with resolved-IP validation and connect-time pinning (a hostname whose records include any private/reserved address is rejected, and the socket connects to the exact validated IP, closing the DNS-rebinding window; TLS still verifies against the original hostname), timeouts from `maki.config` (the hardcoded 180 s is gone), and the mapping of transport/status failures onto the Maki exception tree (transport timeout & HTTP 408/504 → `MakiTimeoutError`, connection failures & 5xx → `MakiNetworkError`, other 4xx → `MakiAPIError`). A new `AsyncConnector` (httpx) covers the async paths with pre-flight validation
- All outbound HTTP now routes through the hardened layer: `MakiLLama`, `AgentProxy`, and the `web_to_md`, `web_search`, `provider_updates`, `media_search`, and `rag_memory` plugins no longer make raw `requests`/`httpx` calls. Operator-configured endpoints (Ollama base URL, registered remote agents, the RAG embedder) use `allow_private=True` so LAN/loopback deployments keep working; content-derived URLs (web plugins) get the full SSRF treatment
- Connection pinning falls back through the validated address list, so dual-stack hosts whose service listens on one address family only (e.g. `localhost` → `::1` first, server on IPv4) still connect — every attempted address has passed validation
- `MakiLLama` HTTP error classes changed with the unified mapping: 5xx responses now raise the retryable `MakiNetworkError` (previously `MakiAPIError`), and `stream()` failures are classified instead of escaping as raw `requests` exceptions
- `AgentProxy` no longer requires `httpx` (the distributed client now rides on the core `requests`-based layer)
- `Utils.PRIVATE_IP_RANGES`: removed `128.0.0.0/16` (allocated public space, wrongly blocked for decades' worth of hosts) and corrected the TEST-NET labels (`198.18.0.0/15` is the RFC 2544 benchmarking range, not TEST-NET)
- `web_to_md` retries on exception *types* (`MakiNetworkError`) instead of matching exception-name substrings
- **Breaking**: `AgentServer` `/stream` is now `POST` with the same body as `/execute`, so task text stays out of access logs and URL length limits no longer apply; `AgentProxy` updated to match, and its `context` argument — previously dropped by the GET query string — is now forwarded
- **Security**: `AgentServer` API-key comparison is constant-time (`secrets.compare_digest`)
- **Security**: `/execute` no longer echoes internal error details to remote callers — validation errors (`MakiValidationError`/`ValueError`) return 400 with the validation message, backend timeouts return 504 (which `AgentProxy` maps back to `MakiTimeoutError`), network failures 502, and everything else a generic 400/500 body with the full exception logged server-side only; the `/stream` SSE error event is sanitized the same way
- `GET /health` no longer requires the API key, so load-balancer/k8s probes work against authenticated servers
- YAML agent configs: plugin names are validated against `maki.plugins.PLUGIN_REGISTRY` (previously any string reached `importlib`), and served agents keep dangerous tool methods disabled unless the config sets the new `allow_dangerous_tools: true` field
- **Breaking / security**: plugin tool calls are now **fail-closed** — a plugin exposes only the methods named in its class-level `ALLOWED_METHODS`; a plugin without one exposes nothing to `TOOL:` directives (a warning is logged at load time). Destructive methods listed in a plugin's `DANGEROUS_METHODS` (file writes, FTP uploads/downloads/deletes, trade submission/cancellation) additionally require `Agent(allow_dangerous_tools=True)`
- `file_reader`, `file_writer`, `directory_reader`, `ftp_client`, and `web_to_md` now declare `ALLOWED_METHODS`; `file_writer`, `ftp_client`, and `alpaca_trading` mark their destructive methods in `DANGEROUS_METHODS`
- **Packaging**: `pyproject.toml` is the single manifest — `setup.py` and `requirements.txt` removed; version bumped to 0.2.0
- **Breaking**: `PySide6` and `paramiko` are no longer core dependencies — install `maki[gui]` / `maki[ftp]`; core install is just `requests`, `httpx`, `python-dotenv`
- `requires-python` raised to `>=3.10` (the code already used 3.9+/3.10+ syntax); CI matrix now 3.10–3.13
- Plan documents moved from the repo root to `docs/`

### Fixed
- `alpaca_data`'s forex methods depended on `yfinance`, an undeclared dependency (not listed in the `alpaca` extra) — `pip install "maki-framework[alpaca]"` now installs it, and the import is wrapped with the same friendly-error convention as every other optional dependency
- `alpaca_news.get_rss_news` fetched feeds via raw `feedparser.parse(url)`, bypassing the hardened `Connector` entirely (no timeout, no SSRF validation, no Maki error classification) — now routed through `Connector` like every other RSS fetch in the codebase
- `web_search`'s default Reddit User-Agent identified requests as an unrelated downstream project (`maki_newsletter`/`maki_bot`) — now a generic maki identity, still overridable via `MAKI_REDDIT_USER_AGENT`
- `MakiLLama.chat()` computed `elapsed` before checking the response status, and a 200 response with a non-JSON body leaked a raw `json.JSONDecodeError`; both now go through the hardened layer (`MakiAPIError` for invalid JSON)
- `rag_memory._ollama_embed` called `Connector.post()`, a method that did not exist (the old `Connector` only had `simple`/`version`) — embedding via Ollama would have crashed with `AttributeError`; the reworked instance API makes the call real
- `LocalStateStore` checkpoint writes are now atomic (temp file + `os.replace`) — a crash mid-save no longer leaves a corrupt checkpoint, which is the scenario checkpointing exists for; applies to both `save_workflow` and `update_task`
- Workflow IDs that sanitize to the same filename/Redis key (e.g. `a/b` and `a_b`) no longer overwrite each other's state — sanitized IDs get a short hash suffix (IDs that need no sanitization are unchanged)
- `MakiLLama.pull()` crashed with `TypeError` on the first progress chunk (`log.info(..., end="\r")`); progress is now logged at ~10% intervals
- `AgentProxy` streaming raised `httpx.ResponseNotRead` on non-2xx responses instead of the mapped Maki error, and the circuit breaker never recorded the failure
- `Utils.convert64` rejected any path under a symlinked directory (e.g. `/tmp` on macOS); now resolves symlinks and optionally enforces containment via a new `allowed_dirs` parameter. It also returns a base64 `str` (as documented) instead of `bytes`
- `MakiLLama.__call__` silently dropped the `system` and `images` kwargs
- `HFBackend.stream()` ignored the configured `GenerationConfig` and streamed with defaults
- `Utils.cleanup_response` kept no reference to the scheduled `aclose()` task, so the cleanup could be garbage-collected before running
- `PluginHandler.load_plugin` fell through to calling a module object (always `TypeError`); now raises a clear `MakiValidationError` naming the plugin
- `ChatSession` streaming lost both turns of history when the consumer abandoned the stream mid-way
- Ten plugins (`trend_search`, `web_search`, `provider_updates`, `media_search`, `rag_memory`, `obsidian_memory`, and the four `alpaca_*` plugins) declared `ALLOWED_METHODS` only at module level, where tool-call validation (which reads the plugin instance) never saw it — their whitelists were silently ineffective. The lists are now mirrored onto the plugin classes

### Removed
- Dead `media_search` plugin (a Pexels stock-photo integration, already deleted from `PLUGIN_REGISTRY` in a prior commit) — removed its leftover bytecode artifacts and its stale mention in `CLAUDE.md`
- Stale `maki_newsletter` packaging exclude in `pyproject.toml`, and business/planning docs (`docs/IDEAS_startup_investor_report.md`, `docs/news_letter_plan.md`) untracked from the repo — content preserved locally, just no longer shipped
- Stale root-level files: `local_llm.py`, `local_llm_v2.py`, `orchestrator.py`, `review.md`, `examples/demo_implementation.py` (all referenced the deleted `Maki` class or were pre-package copies)
- `Utils.compose_url` (110 lines of URL sanitisation serving no remaining caller), `Utils._validate_port`, and `maki/urls.py` (`Actions` enum, `GENERIC_LLAMA_URL`) — dead since the `Maki` class was removed; the hardened `Connector` is the one place URLs are validated now
- `Connector.simple()` / `Connector.version()` static methods (unused; replaced by the instance `get`/`post`/`delete` API)

---

## [0.1.0] — 2025

### Added
- **Agent system** — `Agent` class with task execution, memory (remember/recall/clear), conversation history, plugin support, and step-by-step reasoning via `PluginHandler` and `ReasoningEngine` mixins
- **AgentManager** — orchestrates multiple agents with `assign_task`, `coordinate_agents`, `collaborative_task`, and `run_workflow`
- **Workflow engine** — `WorkflowTask` / `WorkflowState` with topological sort, retry logic, and optional parallel execution
- **Ollama backends** — `Maki` (single-turn generate API) and `MakiLLama` (full chat API with streaming, async, multi-turn sessions); convenience factory functions `gemma3()`, `qwen()`, `llama()`, `mistral()`
- **HuggingFace backend** — `HFBackend` for direct Transformers integration with quantization and device selection (no Ollama required)
- **Plugin system** — plugins triggered by `TOOL:` directives in LLM output; built-in plugins: `file_reader`, `file_writer`, `directory_reader`, `web_to_md`, `ftp_client`
- **Alpaca trading support** — integration for brokerage operations
- **OCR plugin** — image-to-text via external OCR tooling
- **Infrastructure layer** — `Connector` HTTP client with SSRF protection, error classification, timeout handling, and rate limiting
- **Shared data classes** — `Message`, `GenerationConfig`, `LLMResponse` in `objects.py`
- **Custom exception hierarchy** — `MakiNetworkError`, `MakiTimeoutError`, `MakiAPIError`, `MakiValidationError`
- **Lazy loading** — `__init__.py` defers module imports until first access
- **Logging** — `configure_logging()` in `logging_config.py`; not auto-configured on import

### Security
- SSRF protection on all outbound URLs (loopback allowed for local Ollama)
- FTP/SFTP remote path traversal fixes
- Plugin path injection hardening
- Robust LLM output parsing to prevent injection via model responses
- Connection pooling and rate limiting added to HTTP layer
- Bounded conversation history using `deque(maxlen=1000)`

### Fixed
- Backend return type consistency across all LLM backends
- Mixin contracts enforced between `Agent`, `PluginHandler`, and `ReasoningEngine`
- Temperature validation and payload construction
- Workflow dependency resolution and parallel execution race conditions
- Undefined logger reference in `utils.py`
- ChatSession system prompt mutation bug
- FTP absolute path injection
