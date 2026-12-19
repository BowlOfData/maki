# Interceptors

Callbacks watch a run and can never change it. Interceptors **decide**: they see every model call and every tool call of an agent and may change it or stop it. Use them to mask secrets, forbid tools, cap arguments, or repair a malformed tool call from a small model.

```python
from maki import Agent, Block, DenyTools, Interceptor, MaxArgChars, Redact

class NoShell(Interceptor):
    def before_tool(self, agent, call):
        if call.name.startswith("shell__"):
            return Block("shell access is off in this deployment")

agent = Agent("helper", backend,
              middleware=[Redact(), DenyTools(deny=["file_writer__*"]), MaxArgChars(4000), NoShell()])
```

## The three hooks

All are optional. Return `None` to leave things as they are.

| Hook | Sees | May return |
|---|---|---|
| `before_model(agent, messages)` | the messages about to be sent, the system prompt first as `Message("system", ...)` | a new list of `Message`, or `Block(reason)` |
| `after_model(agent, response)` | the model's `LLMResponse` | a changed `LLMResponse` (text, or `tool_calls`), or `Block(reason)` |
| `before_tool(agent, call)` | one `ToolCall` (`plugin__method` and its arguments) | a changed `ToolCall`, or `Block(reason)` |

- `before_model` changes what the model sees for that call only. The conversation memory keeps the original, and the hook runs again on every round.
- Callbacks and the model spans of a run trace see what was actually sent (after `before_model`) and the response after `after_model`. Interceptors guard the model and the tools, not storage: the task text in `on_task_start`, the stored conversation memory and task history, and checkpoints keep the original text (a trace and a checkpoint apply their own masking; use `Agent(trace=TraceCallback(path, include_content=False))` to keep content out of traces).
- Hooks are plain synchronous methods; an `async def` hook returns a coroutine, which counts as an unusable return and stops the call.
- Order: `before_*` hooks run in list order, `after_model` in reverse (like layers of an onion).
- Interceptors can be called from several threads at once (parallel tool calls): keep them thread-safe.

## They fail closed

An interceptor that raises, or returns something unusable, stops the call it was looking at. A rule that quietly stops applying is worse than a task that fails. Only a deliberate `Block` is not an error.

- **Blocked tool call:** the task goes on. The model receives `Error: tool call blocked by policy: <reason>. Do not repeat this call; use a different approach or answer without it.` as the tool's result, so a small model is told why and not to retry the same call. The call is not run, and callbacks see `on_tool_start` then `on_tool_error`.
- **Failing interceptor in `before_tool`:** the call is blocked the same way, with a generic reason (`interceptor 'X' failed (ValueError)`; the exception text goes to the log, not to the model).
- **Blocked or failing model hook:** the task raises `InterceptorBlocked` (a block) or `InterceptorError` (a failure), and nothing is sent.

Interceptors run **before** the agent's own tool checks (allowed methods, `DANGEROUS_METHODS`, argument types), so an interceptor can narrow what a tool may do and never widen it: rewriting a call into a dangerous method still needs `allow_dangerous_tools=True`.

## Built-ins

| Interceptor | Does |
|---|---|
| `Redact(patterns=(), replacement="***")` | masks credential-looking query parameters (`?api_key=...`) and your regular expressions in every message, the system prompt, tool-call arguments and the answer |
| `DenyTools(deny=(), allow=None)` | blocks tools by `plugin__method` name (`*` and `?` match); `allow` blocks everything not listed; deny wins |
| `MaxArgChars(limit)` | blocks a call with a text argument longer than `limit` (it blocks instead of cutting: a cut argument changes what the tool does) |

## Asking a person: `ToolApproval`

`ToolApproval` holds a tool call until someone approves it. By default it covers the methods a plugin marks as dangerous (file writes, FTP transfers, trades); pass `tools=["file_writer__*"]` (or `["*"]`) to choose.

```python
from maki import Agent, ToolApproval, ask_on_console

agent = Agent("writer", backend, allow_dangerous_tools=True,
              middleware=[ToolApproval(ask=ask_on_console)])
```

```text
[writer] wants to run: file_writer__write_file({"path": "notes.md", "content": "..."})
Allow? [y/N, or type a reason to refuse]:
```

`ask` can be any function `(agent, call) -> True | False | "reason"`: a GUI dialog, a chat message, a policy check. A refusal, with or without a reason, goes back to the model as the tool's result (`a person refused this call: <reason>`), and the task continues. Without a terminal, `ask_on_console` refuses: nobody is there to say yes.

When the person is somewhere else, use a store instead. The call is written as a pending request and the run waits for an answer, up to `timeout` seconds (default 300):

```python
from maki.agents import LocalApprovalStore

agent = Agent("writer", backend, allow_dangerous_tools=True,
              middleware=[ToolApproval(store=LocalApprovalStore(), timeout=600)])
```

```bash
maki approvals list                                  # tools-writer  file_writer__write_file-3fa2...  12s ago  file_writer__write_file({...})
maki approvals approve tools-writer file_writer__write_file-3fa2...
maki approvals reject tools-writer file_writer__write_file-3fa2... --note "write to drafts/ instead"
```

Rules:

- **One approval, one call.** An approval is bound to the call's name and arguments (a hash), and is used up by that call: the next call, even an identical one, asks again. Parallel identical calls cannot share one approval.
- **Approval does not widen what the agent may do.** A dangerous method still needs `Agent(allow_dangerous_tools=True)`. Calls the agent would refuse anyway (unknown tool, method not allowed, dangerous without the flag, bad arguments) are refused without asking anyone.
- **No answer is a no.** A timeout refuses the call and removes the request.
- **Only a decision made while the call waits counts.** A decision already on file when a call starts (a late answer to a call that timed out, for example) is dropped and the person is asked again, so it can never approve a later call. Spent and expired requests are removed, so a store does not grow.
- Summaries show the call's arguments with credential-looking query parameters (`?api_key=...`) masked. Characters that could make a call look like another one (terminal escapes, text-direction overrides, invisible characters) are shown as `\uNNNN`. A call longer than 20,000 characters is cut in the middle with a marker saying how much is hidden; refuse a call you cannot see whole.
- `approval.answer(agent_name, id, approve, note=...)` decides a request in step with the waiting call: an answer either counts or, if the call has already timed out or been answered, raises `KeyError`. It is never reported as accepted and then lost. `POST /approvals/{id}` uses it (a late answer gets `404`).
- The agent's task lock is held while it waits, so other tasks for the same agent wait too.
- With a [checkpoint](checkpoint.md), a run killed while waiting asks again for the same call on `resume()`. A request still pending with the same content is reused and an answer given after the run resumed counts; one given while nothing waited is dropped (see above).
- On `maki serve`, see the next section.

### Approval on a server

Add an `approvals:` section to the server YAML. People answer over HTTP, and tasks run in the background so that no request stays open while someone decides:

```yaml
allow_dangerous_tools: true
plugins: [file_writer]
approvals:
  tools: ["file_writer__*"]   # optional; default: the methods plugins mark as dangerous
  timeout: 600                # optional; seconds a call waits before it is refused (default 600)
```

| Endpoint | Does |
|---|---|
| `POST /tasks` | runs a task in the background; answers `202 {task_id, trace_id}` |
| `GET /tasks/{task_id}` | `status` (`queued`, `running`, `done`, `failed`), `result` or `error` (`{status, detail}`), and the pending `approvals` while it waits |
| `GET /approvals` | the calls waiting for a person: `[{id, summary, requested_at, task_id}]` |
| `POST /approvals/{id}` | `{"approve": true}` or `{"approve": false, "note": "why"}`; the note goes to the model |

On such a server `/execute` and `/stream` answer `409` and point to `/tasks`. `AgentProxy` reads `"approvals": true` from `/info` and switches by itself: `proxy.execute_task(...)` submits, polls, and returns the answer once someone has decided. `proxy.list_approvals()` and `proxy.answer_approval(id, approve, note)` answer from Python.

- Give approvers their own key. Start the server with `MAKI_APPROVER_KEY` (or `--approver-key`) set: `/approvals` (and `POST /loop/{id}/approval` for [loops](loops.md)) then accept only that key, and the API key that submits tasks gets `401` there, so a caller cannot approve its own tool calls. The approver key does not run tasks either. Give it only to the people who approve:

    ```bash
    MAKI_API_KEY=... MAKI_APPROVER_KEY=... maki serve --config agent.yaml --host 0.0.0.0
    ```

    From Python, pass it as `AgentProxy(..., approver_key=...)`; it is sent to `list_approvals()`, `answer_approval()` and `approve_loop()` only.
- `maki serve` refuses to start with `approvals:` on a non-loopback address without both an API key and an approver key, or with the approver key equal to the API key. On loopback it starts without an approver key but warns that callers can then approve their own calls. A config whose `approvals:` covers the default (dangerous) tools while `allow_dangerous_tools` is false is refused too: nobody would ever be asked.
- If `AgentProxy` loses contact while polling, it retries a few times (`poll_retries`, default 5) and then raises a non-retryable `MakiAPIError` naming the task: retrying the whole call would run the task, and its tools, twice.
- Tasks run one at a time, at most 32 wait (`503` beyond), and finished tasks are kept for an hour. Tasks and pending approvals live in memory: a restart loses them.
- `/tasks` also works on a server without approvals, for callers that prefer polling to a long request.

## On a `maki serve` server

The same built-ins can be chosen by name in the server YAML. Nothing is imported from the config, so a config file cannot run code.

```yaml
middleware:
  - redact
  - deny_tools: {deny: ["file_writer__*"]}
  - max_arg_chars: 4000
```

Tool calls made on the server therefore pass the interceptors, also when the client is an `AgentProxy` on another machine. A bad `middleware:` section fails at startup, before the backend is built.

Over HTTP a blocked model call answers `403` with the reason the interceptor gave, and a failing interceptor `500` (details stay in the server log). `/stream` answers `409` when an interceptor checks responses (`after_model`, which includes `redact`): use `/execute` there.

## Limits

- **Model hooks need typed messages.** The native tool loop always runs over typed messages (all built-in backends support them), so `before_model`/`after_model` see every round; a backend with native tools but without `supports_typed_messages` is refused with a `MakiValidationError`. Tool hooks work everywhere.
- **Streaming:** `stream_task` runs `before_model` but refuses any `after_model` interceptor (including `Redact`, which also masks answers), because the text has left before it can be checked. Use `execute_task`.
- `AgentManager`'s own synthesis calls (`final_synthesis`) are not agent calls and are not intercepted; the agents it runs are.
- `AgentProxy` has no client-side interceptors yet; configure the server's `middleware:` instead.
- Interceptors are not saved in a checkpoint: pass them again when you create the agent that resumes.
