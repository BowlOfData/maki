# Agent loops

A loop gives an agent a goal and a list of requirements, then lets it iterate until every requirement is met. After each attempt the requirements are checked, the failures are fed back to the agent, and it tries again. Use it for work that needs several passes: fixing code until the tests pass, rewriting text until it meets a brief, gathering data until nothing is missing.

```python
from maki.agents import Agent, Requirement

result = writer.run_loop(
    "Write a product description for the Aurora water bottle.",
    ["Between 40 and 80 words", "Mentions that it is dishwasher safe"],
    judge=reviewer,           # a separate, stateless agent
    max_iterations=5,
)
print(result.stop_reason, result.iterations)
print(result.artifact)
```

`writer` must be created with `stateful=True` (the default `context="shared"` keeps one conversation) or you must pass `context="fresh"`. `reviewer` must be a different, stateless agent. Back it with a JSON-capable model with thinking off; on Ollama create it with `MakiLLama(json_format=True, think=False)`, on llama.cpp with `MakiLlamaCpp(json_format=True, think=False)`.

## Requirements and who checks them

| Kind | How to write it | Checked by |
|---|---|---|
| Text | a plain string, or `Requirement("id", "text")` | one batched call to the judge agent per iteration |
| Command | `Requirement("tests", "pytest passes", command=["pytest", "-q"])` | the command's exit code |
| Callable | `Requirement("short", "under 100 chars", check=lambda text: len(text) < 100)` | your function |

!!! warning "Commands are not sandboxed"
    A command runs as you, with no shell, a minimal environment, a timeout and a process-group kill. It can run whatever the agent just wrote. Commands and callables come only from code you write; requirements an agent drafts (`draft_requirements`) are text only and need `approve_requirements()` before they can run.

## When a loop stops

`result.stop_reason` is one of:

| Reason | Meaning |
|---|---|
| `succeeded` | every requirement passed |
| `max_iterations` | the iteration cap was reached |
| `timeout` | `max_seconds` of wall-clock time passed |
| `token_budget` | `max_tokens` (maker plus judge) was crossed |
| `stalled` | no improvement for `stall_limit` iterations (default 3) |
| `blocked` | the judge says the goal cannot be met as written (only when some requirement still fails: success wins) |
| `stopped` | your `on_iteration` hook returned `Decision.STOP`, or an approval was rejected |
| `error` | the agent raised an error |
| `suspended` | waiting for a human approval |

Long artifacts are cut in the middle (marked) before the judge and the next prompt see them: `max_artifact_chars`, default 20000, `None` for no limit. Command checks, callable checks and `result.artifact` always get the full text. Reusing the `loop_id` of an unfinished loop is refused: use `resume_loop`, a new id, or `overwrite=True`.

Caps are checked between iterations, so a model call in flight finishes first. The token budget can overshoot by one iteration. Tokens come from the backends' reported usage (`agent.usage`); a backend that reports none counts as zero.

## Watching and steering

`on_iteration` is called with each `LoopEvent` before the next iteration starts, so it is not called for the iteration that ends the loop (read that one from `result.events[-1]`). It can stop the loop or give the agent a note to address next:

```python
from maki.agents import Decision

def hook(event):
    if event is None:                  # before the first iteration
        return None
    print(event.summary(), event.tokens, "tokens")
    return Decision.proceed("keep it under 60 words") if event.passing == 0 else None

writer.run_loop(goal, reqs, judge=reviewer, on_iteration=hook)
```

Every iteration also writes a **scratchpad** (`~/.maki/loops/<id>/scratchpad.md`) with the current judge feedback and the agent's own notes. You can edit the feedback and notes while the loop runs; the engine section is restored if you touch it.

## Resuming

State is checkpointed to `~/.maki/loops/<id>/state.json` after every iteration. `resume_loop(agent, judge, spec)` continues after a crash, a cap, an error or a suspension, with the same goal and requirements. If a requirement's text or command changed, the resume is refused. Only one process can run a loop at a time (`LoopBusyError`). Over HTTP a resume keeps the loop's original token budget (within the server cap) unless you send a new `max_tokens`; a loop that already spent its budget stops again at once, so raise it when you resume.

## Human approval before each iteration

Pass an `ApprovalStore` and the loop asks before every iteration, then returns `suspended` until someone answers:

```python
from maki.agents import LocalApprovalStore

store = LocalApprovalStore()
result = writer.run_loop(goal, reqs, judge=reviewer, approvals=store, loop_id="demo")   # -> "suspended"
store.approve("demo", "loop-gate")                  # or store.reject("demo", "loop-gate", note="try X")
writer.resume_loop(goal, reqs, judge=reviewer, approvals=store, loop_id="demo")
```

Approve lets the next iteration run. Reject with a note continues with that note; reject without a note stops the loop.

## Loops over HTTP

Serve an agent with a `judge:` section and loops become available:

```yaml
name: writer
backend: ollama
model: gemma4:26b
think: false
stateful: true
judge:
  backend: ollama
  model: gemma4:26b
loop:
  max_iterations: 20     # caps for remote loops
  max_seconds: 3600
  max_tokens: 200000
  retention_days: 14     # finished loops older than this are deleted
  require_approval: false  # true: every remote loop waits for a person before each iteration
```

| Endpoint | Purpose |
|---|---|
| `POST /loop` | start a loop; returns 202 and an id. Fields: `goal`, `requirements`, `max_iterations`, `max_seconds`, `max_tokens`, `stall_limit`, `context`, `use_plugins`, `require_approval` |
| `GET /loop`, `GET /loop/{id}` | list loops, or one loop's status (includes `tokens` and `pending_approval`) |
| `GET /loop/{id}/events` | server-sent events; replay with `Last-Event-ID` or `?after=N` |
| `DELETE /loop/{id}` | cancel after the current iteration |
| `POST /loop/{id}/approval` | answer a suspended loop: `{"approve": true, "note": ""}`; needs the approver key when the server has one |
| `POST /loop/{id}/resume` | continue a stopped, interrupted or approved loop |

`maki serve` refuses to start with a `judge:` section on a non-loopback host unless `--api-key` is set. Loop request bodies are limited to 256 KiB (413).

Remote loops accept **text requirements only**; a command or any other field is rejected with 400. The server runs one loop at a time (409 when busy), answers 503 when no judge is configured, and the served agent never judges its own work.

```python
from maki.distributed.proxy import AgentProxy

proxy = AgentProxy("http://127.0.0.1:8123", timeout=120)
result = proxy.run_loop(goal, ["Between 40 and 80 words"], max_iterations=5, max_tokens=50_000)

gated = proxy.run_loop(goal, reqs, require_approval=True)      # ends "suspended"
approver = AgentProxy("http://127.0.0.1:8123", approver_key=APPROVER_KEY)
approver.approve_loop(gated.loop_id, True)                     # the person who approves
proxy.resume_loop(gated.loop_id)                               # the caller continues
```

To keep approving to the people who should approve, start the server with an approver key (`MAKI_APPROVER_KEY`, or `--approver-key`), different from the API key. `POST /loop/{id}/approval` then accepts only that key, so whoever starts a loop cannot approve it; the approver key cannot start, steer or resume loops. Without an approver key, anyone holding the API key can approve, and `maki serve` warns about it at startup.

`require_approval` in `POST /loop` is the caller's choice, so a caller can also start a loop with no gate at all. To make every remote loop wait for a person, set `require_approval: true` under `loop:` in the server YAML: then the caller's value is ignored, loops resumed later are gated too, and `maki serve` refuses to start on a non-loopback address without an approver key. The same key covers tool approvals (see [Approval on a server](middleware.md#approval-on-a-server)).

!!! note
    Cancel and the token budget take effect between iterations.

## In workflows

```python
from maki.agents import LoopTask, WorkflowTask

WorkflowTask("draft", "writer", "Write the announcement",
             loop=LoopTask(judge="reviewer", requirements=["Under 80 words"], max_tokens=40_000))
```

The task completes only when its loop succeeds; any other outcome fails it and skips the tasks that depend on it. Loop tasks run on local agents, not remote proxies, and cannot be combined with `verify=`. A resumed workflow resumes the loop if its goal and requirements are unchanged.

See `examples/loop_fix_tests.py`, `loop_server.yaml`, `loop_remote.py` and `loop_workflow.py`.
