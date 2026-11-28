"""Interceptors: code that sees every model call and tool call of an agent and may change or stop it.

Callbacks (``maki.callbacks``) watch and can never affect a run: one that raises is logged and skipped.
Interceptors decide, so they are the opposite: **fail closed**. An interceptor that raises (any
exception but a deliberate block) stops the call it was looking at, because a safety rule that
silently stops applying is worse than a task that fails.

    class NoShell(Interceptor):
        def before_tool(self, agent, call):
            if call.name.startswith("shell__"):
                return Block("shell access is off in this deployment")

    agent = Agent("helper", backend, middleware=[Redact(), DenyTools(deny=["file_writer__*"]), NoShell()])

Hooks (all optional; return ``None`` to leave the thing as it is):

* ``before_model(agent, messages)``: *messages* is the list about to be sent, with the system prompt
  first as a ``Message("system", ...)``. Return a new list (or a :class:`Block`) to change what the model sees.
  The change is for that call only; the conversation memory keeps the original.
* ``after_model(agent, response)``: return a changed :class:`~maki.objects.LLMResponse` (its text, or its
  ``tool_calls``, e.g. to repair a malformed call from a small model) or a :class:`Block`.
* ``before_tool(agent, call)``: return a changed :class:`~maki.objects.ToolCall` or a :class:`Block`. The
  agent's own checks (allowed methods, dangerous tools, argument types) run *after* interceptors, so an
  interceptor can narrow what a tool may do but never widen it.

Blocking a tool call does not fail the task: the model gets the reason as the tool's result and can try
something else. Blocking a model call raises :class:`InterceptorBlocked`.

Interceptors run in list order for ``before_*`` hooks and in reverse order for ``after_model``. They may be called from
several threads at once (parallel tool calls) and must be thread-safe. Streaming (``stream_task``) supports
``before_model`` but refuses ``after_model`` interceptors: the text has left before it can be checked.
"""
import copy
import fnmatch
import logging
import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .connector import redact
from .exceptions import MakiError
from .objects import LLMResponse, Message, ToolCall

logger = logging.getLogger(__name__)

BLOCKED_TOOL_NOTE = "Do not repeat this call; use a different approach or answer without it."


class InterceptorError(MakiError):
    """An interceptor failed, returned something unusable, or cannot run on this path; the call did not happen."""


class InterceptorBlocked(MakiError):
    """An interceptor stopped a model call (a blocked tool call is reported to the model instead)."""


@dataclass
class Block:
    """Returned by a hook to stop what it was looking at, with a reason a person (and the model) can read."""
    reason: str


class Interceptor:
    """Base class: override the hooks you need. See the module docstring."""
    name: str = ""

    @property
    def label(self) -> str:
        return self.name or type(self).__name__

    def before_model(self, agent: Any, messages: List[Message]) -> "Optional[List[Message] | Block]":
        return None

    def after_model(self, agent: Any, response: LLMResponse) -> "Optional[LLMResponse | Block]":
        return None

    def before_tool(self, agent: Any, call: ToolCall) -> "Optional[ToolCall | Block]":
        return None


def blocked_tool_message(reason: str) -> str:
    """What the model reads when a tool call is blocked: the reason, and a nudge not to retry the same call."""
    return f"Error: tool call blocked by policy: {reason.strip().rstrip('.')}. {BLOCKED_TOOL_NOTE}"


def _overrides(interceptor: Interceptor, hook: str) -> bool:
    """True when *interceptor* defines *hook*: in its class, or assigned on the instance (a silently ignored
    hook would be a rule that does not apply)."""
    return hook in getattr(interceptor, "__dict__", {}) or getattr(type(interceptor), hook, None) is not getattr(
        Interceptor, hook)


class InterceptorChain:
    """The interceptors of one agent, run with the fail-closed rules. Cheap to build; holds no state."""

    def __init__(self, interceptors: Optional[Sequence[Interceptor]] = None):
        self.interceptors: List[Interceptor] = list(interceptors or ())

    def __bool__(self) -> bool:
        return bool(self.interceptors)

    @property
    def has_model_hooks(self) -> bool:
        return any(_overrides(i, "before_model") or _overrides(i, "after_model") for i in self.interceptors)

    @property
    def has_after_model(self) -> bool:
        return any(_overrides(i, "after_model") for i in self.interceptors)

    def _call(self, interceptor: Interceptor, hook: str, *args: Any) -> Any:
        try:
            return getattr(interceptor, hook)(*args)
        except (InterceptorBlocked, InterceptorError):
            raise
        except Exception as exc:  # fail closed: a broken rule must not turn into no rule
            logger.error("Interceptor %s failed in %s: %s", interceptor.label, hook, exc, exc_info=True)
            raise InterceptorError(f"interceptor '{interceptor.label}' failed in {hook} "
                                   f"({type(exc).__name__}); the call was not made") from exc

    # -- model ---------------------------------------------------------

    def before_model(self, agent: Any, system: Optional[str],
                     messages: List[Message]) -> Tuple[Optional[str], List[Message]]:
        """Run ``before_model`` over *system* + *messages*; returns the system prompt and messages to send."""
        if not self.interceptors:
            return system, messages
        view = ([Message("system", system)] if system else []) + [copy.copy(m) for m in messages]
        for interceptor in self.interceptors:
            if not _overrides(interceptor, "before_model"):
                continue
            result = self._call(interceptor, "before_model", agent, list(view))
            if result is None:
                continue
            if isinstance(result, Block):
                raise InterceptorBlocked(f"interceptor '{interceptor.label}' blocked the model call: {result.reason}")
            if not isinstance(result, list) or not all(isinstance(m, Message) for m in result):
                raise InterceptorError(f"interceptor '{interceptor.label}' returned something other than "
                                       "a list of Message (or None, or a Block) from before_model")
            view = result
        new_system: Optional[str] = None
        if view and view[0].role == "system":
            new_system, view = view[0].content, view[1:]
        if any(m.role == "system" for m in view):
            raise InterceptorError("before_model left a system message after the first message; "
                                   "the system prompt can only be the first")
        return new_system, view

    def after_model(self, agent: Any, response: LLMResponse) -> LLMResponse:
        for interceptor in reversed(self.interceptors):
            if not _overrides(interceptor, "after_model"):
                continue
            result = self._call(interceptor, "after_model", agent, response)
            if result is None:
                continue
            if isinstance(result, Block):
                raise InterceptorBlocked(f"interceptor '{interceptor.label}' blocked the model response: "
                                         f"{result.reason}")
            if not isinstance(result, LLMResponse) or not isinstance(result.content, str):
                raise InterceptorError(f"interceptor '{interceptor.label}' returned something other than an "
                                       "LLMResponse with text (or None, or a Block) from after_model")
            response = result
        return response

    # -- plain prompt paths ---------------------------------------------

    def prepare(self, agent: Any, prompt: str, system: Optional[str] = None,
                history: Optional[List[Message]] = None) -> Tuple[str, Optional[str], Optional[List[Message]]]:
        """Run ``before_model`` for a call made as ``chat(prompt, system=, history=)``; returns the three, changed."""
        if not self.interceptors:
            return prompt, system, history
        new_system, view = self.before_model(agent, system, list(history or ()) + [Message("user", prompt)])
        if not view or view[-1].role != "user":
            raise InterceptorError("before_model must leave the user's message last for a plain chat call")
        new_history = view[:-1]
        return view[-1].content, new_system, (new_history if new_history or history is not None else None)

    @staticmethod
    def kwargs(system: Optional[str], history: Optional[List[Message]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        if system is not None:
            out["system"] = system
        if history is not None:
            out["history"] = history
        return out

    def guard_chat(self, agent: Any, fn: Callable[..., LLMResponse], prompt: str, system: Optional[str] = None,
                   history: Optional[List[Message]] = None) -> LLMResponse:
        """``fn(prompt, system=, history=)`` with the interceptors around it."""
        prompt, system, history = self.prepare(agent, prompt, system, history)
        return self.after_model(agent, fn(prompt, **self.kwargs(system, history)))

    # -- tools ------------------------------------------------------------

    def before_tool(self, agent: Any, call: ToolCall) -> ToolCall:
        """The call to run, possibly changed. Raises :class:`InterceptorBlocked` (with the reason) when stopped,
        also when an interceptor failed or returned nonsense: a tool call is never run past a broken rule."""
        for interceptor in self.interceptors:
            if not _overrides(interceptor, "before_tool"):
                continue
            try:
                result = self._call(interceptor, "before_tool", agent, call)
            except InterceptorError as exc:
                raise InterceptorBlocked(str(exc)) from exc
            if result is None:
                continue
            if isinstance(result, Block):
                raise InterceptorBlocked(result.reason)
            if (not isinstance(result, ToolCall) or not isinstance(result.name, str) or not result.name
                    or not isinstance(result.args, dict)):
                raise InterceptorBlocked(f"interceptor '{interceptor.label}' returned something other than a "
                                         "ToolCall (or None, or a Block) from before_tool")
            call = result
        return call


# ----------------------------------------------------------------------
# Built-in interceptors (also selectable by name in the `maki serve` YAML)
# ----------------------------------------------------------------------

_MAX_DEPTH = 12  # arguments nested deeper than this are not walked; see the two helpers for what happens to them


def _strings(value: Any, fn: Callable[[str], str], depth: int = 0, deep: str = "***") -> Any:
    """*value* with *fn* applied to every string in it. Whatever lies deeper than ``_MAX_DEPTH`` is replaced by
    *deep*: a secret must not escape masking just because it is buried."""
    if depth > _MAX_DEPTH:
        return deep
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, dict):
        return {k: _strings(v, fn, depth + 1, deep) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strings(v, fn, depth + 1, deep) for v in value]
    return value


def _longest_string(value: Any, depth: int = 0) -> int:
    """Length of the longest string in *value*; anything deeper than ``_MAX_DEPTH`` counts as unboundedly long,
    so a payload buried in nesting cannot slip under a size limit."""
    if depth > _MAX_DEPTH:
        return sys.maxsize
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return max((_longest_string(v, depth + 1) for v in value.values()), default=0)
    if isinstance(value, (list, tuple)):
        return max((_longest_string(v, depth + 1) for v in value), default=0)
    return 0


def _string_list(value: Any, what: str) -> List[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and v for v in value):
        raise ValueError(f"{what} must be a list of non-empty strings, got {value!r}")
    return list(value)


class Redact(Interceptor):
    """Masks secrets in everything that goes to or comes from the model.

    Always masks credential-looking query parameters (``?api_key=...``, as ``maki.connector.redact`` does);
    *patterns* adds your own regular expressions (an internal token format, e-mail addresses, ...).
    Applies to every message, the system prompt, tool-call arguments and the model's answer.
    """
    name = "redact"

    def __init__(self, patterns: Sequence[str] = (), replacement: str = "***"):
        self.patterns = []
        for pattern in _string_list(patterns, "redact patterns") if patterns else []:
            try:
                self.patterns.append(re.compile(pattern))
            except re.error as exc:
                raise ValueError(f"invalid redact pattern {pattern!r}: {exc}") from exc
        if not isinstance(replacement, str):
            raise ValueError("redact replacement must be a string")
        self.replacement = replacement

    def _mask(self, text: str) -> str:
        text = redact(text)
        for pattern in self.patterns:
            text = pattern.sub(self.replacement, text)
        return text

    def before_model(self, agent: Any, messages: List[Message]) -> List[Message]:
        for m in messages:
            m.content = self._mask(m.content)
            if m.tool_calls:
                m.tool_calls = [ToolCall(c.id, c.name, _strings(c.args, self._mask)) for c in m.tool_calls]
        return messages

    def after_model(self, agent: Any, response: LLMResponse) -> LLMResponse:
        masked = copy.copy(response)
        masked.content = self._mask(response.content)
        if response.reasoning:
            masked.reasoning = self._mask(response.reasoning)
        if response.tool_calls:
            masked.tool_calls = [ToolCall(c.id, c.name, _strings(c.args, self._mask)) for c in response.tool_calls]
        return masked


class DenyTools(Interceptor):
    """Blocks tool calls by name. Names are ``plugin__method``; ``*`` and ``?`` match (``file_writer__*``).

    *deny* blocks matching calls; *allow*, when given, blocks everything that does not match it. Deny wins.
    """
    name = "deny_tools"

    def __init__(self, deny: Sequence[str] = (), allow: Optional[Sequence[str]] = None):
        self.deny = _string_list(deny, "deny_tools deny") if deny else []
        self.allow = None if allow is None else _string_list(allow, "deny_tools allow")
        if not self.deny and self.allow is None:
            raise ValueError("deny_tools needs 'deny' or 'allow'")

    def before_tool(self, agent: Any, call: ToolCall) -> Optional[Block]:
        if any(fnmatch.fnmatchcase(call.name, pattern) for pattern in self.deny):
            return Block(f"the tool '{call.name}' is not allowed")
        if self.allow is not None and not any(fnmatch.fnmatchcase(call.name, p) for p in self.allow):
            return Block(f"the tool '{call.name}' is not on the allowed list")
        return None


class MaxArgChars(Interceptor):
    """Blocks a tool call that has a text argument longer than *limit* characters (a model pasting a whole file
    into a tool, or an injected payload). It blocks rather than truncates: a cut argument changes what the tool does."""
    name = "max_arg_chars"

    def __init__(self, limit: int):
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"max_arg_chars needs a positive integer, got {limit!r}")
        self.limit = limit

    def before_tool(self, agent: Any, call: ToolCall) -> Optional[Block]:
        longest = _longest_string(call.args)
        if longest > self.limit:
            return Block(f"an argument of '{call.name}' has {longest} characters; the limit is {self.limit}")
        return None


BUILTIN_INTERCEPTORS: Dict[str, Callable[..., Interceptor]] = {
    "redact": Redact,
    "deny_tools": DenyTools,
    "max_arg_chars": MaxArgChars,
}


def build_interceptors(specs: Any) -> List[Interceptor]:
    """Interceptors from a declarative list (the ``middleware:`` section of the server YAML).

    Each item is a built-in's name, or a one-key mapping of name to options::

        - redact
        - deny_tools: {deny: ["file_writer__*"]}
        - max_arg_chars: 2000

    Only the built-ins can be named; nothing is imported from the config. Raises ``ValueError`` for anything else.
    """
    if specs is None:
        return []
    if not isinstance(specs, list):
        raise ValueError(f"'middleware' must be a list, got {specs!r}")
    built: List[Interceptor] = []
    for spec in specs:
        if isinstance(spec, str):
            name, options = spec, None
        elif isinstance(spec, dict) and len(spec) == 1:
            (name, options), = spec.items()
        else:
            raise ValueError(f"each 'middleware' item is a name or a one-key mapping, got {spec!r}")
        factory = BUILTIN_INTERCEPTORS.get(name) if isinstance(name, str) else None
        if factory is None:
            raise ValueError(f"unknown middleware {name!r}; the built-ins are {sorted(BUILTIN_INTERCEPTORS)}")
        try:
            if options is None:
                built.append(factory())
            elif isinstance(options, dict):
                built.append(factory(**options))
            else:
                built.append(factory(options))
        except TypeError as exc:
            raise ValueError(f"invalid options for middleware '{name}': {exc}") from exc
    return built
