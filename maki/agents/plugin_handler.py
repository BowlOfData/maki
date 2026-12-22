"""
Plugin handling for Maki agents.

Provides the PluginHandler mixin that gives agents the ability to load,
manage, and invoke plugins via LLM-emitted TOOL: directives (legacy fallback)
or via the native tool-calling APIs of capable backends.
"""

import asyncio
import contextvars
import functools
import html
import importlib
import importlib.util
import inspect
import json
import logging
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from ..callbacks import fire
from ..exceptions import MakiValidationError, PrivateDataError
from ..middleware import InterceptorBlocked, InterceptorChain, blocked_tool_message
from ..objects import Message, ToolCall, clip_text, require_answer
from ..privacy import matches, run_tool
from ..usage import TokenRelay
from .tool_policy import ToolPolicy
from .tool_schema import coerce_args, method_description, parameters_schema


logger = logging.getLogger(__name__)

# Maximum number of keyword arguments a tool call may pass.
_MAX_ARGS_COUNT = 20
# Maximum length of any single string argument value.
_MAX_ARG_STRING_LENGTH = 10_000
# JSON-safe primitive types accepted as argument values.
_SAFE_ARG_TYPES = (str, int, float, bool, list, dict, type(None))

# Attributes the host class must provide before _init_plugins() is called.
_REQUIRED_ATTRS = ("name", "maki")

# Maximum tool-call rounds before forcing a final text answer.
_MAX_TOOL_ROUNDS = 5
_FINAL_ROUND_NOTE = (
    "You have reached the limit on tool calls. Do not call any more tools: answer now, in plain text, "
    "using the results above."
)


# ---------------------------------------------------------------------------
# Module-level helpers for TOOL: extraction (regex-free; uses raw_decode)
# ---------------------------------------------------------------------------

def _extract_tool_calls(text: str) -> List[Tuple[bool, str, object]]:
    """Extract all TOOL: directives from *text*.

    Uses ``json.JSONDecoder.raw_decode`` so multi-line and pretty-printed JSON
    is handled correctly, unlike a bare regex.

    Returns a list of ``(success, raw_snippet, value)`` triples where:
    * ``success=True``: ``value`` is the parsed dict.
    * ``success=False``: ``value`` is an error message string (fed back to
      the model so it can self-correct).
    """
    results: List[Tuple[bool, str, object]] = []
    marker = "TOOL:"
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        idx = text.find(marker, pos)
        if idx == -1:
            break
        json_start = idx + len(marker)
        # Skip horizontal whitespace between "TOOL:" and the opening brace.
        while json_start < len(text) and text[json_start] in " \t":
            json_start += 1
        try:
            # raw_decode returns (obj, end) where end is an absolute index in text.
            obj, end = decoder.raw_decode(text, json_start)
            raw = text[idx:end]
            results.append((True, raw, obj))
            pos = end
        except json.JSONDecodeError as exc:
            line_end = text.find("\n", json_start)
            if line_end == -1:
                line_end = len(text)
            raw = text[idx: min(line_end, idx + 200)]
            results.append((False, raw, f"JSON parse error: {exc}"))
            pos = idx + len(marker)
    return results


def _strip_tool_calls(text: str, extractions: List[Tuple[bool, str, object]]) -> str:
    """Remove all TOOL: snippets from *text* (uses positions from *extractions*)."""
    if not extractions:
        return text
    result = text
    # Remove from back to front to preserve offsets.
    for _, raw, _ in reversed(extractions):
        idx = result.rfind(raw)
        if idx != -1:
            result = result[:idx] + result[idx + len(raw):]
    return "\n".join(line for line in result.split("\n") if line.strip()).strip()


# A model may stop right after the last argument, so the final block may lack its closing tag.
_XML_TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.DOTALL)
_XML_TOOL_ARG = re.compile(r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>(.*?)</arg_value>", re.DOTALL)


def _markup_arg(value: str, schema: Optional[dict]) -> Any:
    """One ``<arg_value>``: text, except that a parameter the tool declares as an array or
    object is JSON-decoded (templates write those with ``json.dumps``). Scalars stay text;
    the tool's own argument checks convert them."""
    value = html.unescape(value.strip())
    if isinstance(schema, dict) and schema.get("type") in ("array", "object"):
        try:
            return json.loads(value)
        except ValueError:
            return value  # left to the argument checks, which report it to the model
    return value


def _parse_markup_call(body: str, offered: Dict[str, dict]) -> Tuple[Optional[str], dict]:
    """Name and arguments of one ``<tool_call>`` body, in either template format:
    ``name<arg_key>k</arg_key><arg_value>v</arg_value>...`` or a JSON object
    ``{"name": ..., "arguments": {...}}``. ``(None, {})`` when it is neither."""
    stripped = body.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except ValueError:
            return None, {}
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            return None, {}
        args = data.get("arguments", data.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                return None, {}
        return (data["name"].strip(), args) if isinstance(args, dict) else (None, {})
    first_arg = stripped.find("<arg_key>")
    name = (stripped[:first_arg] if first_arg != -1 else stripped).strip()
    properties = (offered.get(name) or {}).get("properties") or {}
    args = {}
    for key, value in _XML_TOOL_ARG.findall(stripped):
        key = html.unescape(key)
        args[key] = _markup_arg(value, properties.get(key))
    return name, args


def _extract_markup_tool_calls(text: Optional[str], offered: Dict[str, dict]) -> Tuple[List[ToolCall], str]:
    """Tool calls some local model templates write into the reply text instead of the native
    field, wrapped in ``<tool_call>...</tool_call>`` (see :func:`_parse_markup_call`).

    *offered* maps each offered tool name to its parameters schema. Only calls naming one of
    them are taken. Each call gets a fresh id so backends that pair results with calls accept
    it. Returns the calls and *text* with just those calls' markup removed; no calls means
    *text* is returned unchanged. Used only with ``ToolPolicy(text_tool_calls=True)``.
    """
    if not text or "<tool_call>" not in text:
        return [], text or ""
    calls: List[ToolCall] = []
    kept: List[str] = []
    last = 0
    for match in _XML_TOOL_CALL.finditer(text):
        name, args = _parse_markup_call(match.group(1), offered)
        if name not in offered:
            continue
        calls.append(ToolCall(id=f"call_txt_{uuid.uuid4().hex[:16]}", name=name, args=args))
        kept.append(text[last:match.start()])
        last = match.end()
    if not calls:
        return [], text
    kept.append(text[last:])
    return calls, "".join(kept).strip()


def _resolve(result, usage=None):
    """Await a coroutine returned by an ``async def`` plugin method (on a private event loop,
    in a helper thread, so it works whether or not the caller already runs one). Tokens the
    coroutine spends on *usage* are credited to the calling thread."""
    if not inspect.isawaitable(result):
        return result

    async def _await():
        return await result

    relay = TokenRelay(usage)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(contextvars.copy_context().run, relay.wrap(asyncio.run), _await()).result()
    finally:
        relay.settle()


def _check_method_allowed(plugin, plugin_name: str, method_name: str) -> Optional[str]:
    """Error string unless ``method_name`` is a public method the plugin whitelists."""
    # Block private and dunder methods.
    if method_name.startswith("_"):
        return f"Method '{method_name}' is not callable via tool directives"

    # Enforce the whitelist declared on the plugin class. Fail closed:
    # a plugin that declares no ALLOWED_METHODS exposes nothing, and an
    # ALLOWED_METHODS of an unrecognized collection type (e.g. an empty
    # dict {}) blocks all calls rather than silently bypassing the
    # whitelist. The attribute must live on the class/instance — a
    # module-level constant is invisible here.
    allowed = getattr(plugin, "ALLOWED_METHODS", None)
    if allowed is None:
        return (
            f"Plugin '{plugin_name}' declares no ALLOWED_METHODS; "
            f"no methods are exposed to tool calls"
        )
    if not isinstance(allowed, (list, set, tuple, frozenset)):
        return (
            f"Plugin '{plugin_name}' has an invalid ALLOWED_METHODS type "
            f"'{type(allowed).__name__}'; all calls blocked"
        )
    if method_name not in allowed:
        return (
            f"Method '{method_name}' is not in the allowed methods "
            f"for plugin '{plugin_name}'"
        )
    return None


def _check_not_dangerous(plugin, plugin_name: str, method_name: str, allow_dangerous: bool) -> Optional[str]:
    """Destructive methods (writes, uploads, deletes) may additionally be listed in
    DANGEROUS_METHODS; they require the host agent to opt in via allow_dangerous_tools=True."""
    dangerous = getattr(plugin, "DANGEROUS_METHODS", None)
    if dangerous is not None and not isinstance(dangerous, (list, set, tuple, frozenset)):
        return (
            f"Plugin '{plugin_name}' has an invalid DANGEROUS_METHODS type "
            f"'{type(dangerous).__name__}'; all calls blocked"
        )
    if dangerous and method_name in dangerous and not allow_dangerous:
        return (
            f"Method '{method_name}' on plugin '{plugin_name}' is marked "
            f"dangerous; create the agent with allow_dangerous_tools=True "
            f"to permit it"
        )
    return None


def _check_args(args: dict) -> Optional[str]:
    """Error string unless ``args`` is a plain dict of a few short, JSON-safe values."""
    if not isinstance(args, dict):
        return "Tool args must be a JSON object"

    if len(args) > _MAX_ARGS_COUNT:
        return f"Too many arguments ({len(args)} > {_MAX_ARGS_COUNT})"

    for key, val in args.items():
        if not isinstance(key, str):
            return "Argument keys must be strings"
        if not isinstance(val, _SAFE_ARG_TYPES):
            return (
                f"Argument '{key}' has unsupported type "
                f"'{type(val).__name__}'"
            )
        if isinstance(val, str) and len(val) > _MAX_ARG_STRING_LENGTH:
            return (
                f"Argument '{key}' exceeds the maximum allowed length "
                f"of {_MAX_ARG_STRING_LENGTH} characters"
            )
    return None


class PluginHandler:
    """
    Mixin that adds plugin loading and tool-call execution to an agent.

    **Two execution paths:**

    1. **Native** (``backend.supports_native_tools = True``, which also needs
       ``supports_typed_messages``): plugins are translated to JSON Schema tool
       specs; the backend drives structured tool calls over typed messages;
       results are fed back in a bounded loop (max ``_MAX_TOOL_ROUNDS``).

    2. **Legacy TOOL: regex** (fallback): the LLM emits ``TOOL: {...}``
       directives in plain text; they are parsed with
       ``json.JSONDecoder.raw_decode`` (handles multi-line JSON), executed,
       and their results are synthesised in a follow-up prompt — also
       looping up to ``_MAX_TOOL_ROUNDS`` so the model can chain calls.
       Parse failures are fed back so the model can self-correct.

    Tool calls are **fail-closed**: a plugin exposes only the methods named in
    its class-level ``ALLOWED_METHODS`` whitelist; a plugin without one exposes
    nothing. Methods additionally listed in ``DANGEROUS_METHODS`` (writes,
    uploads, deletes, …) are blocked unless the host sets
    ``allow_dangerous_tools = True``.

    **Contract** – the host class must set the following instance attributes
    before ``__init__`` returns:

    * ``name`` (str)  – a non-empty identifier used in log messages.
    * ``maki``        – a Maki LLM backend instance, passed to plugins on load.

    Enforcement is automatic: :meth:`__init_subclass__` wraps every subclass
    ``__init__`` so that a :exc:`TypeError` is raised immediately after
    construction if any required attribute is missing — even if
    ``super().__init__()`` was never called.  The ``plugins`` dict is also
    auto-initialized if the subclass did not set it.

    See :class:`~maki.agents.protocols.PluginHostProtocol` for the full
    contract definition.
    """

    # Provided by the host class (checked at construction; annotations only, they create no attribute).
    maki: Any
    name: str

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Wrap the subclass ``__init__`` to enforce the plugin contract."""
        super().__init_subclass__(**kwargs)
        orig = cls.__dict__.get('__init__')
        # Only wrap a __init__ defined directly on this class, and avoid
        # double-wrapping if PluginHandler already processed it.
        if orig is None or getattr(orig, '_plugin_contract_checked', False):
            return

        @functools.wraps(orig)
        def _checked(self, *args, **kw):
            orig(self, *args, **kw)
            missing = [a for a in _REQUIRED_ATTRS if not hasattr(self, a)]
            if missing:
                raise TypeError(
                    f"'{type(self).__name__}.__init__' completed without setting "
                    f"required PluginHandler attribute(s): {missing}. "
                    f"Ensure super().__init__() is called or set these "
                    f"attributes before __init__ returns."
                )
            # Auto-initialize the plugins dict if the subclass did not.
            if not hasattr(self, 'plugins'):
                self.plugins = {}

        setattr(_checked, '_plugin_contract_checked', True)
        setattr(cls, '__init__', _checked)

    def _chain(self) -> InterceptorChain:
        """The host agent's interceptors (none for a host without a ``middleware`` list)."""
        return InterceptorChain(getattr(self, "middleware", None))

    def _chat(self, fn, prompt: str, system: Optional[str] = None, history: Optional[List[Message]] = None):
        """``fn(prompt, system=, history=)`` (a backend's ``chat``) with the agent's interceptors around it."""
        return require_answer(self._chain().guard_chat(self, fn, prompt, system, history))

    def _call_llm(self, prompt: str) -> str:
        """Send a plain prompt to the backend and return the response text."""
        return self._chat(self.maki.chat, prompt).content

    def _init_plugins(self) -> None:
        """
        Initialize plugin storage.

        Must be called from the host class ``__init__`` *after* ``name`` and
        ``maki`` have been set.

        Raises:
            TypeError: If the host class has not set the required attributes.
        """
        missing = [a for a in _REQUIRED_ATTRS if not hasattr(self, a)]
        if missing:
            raise TypeError(
                f"'{type(self).__name__}' uses PluginHandler but is missing "
                f"required attribute(s): {missing}. "
                f"Set these before calling _init_plugins()."
            )
        self.plugins: Dict = {}

    def load_plugin(self, plugin_name: str, plugin_path: Optional[str] = None, **options):
        """
        Load a plugin for this agent.

        Args:
            plugin_name: Name of the plugin to load
            plugin_path: Optional path to the plugin (if not in standard location)
            **options: Operator settings handed to the plugin's ``register_plugin(maki, **options)``
                (for example ``allowed_roots`` for ``file_mover``). They never come from the model.

        Returns:
            The loaded plugin instance

        Raises:
            ImportError: If plugin cannot be loaded
            MakiValidationError: If the module exposes neither a
                register_plugin() function nor a class named after the plugin
            Exception: If plugin initialization fails
        """
        try:
            if plugin_path:
                plugin_path = os.path.realpath(plugin_path)
                plugin_file = os.path.join(plugin_path, plugin_name, "__init__.py")
                if not os.path.exists(plugin_file):
                    plugin_file = os.path.join(plugin_path, f"{plugin_name}.py")
                spec = importlib.util.spec_from_file_location(plugin_name, plugin_file)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Cannot locate plugin '{plugin_name}' at '{plugin_path}'")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            else:
                module = importlib.import_module(f"maki.plugins.{plugin_name}")

            if hasattr(module, 'register_plugin'):
                plugin_instance = module.register_plugin(self.maki, **options)
            elif hasattr(module, plugin_name):
                plugin_class = getattr(module, plugin_name)
                plugin_instance = plugin_class(self.maki, **options)
            else:
                raise MakiValidationError(
                    f"Plugin '{plugin_name}' has no register_plugin() function "
                    f"or '{plugin_name}' class"
                )

            if getattr(plugin_instance, "ALLOWED_METHODS", None) is None:
                logger.warning(
                    f"Plugin '{plugin_name}' declares no ALLOWED_METHODS; none of "
                    f"its methods will be callable via TOOL: directives. Declare a "
                    f"class-level ALLOWED_METHODS whitelist to expose methods."
                )

            self.plugins[plugin_name] = plugin_instance
            logger.info(f"Plugin '{plugin_name}' loaded successfully for agent '{self.name}'")
            return plugin_instance

        except Exception as e:
            logger.error(f"Failed to load plugin '{plugin_name}' for agent '{self.name}': {str(e)}")
            raise

    def get_plugin(self, plugin_name: str):
        """Get a loaded plugin instance, or None if not loaded."""
        return self.plugins.get(plugin_name)

    def unload_plugin(self, plugin_name: str):
        """Unload a plugin from this agent."""
        if plugin_name in self.plugins:
            del self.plugins[plugin_name]

    def _validate_plugin_call(
        self, plugin, plugin_name: str, method_name: str, args: dict
    ) -> Optional[str]:
        """Return an error string if the call is not allowed, else None."""
        return (
            _check_method_allowed(plugin, plugin_name, method_name)
            or _check_not_dangerous(plugin, plugin_name, method_name,
                                    getattr(self, "allow_dangerous_tools", False))
            or _check_args(args)
        )

    def _allowed_methods(self, plugin) -> list:
        """Return the list of method names exposed by *plugin* to the LLM."""
        explicit = getattr(plugin, "ALLOWED_METHODS", None)
        # Fail closed: no whitelist or an invalid whitelist type → expose nothing.
        if explicit is None or not isinstance(explicit, (list, set, tuple, frozenset)):
            return []
        methods = [m for m in explicit if callable(getattr(plugin, m, None))]
        dangerous = getattr(plugin, "DANGEROUS_METHODS", None)
        if dangerous is not None:
            if not isinstance(dangerous, (list, set, tuple, frozenset)):
                return []  # invalid marker type blocks all calls; advertise nothing
            if not getattr(self, "allow_dangerous_tools", False):
                # Don't advertise methods the agent would refuse to execute.
                methods = [m for m in methods if m not in dangerous]
        return methods

    def build_plugin_prompt_section(self) -> str:
        """Build the plugin description section for inclusion in a prompt."""
        if not self.plugins:
            return ""
        descriptions = []
        for pname, plugin in self.plugins.items():
            methods = self._allowed_methods(plugin)
            descriptions.append(f"- {pname}: {', '.join(methods)}")
        return (
            "\n\nAvailable plugins:\n" + "\n".join(descriptions) +
            '\n\nTo call a plugin output a line in this exact format before your answer:\n'
            'TOOL: {"plugin": "<name>", "method": "<method>", "args": {<key>: <value>}}'
        )

    # ------------------------------------------------------------------
    # Native tool-calling path
    # ------------------------------------------------------------------

    def _build_tool_specs(self) -> List[dict]:
        """Build backend-agnostic tool specs from loaded plugins.

        Each spec has keys ``name`` (``"plugin__method"``), ``description``
        (the docstring's summary paragraph or a fallback), and ``parameters`` (JSON Schema
        built from type hints and the docstring ``Args:`` section; unannotated
        parameters are strings).
        """
        specs: List[dict] = []
        for plugin_name, plugin in self.plugins.items():
            for method_name in self._allowed_methods(plugin):
                method = getattr(plugin, method_name, None)
                if method is None:
                    continue
                description = method_description(
                    method, f"{method_name} from plugin {plugin_name}")
                parameters = parameters_schema(method)
                specs.append({
                    "name": f"{plugin_name}__{method_name}",
                    "description": description,
                    "parameters": parameters,
                })
        return specs

    def _clip_tool_result(self, text: str) -> str:
        """Apply the host agent's ``tool_result_chars`` limit, if it has a memory policy."""
        policy = getattr(self, "memory_policy", None)
        return clip_text(text, policy.tool_result_chars if policy else None)

    def _execute_tool_call(self, tc: ToolCall) -> str:
        """Execute one native tool call and return a string result."""
        try:
            tc = self._chain().before_tool(self, tc)
        except InterceptorBlocked as blocked:
            logger.warning("Interceptor blocked tool call %s: %s", tc.name, blocked)
            fire(self._callbacks(), "on_tool_start", self, tc)
            fire(self._callbacks(), "on_tool_error", self, tc, blocked, 0.0)
            return blocked_tool_message(str(blocked))
        try:
            plugin_name, method_name = tc.name.split("__", 1)
        except ValueError:
            return f"Error: tool name '{tc.name}' must be in 'plugin__method' format"

        plugin = self.plugins.get(plugin_name)
        if plugin is None:
            return f"Error: plugin '{plugin_name}' not loaded"

        error = self._validate_plugin_call(plugin, plugin_name, method_name, tc.args)
        if error:
            logger.warning(
                "Blocked native tool call %s.%s: %s", plugin_name, method_name, error
            )
            fire(self._callbacks(), "on_tool_start", self, tc)
            fire(self._callbacks(), "on_tool_error", self, tc, ValueError(error), 0.0)
            return f"Error: {error}"

        refused = self._enter_private_tool(tc)
        if refused:
            return refused

        start = time.time()
        fire(self._callbacks(), "on_tool_start", self, tc)
        try:
            result = self._invoke_plugin_method(plugin, method_name, tc.args, tc)
        except Exception as exc:
            logger.warning(
                "Native tool call %s.%s raised: %s", plugin_name, method_name, exc
            )
            fire(self._callbacks(), "on_tool_error", self, tc, exc, time.time() - start)
            return f"Error: {exc}"
        fire(self._callbacks(), "on_tool_end", self, tc, result, time.time() - start)
        return result

    def _enter_private_tool(self, tc: ToolCall) -> Optional[str]:
        """Make the agent private before a ``private_tools`` call runs (an error text can hold the data too).

        Returns what the model reads instead when the agent has no local model: the tool is then not run."""
        if not matches(tc.name, getattr(self, "private_tools", None) or ()):
            return None
        try:
            self.mark_private()  # type: ignore[attr-defined]  # a host with private_tools has it
        except PrivateDataError as exc:
            logger.warning("Blocked private tool call %s: %s", tc.name, exc)
            fire(self._callbacks(), "on_tool_start", self, tc)
            fire(self._callbacks(), "on_tool_error", self, tc, exc, 0.0)
            return blocked_tool_message("it returns private data, which this agent cannot keep on a local model")
        return None

    def _callbacks(self) -> list:
        return getattr(self, "callbacks", None) or []

    def _tool_policy(self) -> ToolPolicy:
        return getattr(self, "tool_policy", None) or ToolPolicy()

    def _invoke_plugin_method(self, plugin, method_name: str, args: dict, tc: ToolCall) -> str:
        """Validate and coerce *args* against the method signature, call it, and retry
        transient failures per the agent's :class:`ToolPolicy`. Raises on final failure."""
        method = getattr(plugin, method_name)
        clean, problem = coerce_args(method, args)
        if problem:
            raise ValueError(problem)
        policy = self._tool_policy()
        retries = policy.retries
        if self._is_dangerous(plugin, method_name) and not policy.retry_dangerous:
            retries = 0
        attempt = 0
        while True:
            try:
                usage = getattr(self.maki, 'usage', None)
                return self._clip_tool_result(run_tool(self, lambda: str(_resolve(method(**clean), usage))))
            except policy.retry_on as exc:
                if attempt >= retries:
                    raise
                delay = policy.delay(attempt)
                attempt += 1
                fire(self._callbacks(), "on_tool_retry", self, tc, exc, attempt, delay)
                time.sleep(delay)

    @staticmethod
    def _is_dangerous(plugin, method_name: str) -> bool:
        dangerous = getattr(plugin, "DANGEROUS_METHODS", None)
        return isinstance(dangerous, (list, set, tuple, frozenset)) and method_name in dangerous

    def _turn_has_dangerous_call(self, tool_calls: List[ToolCall]) -> bool:
        for tc in tool_calls:
            plugin_name, _, method_name = tc.name.partition("__")
            plugin = self.plugins.get(plugin_name)
            if plugin is not None and self._is_dangerous(plugin, method_name):
                return True
        return False

    def _execute_tool_calls(self, tool_calls: List[ToolCall]) -> List[Tuple[ToolCall, str]]:
        """Run one model turn's tool calls; results keep the order the model asked in."""
        policy = self._tool_policy()
        if not policy.parallel or len(tool_calls) < 2 or self._turn_has_dangerous_call(tool_calls):
            return [(tc, self._execute_tool_call(tc)) for tc in tool_calls]
        relay = TokenRelay(getattr(self.maki, "usage", None))
        try:
            run = relay.wrap(self._execute_tool_call)
            # Each worker runs in a copy of this context, so run traces see the tool calls as part of the
            # task (a pool thread starts with an empty context) and parallel calls do not share span state.
            contexts = [contextvars.copy_context() for _ in tool_calls]
            with ThreadPoolExecutor(max_workers=min(policy.max_workers, len(tool_calls))) as pool:
                results = list(pool.map(lambda tc, ctx: ctx.run(run, tc), tool_calls, contexts))
        finally:
            relay.settle()
        return list(zip(tool_calls, results))

    def _native_user_content(self, task: str, context: Optional[Dict]) -> str:
        """The user message of a native tool loop: the task, its context and any text-mode history."""
        parts = [task]
        if context:
            parts.append(f"Context: {json.dumps(context)}")
        # Include stateful history if the host agent exposes it.
        history_section = getattr(self, "_build_history_section", lambda: "")()
        if history_section:
            parts.append(history_section)
        return "\n\n".join(parts)

    def _run_typed_tool_loop(self, task: str, context: Optional[Dict], system: str, tool_specs: List[dict],
                             resume: Optional[List[Message]] = None) -> str:
        """The native tool loop over typed messages: the backend converts to and from its own format.

        Nothing in here depends on a provider's message shape, so the same loop runs on any backend
        with ``supports_typed_messages`` (and a fallback chain can change backend between rounds).
        The messages after the user turn are kept in ``_last_tool_trace`` for the conversation memory.

        *resume* is the saved message list of an interrupted run of this task (its user message and the
        completed rounds): the loop continues from there, with the rounds already done counted against the limit.
        After every completed tool round the host agent's ``_checkpoint_round`` (when it has one) saves them.
        """
        prior = getattr(self, "_history_messages", lambda: None)() or []
        if resume:
            messages: List[Message] = list(prior) + list(resume)
        else:
            messages = list(prior) + [Message("user", self._native_user_content(task, context))]
        start = len(prior) + 1
        self._last_tool_trace = []
        callbacks = self._callbacks()
        save_round = getattr(self, "_checkpoint_round", None)
        done = sum(1 for m in resume or () if m.role == "assistant")
        chain = self._chain()
        # Tool calls written into the reply text are taken only when the operator opted in.
        offered = ({spec["name"]: spec.get("parameters") or {} for spec in tool_specs}
                   if self._tool_policy().text_tool_calls else {})
        for _ in range(max((self._tool_policy().max_rounds or _MAX_TOOL_ROUNDS) - done, 0)):
            if not self.maki.supports_typed_messages:
                # A private tool left only local models, and none of them has native tool calls.
                self._last_tool_trace = messages[start:]
                return self._continue_as_text(task, context, system, messages)
            sent_system, sent = chain.before_model(self, system, messages)  # what the model sees; memory keeps the original
            fire(callbacks, "on_model_start", self, list(sent))
            response = None
            calls: Optional[List[ToolCall]] = None
            try:
                response = chain.after_model(self, self.maki.chat_turn(sent, tool_specs, system=sent_system))
                calls, content = response.tool_calls, response.content
                if not calls and offered:
                    # Some local templates put the call in the text as markup; run it like a native call.
                    calls, content = _extract_markup_tool_calls(response.content, offered)
            finally:
                fire(callbacks, "on_model_end", self, response, (calls or None) if response else None)
            if not calls:
                self._last_tool_trace = messages[start:]
                return require_answer(response).content
            messages.append(Message("assistant", content, tool_calls=list(calls)))
            for call, result in self._execute_tool_calls(calls):
                messages.append(Message("tool", result, tool_call_id=call.id, name=call.name))
            if save_round is not None:
                save_round(task, context, messages[len(prior):])

        if not self.maki.supports_typed_messages:
            self._last_tool_trace = messages[start:]
            return self._continue_as_text(task, context, system, messages)
        # Max rounds reached: force a text answer. Some models answer a bare "continue" with nothing
        # after a tool exchange, so this one call carries an instruction (it is not stored in the trace).
        sent_system, closing = chain.before_model(self, system, messages + [Message("user", _FINAL_ROUND_NOTE)])
        fire(callbacks, "on_model_start", self, list(closing))
        response = None
        try:
            response = chain.after_model(
                self, self.maki.chat_turn(closing, tool_specs, system=sent_system, tool_choice="none"))
        finally:
            fire(callbacks, "on_model_end", self, response, None)
        self._last_tool_trace = messages[start:]
        answer = require_answer(response).content or ""
        if offered:
            ignored, answer = _extract_markup_tool_calls(answer, offered)
            if ignored:
                # Tools are off in this round, so markup calls are not run; keep them out of the answer.
                logger.warning("Model wrote %d tool call(s) after the tool-round limit; not run", len(ignored))
        return answer

    def _continue_as_text(self, task: str, context: Optional[Dict], system: str, messages: List[Message]) -> str:
        """Finish a native tool loop on a backend without native tools: the conversation so far as text, then
        ``TOOL:`` directives for any further call."""
        lines = []
        for m in messages:
            if m.role == "tool":
                lines.append(f"Result of {m.name}:\n{m.content}")
                continue
            if m.content:
                lines.append(f"{m.role.capitalize()}: {m.content}")
            lines.extend(f"Tool called: {c.name}({json.dumps(c.args, default=str)})" for c in m.tool_calls or ())
        prompt = "\n\n".join(["Continue this task. Do not repeat tool calls that already have a result.", *lines,
                              self.build_plugin_prompt_section()])
        fire(self._callbacks(), "on_model_start", self, [prompt])
        response = None
        try:
            response = self._chat(self.maki.chat, prompt, system)
        finally:
            fire(self._callbacks(), "on_model_end", self, response, None)
        return self.handle_plugin_calls(response.content or "", task, context)

    def execute_with_native_tools(
        self, task: str, context: Optional[Dict], system: str, resume: Optional[List[Message]] = None
    ) -> str:
        """Drive the native tool-calling loop (up to ``ToolPolicy.max_rounds`` rounds, default ``_MAX_TOOL_ROUNDS``).

        Runs the provider-neutral loop (:meth:`_run_typed_tool_loop`), which needs a backend with
        ``supports_typed_messages``. A backend that declares native tools without typed messages is
        refused: its tool calls would otherwise run without the interceptors, checkpoints and history policy.
        After the maximum rounds a final call with no tools forces a plain-text answer.
        """
        if getattr(self.maki, "supports_typed_messages", False) is not True:
            raise MakiValidationError(
                f"{type(self.maki).__name__} sets supports_native_tools but not supports_typed_messages; "
                "implement to_wire_messages() and set supports_typed_messages = True, "
                "or clear supports_native_tools to use TOOL: directives")
        return self._run_typed_tool_loop(task, context, system, self._build_tool_specs(), resume)

    # ------------------------------------------------------------------
    # Legacy TOOL: directive path (fallback for non-native backends)
    # ------------------------------------------------------------------

    def _run_tool_call(self, success: bool, raw_match: str, value) -> dict:
        """Execute one parsed ``TOOL:`` directive; the result (or error) dict goes back to the model."""
        if not success:
            # Parse failure — feed the error back so the model can fix it.
            return {"raw": raw_match, "error": value}

        call = value  # already a dict
        plugin_name = call.get("plugin")
        method_name = call.get("method")
        args = call.get("args", {})

        if not isinstance(plugin_name, str) or not plugin_name:
            return {"error": "Tool call missing 'plugin' name"}
        if not isinstance(method_name, str) or not method_name:
            return {"plugin": plugin_name, "error": "Tool call missing 'method' name"}

        if isinstance(args, dict):
            intercepted = ToolCall(id="", name=f"{plugin_name}__{method_name}", args=args)
            try:
                intercepted = self._chain().before_tool(self, intercepted)
            except InterceptorBlocked as denied:
                logger.warning("Interceptor blocked tool call %s: %s", intercepted.name, denied)
                fire(self._callbacks(), "on_tool_start", self, intercepted)
                fire(self._callbacks(), "on_tool_error", self, intercepted, denied, 0.0)
                return {"plugin": plugin_name, "method": method_name, "error": blocked_tool_message(str(denied))}
            if intercepted.name != f"{plugin_name}__{method_name}":  # changed: split it; unchanged: keep the parts as parsed
                plugin_name, _, method_name = intercepted.name.partition("__")
            args = intercepted.args

        plugin = self.plugins.get(plugin_name)
        if not plugin:
            return {"plugin": plugin_name, "method": method_name,
                    "error": f"Plugin '{plugin_name}' not loaded"}

        validation_error = self._validate_plugin_call(plugin, plugin_name, method_name, args)
        if validation_error:
            logger.warning(f"Blocked plugin call {plugin_name}.{method_name}: {validation_error}")
            blocked = ToolCall(id="", name=f"{plugin_name}__{method_name}", args=args)
            fire(self._callbacks(), "on_tool_start", self, blocked)
            fire(self._callbacks(), "on_tool_error", self, blocked, ValueError(validation_error), 0.0)
            return {"plugin": plugin_name, "method": method_name, "error": validation_error}
        if not hasattr(plugin, method_name):
            return {"plugin": plugin_name, "method": method_name,
                    "error": f"Method '{method_name}' not found on plugin '{plugin_name}'"}
        tc = ToolCall(id="", name=f"{plugin_name}__{method_name}", args=args)
        refused = self._enter_private_tool(tc)
        if refused:
            return {"plugin": plugin_name, "method": method_name, "error": refused}
        start = time.time()
        fire(self._callbacks(), "on_tool_start", self, tc)
        try:
            output = self._invoke_plugin_method(plugin, method_name, args, tc)
        except Exception as exc:
            logger.warning(f"Plugin call {plugin_name}.{method_name} failed: {exc}", exc_info=True)
            fire(self._callbacks(), "on_tool_error", self, tc, exc, time.time() - start)
            return {"plugin": plugin_name, "method": method_name, "error": str(exc)}
        fire(self._callbacks(), "on_tool_end", self, tc, output, time.time() - start)
        return {"plugin": plugin_name, "method": method_name, "result": output}

    def handle_plugin_calls(self, llm_response: str, task: str,
                            context: Optional[Dict]) -> str:
        """
        Parse TOOL: directives from the LLM response, execute them, and
        synthesise a final answer incorporating the results.

        Loops up to ``_MAX_TOOL_ROUNDS`` so the model can chain multiple
        tool calls.  Multi-line and pretty-printed JSON is supported via
        ``json.JSONDecoder.raw_decode``.  Parse failures are included in the
        synthesis prompt so the model can self-correct its output format.

        The expected format emitted by the LLM is::

            TOOL: {"plugin": "<name>", "method": "<method>", "args": {...}}
        """
        for _ in range(self._tool_policy().max_rounds or _MAX_TOOL_ROUNDS):
            extractions = _extract_tool_calls(llm_response)
            if not extractions:
                return llm_response

            tool_results = [self._run_tool_call(*extraction) for extraction in extractions]

            clean_response = _strip_tool_calls(llm_response, extractions)
            role = getattr(self, "role", "")
            instructions = getattr(self, "instructions", "")
            agent_context = (
                f"You are a {role}.\n{instructions}\n\n"
                if role
                else (f"{instructions}\n\n" if instructions else "")
            )
            follow_up = (
                f"{agent_context}"
                f"Task: {task}\n\n"
                f"Tool results:\n{json.dumps(tool_results, indent=2)}\n\n"
                f"Previous partial response: {clean_response}\n\n"
                f"Please continue. If you need more tool calls, emit TOOL: directives. "
                f"Otherwise, provide your final answer."
            )
            llm_response = self._call_llm(follow_up)

        return llm_response
