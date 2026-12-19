"""Keep private data out of hosted models.

    agent = Agent("assistant", FallbackBackend(["anthropic:claude-sonnet-5-5", "ollama:gemma4:26b"]),
                  private_tools=["file_reader__*"])

The agent may use the hosted model until it calls a private tool. From then on it is *private*: every model
call goes to a local backend or fails with :class:`~maki.exceptions.PrivateDataError`, for the rest of the
agent's life, because its conversation, memory and history may now hold private text. ``Agent(private=True)``
starts that way.

The rule sits on the agent's backend (``Agent.maki``), not on single calls, so it covers the tool loop,
``TOOL:`` directives, streaming, reasoning, the summary tier, plugins that use the agent's model, and every
member of a :class:`~maki.fallback.FallbackBackend`. A backend nobody can vouch for counts as hosted.
Results handed from a private agent to another agent by workflows, loops, verifiers and synthesis, or through an
agent used as a tool, make the receiver private too.
"""
import contextvars
import fnmatch
import ipaddress
from typing import Any, Callable, Iterable, List, Optional
from urllib.parse import urlsplit

from .exceptions import PrivateDataError

# Addresses of this machine and of private networks. Written out because ``ip.is_private`` also accepts
# documentation and other special ranges.
_LOCAL_NETWORKS = tuple(ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "::1/128", "fc00::/7"))


def is_local_url(url: Any) -> bool:
    """True for ``localhost`` and for literal loopback or private-network addresses.

    Any other host name counts as hosted: a name says nothing about where the machine is, and what it
    resolves to can change. The operator vouches for such a server with ``backend.is_local = True``.
    """
    try:
        host = urlsplit(str(url)).hostname or ""
    except ValueError:
        return False
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return any(address in network for network in _LOCAL_NETWORKS)


def is_local(backend: Any) -> bool:
    """True only when *backend* says so; anything unknown counts as hosted."""
    return getattr(backend, "is_local", False) is True


def is_private(agent: Any) -> bool:
    return getattr(agent, "private", False) is True


def local_only(backend: Any) -> Any:
    """*backend* if it is local, or a copy of a fallback chain without its hosted members."""
    from .fallback import FallbackBackend
    if is_local(backend):
        return backend
    if isinstance(backend, FallbackBackend):
        chain = backend.copy_chain()
        chain.keep_local()
        return chain
    raise PrivateDataError(f"private data must not go to {describe(backend)}, which is not a local model")


def describe(backend: Any) -> str:
    return f"{type(backend).__name__}({getattr(backend, 'model', '?')})"


def share(*agents: Any) -> None:
    """The *agents* are about to see each other's text: if one is private, all become private.

    Raises:
        PrivateDataError: When one of them cannot be kept on local models (a remote agent cannot be checked).
    """
    if not any(is_private(a) for a in agents):
        return
    for agent in agents:
        if is_private(agent):
            continue
        receive_private(agent)


def receive_private(agent: Any) -> None:
    """*agent* is about to be given private data."""
    mark = getattr(agent, "mark_private", None)
    if not callable(mark):
        raise PrivateDataError(f"agent '{getattr(agent, 'name', '?')}' cannot be given private data: "
                               "maki cannot check which model a remote agent uses")
    mark()


class _ToolScope:
    """One running tool call of *caller*; ``received`` turns True when a private agent took part in it."""

    def __init__(self, caller: Any):
        self.caller, self.received = caller, False


_tool_scope: "contextvars.ContextVar[Optional[_ToolScope]]" = contextvars.ContextVar("maki_tool_scope", default=None)


def run_tool(caller: Any, call: Callable[[], Any]) -> Any:
    """Run a tool of *caller*, which may itself use other agents.

    An agent used inside becomes private when *caller* is (see :func:`agent_in_use`). When one of them is
    private, so is what the tool returns or raises: *caller* becomes private, or does not get it at all.
    """
    scope = _ToolScope(caller)
    token = _tool_scope.set(scope)
    try:
        return call()
    finally:
        _tool_scope.reset(token)
        if scope.received and not is_private(caller):
            receive_private(caller)  # raises in place of the result or error when that is impossible


def agent_in_use(agent: Any) -> None:
    """*agent* is about to call its model, perhaps from inside another agent's tool."""
    scope = _tool_scope.get()
    if scope is None or scope.caller is agent:
        return
    if is_private(scope.caller) and not is_private(agent):
        receive_private(agent)
    if is_private(agent):
        scope.received = True


def in_private_tool() -> bool:
    """True inside a tool call of a private agent."""
    scope = _tool_scope.get()
    return scope is not None and is_private(scope.caller)


def refuse_remote(name: Any) -> None:
    """Called before anything is sent to a remote agent."""
    if in_private_tool():
        raise PrivateDataError(f"a private agent's tool must not use the remote agent '{name}': "
                               "maki cannot check which model it uses")


def replace_references(holder: Any, old: List[Any], new: Any, depth: int = 1) -> None:
    """Point attributes of *holder* (and of the objects it holds) that are one of the *old* backends at *new*.

    Raises:
        PrivateDataError: When an attribute cannot be changed, so the holder would keep a hosted model.
    """
    for name, value in list(getattr(holder, "__dict__", {}).items()):
        if any(value is backend for backend in old):
            try:
                setattr(holder, name, new)
            except Exception as exc:
                raise PrivateDataError(f"{type(holder).__name__} keeps a hosted model in '{name}' that cannot "
                                       "be replaced; load the plugin again") from exc
        elif depth and not isinstance(value, type):
            replace_references(value, old, new, depth - 1)


def tool_patterns(value: Optional[Iterable[str]]) -> List[str]:
    """Validated ``private_tools`` patterns (``plugin__method``, with ``*`` and ``?``)."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ValueError("private_tools must be a list of 'plugin__method' patterns such as 'file_reader__*'")
    bad = [v for v in value if "__" not in v and not v.endswith("*")]
    if bad:  # 'file_reader' would match nothing, and a rule that never applies is worse than an error
        raise ValueError(f"private_tools patterns match 'plugin__method' names; did you mean '{bad[0]}__*'?")
    return list(value)


def matches(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
