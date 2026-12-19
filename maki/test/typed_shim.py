"""Test helpers: make a hand-written or mocked backend take part in the typed tool loop.

The agent drives every native tool loop over typed messages, so a stand-in backend needs
``supports_typed_messages`` plus the conversion hooks. These helpers supply them on top of the
stand-in's own ``chat_with_tools``, which keeps tests that script one round at a time simple.
"""
from functools import partial

from ..backend import LLMBackend


class TypedShim:
    """Mixin for a plain test backend that already implements ``chat_with_tools``."""

    supports_typed_messages = True
    chat_turn = LLMBackend.chat_turn
    _chat_with_tools_full = LLMBackend._chat_with_tools_full

    def to_wire_messages(self, messages):
        return [m.to_dict() for m in messages]


def typed(backend):
    """Give a MagicMock backend (with ``chat_with_tools`` scripted) the typed-message surface."""
    backend.supports_typed_messages = True
    backend.model = "mock"
    backend.to_wire_messages = lambda messages: [m.to_dict() for m in messages]
    backend._chat_with_tools_full = partial(LLMBackend._chat_with_tools_full, backend)
    backend.chat_turn = partial(LLMBackend.chat_turn, backend)
    return backend
