"""
Public package interface for Maki.
"""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as _pkg_version

from . import config

try:
    __version__ = _pkg_version("maki-framework")
except PackageNotFoundError:  # pragma: no cover - running from source, not installed
    __version__ = "0.0.0.dev0"

# HFBackend stays importable (`from maki import HFBackend`) but is not listed here: resolving it
# imports torch and transformers, which would make `from maki import *` fail without those extras.
__all__ = ["LLMBackend", "Connector", "Utils", "Agent", "AgentManager", "MakiLLama",
           "MakiOpenAI", "MakiAnthropic", "MakiOpenRouter", "MakiLlamaCpp",
           "MakiVllm",
           "LoopSpec", "Requirement",
           "LLMResponse",
           "GenerationConfig", "Message", "ConversationMemory", "MemoryPolicy", "RateLimiter", "BackendType",
           "ToolCall", "AgentCallback", "LoggingCallback", "ToolPolicy", "init_backend", "FallbackBackend", "EvalCase", "EvalSuite", "run_eval", "SkillRegistry", "config", "__version__",
           "TraceCallback", "CheckpointStore", "Interceptor", "Block", "Redact", "DenyTools", "MaxArgChars",
           "InterceptorBlocked", "InterceptorError", "ToolApproval", "ask_on_console",
           "PrivateDataError", "MakiTokenLimitError"]

_LAZY_EXPORTS = {
    "LLMBackend":     (".backend",       "LLMBackend"),
    "Connector":      (".connector",     "Connector"),
    "Utils":          (".utils",         "Utils"),
    "Agent":          (".agents",        "Agent"),
    "AgentManager":   (".agents",        "AgentManager"),
    "MakiLLama":      (".makiLLama",     "MakiLLama"),
    "HFBackend":      (".makiHG",        "HFBackend"),
    "MakiOpenAI":     (".makiOpenAI",    "MakiOpenAI"),
    "MakiAnthropic":  (".makiAnthropic", "MakiAnthropic"),
    "MakiOpenRouter": (".makiOpenRouter", "MakiOpenRouter"),
    "MakiLlamaCpp":   (".makiLlamaCpp",  "MakiLlamaCpp"),
    "MakiVllm":       (".makiVllm",      "MakiVllm"),
    "LoopSpec":       (".agents",        "LoopSpec"),
    "Requirement":    (".agents",        "Requirement"),
    "LLMResponse":    (".objects",       "LLMResponse"),
    "GenerationConfig": (".objects",     "GenerationConfig"),
    "Message":        (".objects",       "Message"),
    "ConversationMemory": (".objects",   "ConversationMemory"),
    "MemoryPolicy":   (".objects",       "MemoryPolicy"),
    "RateLimiter":    (".objects",       "RateLimiter"),
    "BackendType":    (".objects",       "BackendType"),
    "ToolCall":       (".objects",       "ToolCall"),
    "init_backend":   (".backend_factory", "init_backend"),
    "AgentCallback":  (".callbacks",     "AgentCallback"),
    "LoggingCallback": (".callbacks",    "LoggingCallback"),
    "ToolPolicy":     (".agents.tool_policy", "ToolPolicy"),
    "TraceCallback":  (".trace",         "TraceCallback"),
    "CheckpointStore": (".checkpoint",   "CheckpointStore"),
    "ToolApproval": (".tool_approval", "ToolApproval"),
    "ask_on_console": (".tool_approval", "ask_on_console"),
    "PrivateDataError": (".exceptions", "PrivateDataError"),
    "MakiTokenLimitError": (".exceptions", "MakiTokenLimitError"),
    "Interceptor": (".middleware", "Interceptor"),
    "Block": (".middleware", "Block"),
    "Redact": (".middleware", "Redact"),
    "DenyTools": (".middleware", "DenyTools"),
    "MaxArgChars": (".middleware", "MaxArgChars"),
    "InterceptorBlocked": (".middleware", "InterceptorBlocked"),
    "InterceptorError": (".middleware", "InterceptorError"),
    "FallbackBackend": (".fallback",     "FallbackBackend"),
    "EvalCase":       (".eval",          "EvalCase"),
    "SkillRegistry":  (".skills",        "SkillRegistry"),
    "EvalSuite":      (".eval",          "EvalSuite"),
    "run_eval":       (".eval",          "run_eval"),
}


def __getattr__(name):
    """Load public exports only when they are requested."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attribute_name = _LAZY_EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value


def __dir__():
    """Expose lazy exports to introspection tools."""
    return sorted(set(globals()) | set(__all__))
