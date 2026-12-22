"""
MakiLlamaCpp — llama.cpp server backend for the Maki framework.

`llama serve` (https://llama.app/docs/serve) runs GGUF models locally and
exposes an OpenAI-compatible REST API. This backend reuses the openai Python
SDK, pointed at the llama.cpp server, and adds the llama.cpp-specific
pieces: extra sampling parameters, reasoning-content capture, streaming
collection for long local generations, and the /health, /v1/embeddings and
/v1/rerank endpoints (called through the hardened Connector).

Requirements:
    pip install "maki-framework[llamacpp]"
    llama serve -hf ggml-org/gemma-4-e4b-it-GGUF:Q4_0

An API key is only needed when the server was started with ``--api-key``;
pass ``api_key=`` or set LLAMACPP_API_KEY.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Any, Iterator, Optional, Union

from .config import (
    DEFAULT_LLAMACPP_BASE_URL,
    DEFAULT_LLAMACPP_MODEL,
    DEFAULT_REQUEST_TIMEOUT,
    LLAMACPP_API_KEY_ENV,
)
from .connector import Connector
from .context import ContextInfo
from .makiOpenAICompat import OpenAICompatServer, WindowNotKnownYet
from .objects import BackendType, GenerationConfig, LLMResponse, Message

# (response_format, think, allow JSON) for the call in flight. A ContextVar keeps concurrent threads and
# tasks sharing one backend from seeing each other's.
_NO_OPTIONS: tuple = (None, None, True)
_call_options: contextvars.ContextVar[tuple] = contextvars.ContextVar("maki_llamacpp_options", default=_NO_OPTIONS)


@contextmanager
def _options(response_format: Any = None, think: Optional[bool] = None, allow_json: bool = True) -> Iterator[None]:
    token = _call_options.set((response_format, think, allow_json))
    try:
        yield
    finally:
        _call_options.reset(token)


def _wire_format(response_format: Union[str, dict]) -> dict:
    """``"json"`` or a JSON-schema dict as the ``response_format`` llama.cpp expects."""
    if response_format == "json":
        return {"type": "json_object"}
    if isinstance(response_format, dict):
        return {"type": "json_schema", "json_schema": {"name": "response", "schema": response_format}}
    raise ValueError(f"response_format must be 'json' or a JSON-schema dict, got {response_format!r}")


class MakiLlamaCpp(OpenAICompatServer):
    """
    llama.cpp server backend (OpenAI-compatible chat completions API).

    Subclasses OpenAICompatServer (itself a MakiOpenAI): stream(), session(),
    health(), embed() and rerank() are inherited unchanged; chat(), chat_collect()
    and async_chat() also take ``response_format`` and ``think``.

    ``think`` turns the model's thinking on or off (None: the model's default), if its
    chat template has the switch. ``json_format=True`` holds every reply to JSON,
    except in tool rounds, where llama.cpp refuses it.

    Usage
    -----
        llm = MakiLlamaCpp()                       # http://127.0.0.1:8080/v1
        print(llm.chat("What is the capital of France?").content)

        # Only JSON that matches a schema, without spending tokens on thinking
        llm.chat("Is 7 prime?", response_format={"type": "object", ...}, think=False)

        # Router mode (`llama serve` without a model): name the model.
        llm = MakiLlamaCpp(model="ggml-org/gemma-3-4b-it-qat-GGUF:Q4_0")

        # Embeddings for RagMemory (server started with --embedding)
        rag = RagMemory(dsn="memory://", embedder=llm.embed)

    In single-model mode the server ignores ``model``, so the default
    placeholder works; in router mode it selects which model to load.
    """
    _backend_type: BackendType = BackendType.LLAMACPP
    _api_key_env = LLAMACPP_API_KEY_ENV
    _install_extra = "llamacpp"
    _reasoning_fields = ("reasoning_content",)

    def __init__(
        self,
        model: str = DEFAULT_LLAMACPP_MODEL,
        api_key: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        system_prompt: Optional[str] = None,
        timeout: int = DEFAULT_REQUEST_TIMEOUT,
        rate_limit: Optional[int] = None,
        base_url: str = DEFAULT_LLAMACPP_BASE_URL,
        on_truncation: str = "warn",
        think: Optional[bool] = None,
        json_format: bool = False,
    ) -> None:
        self.think = think
        self.json_format = json_format
        super().__init__(
            model=model, base_url=base_url, api_key=api_key, config=config,
            system_prompt=system_prompt, timeout=timeout, rate_limit=rate_limit, on_truncation=on_truncation,
        )

    def _probe_context(self) -> ContextInfo:
        """The window the server runs with, from ``/props`` (``default_generation_settings.n_ctx``).

        A server with several models needs the name; a single-model server ignores it. ``autoload=false``
        keeps the question from loading a model, which could evict another one.
        """
        response = self._http.get(
            f"{self._server_root}/props", params={"model": self.model, "autoload": "false"},
            headers=self._headers(), timeout=5, raise_on_status=False)
        status = response.status_code
        if status == 503 or (status == 400 and any(t in response.text for t in ("is not loaded", "is not running"))):
            raise WindowNotKnownYet(f"HTTP {status}: the model is not loaded")
        Connector.raise_for_response(response)
        props = Connector.json_or_raise(response)
        n_ctx = (props.get("default_generation_settings") or {}).get("n_ctx")
        return ContextInfo(loaded_length=n_ctx if isinstance(n_ctx, int) and n_ctx > 0 else None, source="llama.cpp")

    def _server_extra_body(self, cfg: GenerationConfig) -> dict:
        """Add the llama.cpp sampling parameters the OpenAI schema lacks, the JSON format and the thinking switch."""
        extra: dict = {"top_k": cfg.top_k, "repeat_penalty": cfg.repeat_penalty}
        response_format, think, allow_json = _call_options.get()
        if response_format is None and self.json_format:
            response_format = "json"
        if response_format is not None and allow_json:
            extra["response_format"] = _wire_format(response_format)
        think = self.think if think is None else think
        if think is not None:
            # A chat template without this switch ignores it.
            extra["chat_template_kwargs"] = {"enable_thinking": think}
        return extra

    def chat(
        self,
        prompt: str,
        history: Optional[list[Message]] = None,
        config: Optional[GenerationConfig] = None,
        system: Optional[str] = None,
        images: Optional[list[str]] = None,
        response_format: Optional[Union[str, dict]] = None,
        think: Optional[bool] = None,
    ) -> LLMResponse:
        """Single-turn (or multi-turn with explicit history) generation.

        ``response_format`` is ``"json"`` or a JSON-schema dict: the server lets the model write nothing else.
        ``think`` turns the model's thinking on or off. Both override the backend's own setting for this call.
        """
        with _options(response_format, think):
            return super().chat(prompt, history, config, system, images)

    def chat_collect(
        self,
        prompt: str,
        history: Optional[list[Message]] = None,
        config: Optional[GenerationConfig] = None,
        system: Optional[str] = None,
        images: Optional[list[str]] = None,
        response_format: Optional[Union[str, dict]] = None,
        think: Optional[bool] = None,
    ) -> LLMResponse:
        """Like ``chat()`` but streams internally, so long generations don't time out."""
        with _options(response_format, think):
            return super().chat_collect(prompt, history, config, system, images)

    async def async_chat(
        self,
        prompt: str,
        history: Optional[list[Message]] = None,
        config: Optional[GenerationConfig] = None,
        system: Optional[str] = None,
        images: Optional[list[str]] = None,
        response_format: Optional[Union[str, dict]] = None,
        think: Optional[bool] = None,
    ) -> LLMResponse:
        """Async variant of ``chat()``."""
        with _options(response_format, think):
            return await super().async_chat(prompt, history, config, system, images)

    def _chat_with_tools_full(self, messages: list, tools: list, **kwargs: Any) -> tuple:
        # llama.cpp refuses response_format together with tools, and an agent's tool loop wants free text.
        with _options(allow_json=False):
            return super()._chat_with_tools_full(messages, tools, **kwargs)


# ---------------------------------------------------------------------------
# Convenience factory functions
# ---------------------------------------------------------------------------

def llamacpp(model: str = DEFAULT_LLAMACPP_MODEL, system: Optional[str] = None, **kwargs) -> MakiLlamaCpp:
    """Generic llama.cpp wrapper — defaults to a single-model server on :8080."""
    return MakiLlamaCpp(model=model, system_prompt=system, **kwargs)
