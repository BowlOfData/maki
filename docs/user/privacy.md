# Private data

Keep private data out of hosted models, also when a backend fails over. The rule is enforced in code: a call that would break it raises `PrivateDataError` and nothing is sent.

It is **off by default**. You say what is private:

```python
from maki import Agent, FallbackBackend

# Everything this agent handles is private: local models only.
agent = Agent("clerk", FallbackBackend(["ollama:gemma4:26b", "openai:gpt-4o"]), private=True)

# Hosted first, until a tool returns private data. Then local only.
agent = Agent("assistant", FallbackBackend(["anthropic:claude-sonnet-5-5", "ollama:gemma4:26b"]),
              private_tools=["file_reader__*", "rag_memory__*"])
agent.load_plugin("file_reader")
```

- `private=True` drops the hosted members of a fallback chain. With no local model left, creating the agent fails.
- `private_tools` takes `plugin__method` patterns. Calling a matching tool makes the agent private *before* the tool runs. With no local model, the tool is blocked and the model is told why. If the local model has no native tool calls, the task continues with `TOOL:` directives.
- `agent.mark_private()` does the same from your code, for example before you pass in a private prompt.
- `agent.private` tells you the current state. There is no way back, because the conversation, memory and history may hold the data. Use a new agent for public work.

An agent with either option works on its own copy of the fallback chain, so other agents that share the chain are not affected. Read token counts from `agent.usage`.

## What counts as local

| Backend | Local when |
|---|---|
| Ollama, llama.cpp, vLLM | the URL is `localhost`, or a literal loopback or private-network address (`10.x`, `172.16-31.x`, `192.168.x`, `fc00::/7`) |
| Ollama cloud models (`...:cloud`, `...-cloud`) | never: the local daemon forwards them |
| HuggingFace (in process) | always |
| OpenAI, Anthropic, OpenRouter, your own backend class | never, unless you say so |
| `FallbackBackend` | every member is local |

A server reached by host name (`http://gpu-box:11434`) counts as hosted until you vouch for it with `backend.is_local = True`. Set it to `False` for something maki cannot see through, such as a proxy on `localhost`, or an Ollama alias, that forwards to a hosted model.

## Between agents

When a private agent's result goes to another agent, the receiver becomes private as well. This covers workflow dependencies, the final synthesis of `coordinate_agents` and `collaborative_task`, verifiers, loop judges and eval judges. A receiver that cannot run locally is not given the data, and that step fails.

The same holds when an agent is used as another agent's tool, in both directions: a private agent's tool cannot ask an agent on a hosted model, and an agent that asks a private one becomes private, or gets an error instead of the answer. (A plugin that starts its own threads must run them in a copy of the current context, `contextvars.copy_context()`, for this to work.)

- An agent on a mixed fallback chain must have been created with `private=True` or `private_tools=`; otherwise it is refused.
- Remote agents (`AgentProxy`) are refused: maki cannot check which model they use.
- Checkpoints, `to_dict()`, workflow state and loop checkpoints remember that the data is private, so a resumed run follows the same rule.

## On a server

```yaml
name: clerk
model: gemma4:26b
fallback:
  - openai:gpt-4o
private_tools: ["file_reader__*"]   # or  private: true
# local: true                       # vouch for this backend; also valid in fallback: mappings and judge:
```

## What it does not cover

- **Data you pass on yourself.** If your code takes one agent's answer and gives it to another, call `mark_private()` on the receiver first.
- **Tools that send data out.** A private agent can still put text in a web search or an upload. Block those with [`DenyTools`](middleware.md), or have a person approve them with `ToolApproval`.
- **Plugins that call a model of their own**, such as a custom embedder, or your own `agent.summarizer` function. Plugins that use the agent's model are covered.
- **Direct backend calls** (`backend.chat(...)`) outside an agent.
- **Data sent before the agent became private**, and private data that arrives through a tool you did not list.
