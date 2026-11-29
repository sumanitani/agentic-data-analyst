"""Provider-agnostic LLM layer.

`LangChainLLM` works with Anthropic or OpenAI (chosen in config) through LangChain's
`init_chat_model`. `ScriptedLLM` returns pre-written responses so the whole graph can be tested
offline, in CI, without an API key.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from .config import LLMConfig

T = TypeVar("T", bound=BaseModel)


class LLMOutputError(RuntimeError):
    """The model did not return output matching the requested schema."""


@dataclass
class Usage:
    """Token usage per graph node."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    by_node: dict[str, dict[str, int]] = field(default_factory=lambda: defaultdict(lambda: defaultdict(int)))

    def add(self, node: str, input_tokens: int, output_tokens: int) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.by_node[node]["calls"] += 1
        self.by_node[node]["input_tokens"] += input_tokens
        self.by_node[node]["output_tokens"] += output_tokens

    def snapshot(self) -> dict[str, int]:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "output_tokens": self.output_tokens}

    def cost_usd(self, cfg: LLMConfig) -> float | None:
        if cfg.price_per_mtok_input is None or cfg.price_per_mtok_output is None:
            return None
        return (self.input_tokens * cfg.price_per_mtok_input + self.output_tokens * cfg.price_per_mtok_output) / 1e6


class LLMClient(Protocol):
    usage: Usage

    def structured(self, schema: type[T], system: str, prompt: str, node: str) -> T: ...

    def text(self, system: str, prompt: str, node: str) -> str: ...


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
        elif isinstance(block, str):
            parts.append(block)
    return "".join(parts)


class LangChainLLM:
    """Real model calls through LangChain. Works with any provider init_chat_model supports."""

    def __init__(self, cfg: LLMConfig):
        from langchain.chat_models import init_chat_model

        kwargs: dict[str, Any] = {}
        if cfg.temperature is not None:
            kwargs["temperature"] = cfg.temperature
        self.cfg = cfg
        self.model = init_chat_model(cfg.model, model_provider=cfg.provider, **kwargs)
        self.usage = Usage()

    def _record(self, node: str, message: Any) -> None:
        meta = getattr(message, "usage_metadata", None) or {}
        self.usage.add(node, int(meta.get("input_tokens", 0)), int(meta.get("output_tokens", 0)))

    def structured(self, schema: type[T], system: str, prompt: str, node: str) -> T:
        from langchain_core.messages import HumanMessage, SystemMessage

        runnable = self.model.with_structured_output(schema, include_raw=True)
        out = runnable.invoke([SystemMessage(system), HumanMessage(prompt)])
        self._record(node, out.get("raw"))
        parsed = out.get("parsed")
        if parsed is None or out.get("parsing_error"):
            raise LLMOutputError(f"{node}: could not parse model output ({out.get('parsing_error')})")
        return parsed

    def text(self, system: str, prompt: str, node: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        message = self.model.invoke([SystemMessage(system), HumanMessage(prompt)])
        self._record(node, message)
        return _message_text(message.content)


Response = Any | Callable[[str], Any]


class ScriptedLLM:
    """Offline stand-in for tests and CI.

    `script` maps a node name to a list of responses, used in order. A response can be a dict
    (validated against the requested schema), a pydantic object, a string (for text calls) or a
    callable that receives the prompt and returns one of those.
    """

    def __init__(self, script: dict[str, list[Response]]):
        self.script = {node: list(responses) for node, responses in script.items()}
        self.prompts: dict[str, list[str]] = defaultdict(list)
        self.usage = Usage()

    def _next(self, node: str, prompt: str) -> Any:
        self.prompts[node].append(prompt)
        queue = self.script.get(node)
        if not queue:
            raise LLMOutputError(f"ScriptedLLM has no response left for node '{node}'")
        response = queue.pop(0) if len(queue) > 1 else queue[0]
        result = response(prompt) if callable(response) else response
        self.usage.add(node, max(1, len(prompt) // 4), 50)
        return result

    def structured(self, schema: type[T], system: str, prompt: str, node: str) -> T:
        result = self._next(node, prompt)
        return result if isinstance(result, schema) else schema.model_validate(result)

    def text(self, system: str, prompt: str, node: str) -> str:
        return str(self._next(node, prompt))


def build_llm(cfg: LLMConfig) -> LLMClient:
    return LangChainLLM(cfg)
