"""Клиент LLM: vLLM через OpenAI-совместимый API, стриминг текста и вызовов инструментов.

stream() - асинхронный генератор: сначала фрагменты текста (str),
последним элементом LLMStep с полным текстом и вызовами инструментов.
Так же устроен имитатор модели в тестах (протокол LLM).
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Protocol

import openai
from omegaconf import DictConfig
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolUnionParam


class LLMError(Exception):
    """Модель недоступна или ответила ошибкой: таймаут, нет соединения, 4xx/5xx."""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str   # JSON-строка от модели, проверяется в Toolbox


@dataclass
class LLMStep:
    """Итог одного вызова модели."""
    text: str
    tool_calls: list[ToolCall]
    finish_reason: str | None
    usage: dict[str, Any] | None


class LLM(Protocol):
    def stream(self, messages: list[ChatCompletionMessageParam],
               tools: list[ChatCompletionToolUnionParam]) -> AsyncIterator[str | LLMStep]: ...


class OpenAILLM:
    def __init__(self, cfg: DictConfig):
        self.model = cfg.model
        self.client = openai.AsyncOpenAI(
            base_url=cfg.infra.llm_base_url, api_key=cfg.infra.llm_api_key,
            timeout=cfg.model.timeout_s, max_retries=0,  # повторы решает агент, а не клиент
        )

    async def stream(self, messages: list[ChatCompletionMessageParam],
                     tools: list[ChatCompletionToolUnionParam]) -> AsyncIterator[str | LLMStep]:
        m = self.model
        text: list[str] = []
        calls: dict[int, ToolCall] = {}   # вызовы приходят кусками: индекс -> накопленный вызов
        finish, usage = None, None
        try:
            stream = await self.client.chat.completions.create(
                model=m.name, messages=messages, tools=tools,
                temperature=m.temperature, top_p=m.top_p, max_tokens=m.max_tokens,
                stream=True, stream_options={"include_usage": True},
                extra_body={"chat_template_kwargs": {"enable_thinking": m.enable_thinking}},
            )
            async with stream:  # при отмене запроса соединение закрывается, vLLM прекращает генерацию
                async for chunk in stream:
                    if chunk.usage:
                        usage = {"prompt_tokens": chunk.usage.prompt_tokens,
                                 "completion_tokens": chunk.usage.completion_tokens}
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    if choice.delta.content:
                        text.append(choice.delta.content)
                        yield choice.delta.content
                    for tc in choice.delta.tool_calls or []:
                        call = calls.setdefault(tc.index, ToolCall(tc.id or f"call_{tc.index}", "", ""))
                        if tc.function and tc.function.name:
                            call.name = tc.function.name
                        if tc.function and tc.function.arguments:
                            call.arguments += tc.function.arguments
                    finish = choice.finish_reason or finish
        except openai.APIError as e:
            raise LLMError(f"{type(e).__name__}: {e}") from e
        yield LLMStep("".join(text), [calls[i] for i in sorted(calls)], finish, usage)
