"""Thin wrapper around litellm so every model call goes through one place.

Using litellm means the same code targets Ollama, OpenAI, or Anthropic - the
only thing that changes is the model string in config / .env.
"""

import json
import re
from typing import Type, TypeVar

from litellm import completion
from pydantic import BaseModel

import config

T = TypeVar("T", bound=BaseModel)


def chat(messages: list[dict], model: str | None = None, **kwargs) -> str:
    """Plain text completion. Returns the assistant's reply string."""
    response = completion(
        model=model or config.LLM_MODEL,
        messages=messages,
        temperature=kwargs.pop("temperature", config.TEMPERATURE),
        **kwargs,
    )
    return response.choices[0].message.content


def _extract_json(text: str) -> str:
    """Best-effort pull of a JSON object out of an LLM reply.

    Local models (llama3.2) sometimes wrap JSON in prose or ```json fences, so
    we strip those before parsing instead of failing outright.
    """
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        return fenced.group(1)
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        return brace.group(0)
    return text


def structured(messages: list[dict], schema: Type[T], model: str | None = None, **kwargs) -> T:
    """Completion parsed into a Pydantic model, with a robust fallback.

    First asks the provider for structured output via ``response_format``; if the
    model returns something that doesn't validate, we retry parsing the raw text
    with a JSON-extraction heuristic before raising.
    """
    response = completion(
        model=model or config.JUDGE_MODEL,
        messages=messages,
        temperature=kwargs.pop("temperature", config.TEMPERATURE),
        response_format=schema,
        **kwargs,
    )
    content = response.choices[0].message.content
    try:
        return schema.model_validate_json(content)
    except Exception:
        return schema.model_validate(json.loads(_extract_json(content)))
