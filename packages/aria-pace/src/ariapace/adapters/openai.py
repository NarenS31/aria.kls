"""OpenAI adapter. Duck-typed: it never imports ``openai``; pass a client with ``chat.completions.create``."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Union

from .generic import PacedTutor

Messages = Union[List[Dict[str, str]], Callable[[], List[Dict[str, str]]]]


def openai_hint_fn(client: Any, model: str, messages: Messages, **kwargs: Any) -> Callable[[], str]:
    """Return a ``write_hint`` that calls ``client.chat.completions.create`` only when the gate speaks."""
    def write_hint() -> str:
        msgs = messages() if callable(messages) else messages
        resp = client.chat.completions.create(model=model, messages=msgs, **kwargs)
        return str(resp.choices[0].message.content or "")
    return write_hint


def paced_openai(client: Any, model: str, messages: Messages, profile: str = "balanced", **kwargs: Any) -> PacedTutor:
    return PacedTutor(openai_hint_fn(client, model, messages, **kwargs), profile=profile)
