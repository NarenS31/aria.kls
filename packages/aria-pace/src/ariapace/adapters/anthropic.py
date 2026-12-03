"""Anthropic adapter. Duck-typed: it never imports ``anthropic``; pass a client with ``messages.create``."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Union

from .generic import PacedTutor

Messages = Union[List[Dict[str, str]], Callable[[], List[Dict[str, str]]]]


def anthropic_hint_fn(client: Any, model: str, messages: Messages, max_tokens: int = 300, **kwargs: Any) -> Callable[[], str]:
    """Return a ``write_hint`` that calls ``client.messages.create`` only when the gate speaks."""
    def write_hint() -> str:
        msgs = messages() if callable(messages) else messages
        resp = client.messages.create(model=model, max_tokens=max_tokens, messages=msgs, **kwargs)
        return "".join(getattr(b, "text", "") for b in resp.content)
    return write_hint


def paced_anthropic(client: Any, model: str, messages: Messages, profile: str = "balanced", **kwargs: Any) -> PacedTutor:
    return PacedTutor(anthropic_hint_fn(client, model, messages, **kwargs), profile=profile)
