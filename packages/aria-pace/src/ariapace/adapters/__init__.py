"""Thin adapters that put the ARIA-Pace gate in front of a hint-writing LLM call."""
from .anthropic import anthropic_hint_fn, paced_anthropic
from .generic import PacedTutor, StepResult
from .openai import openai_hint_fn, paced_openai

__all__ = ["PacedTutor", "StepResult", "openai_hint_fn", "paced_openai", "anthropic_hint_fn", "paced_anthropic"]
