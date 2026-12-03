from types import SimpleNamespace
from typing import Any, Dict, List

from ariapace.adapters import PacedTutor, paced_anthropic, paced_openai


class FakeOpenAI:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="try the next move"))])


class FakeAnthropic:
    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        return SimpleNamespace(content=[SimpleNamespace(text="try "), SimpleNamespace(text="the next move")])


MSGS = [{"role": "user", "content": "hint please"}]


def test_generic_calls_writer_only_when_speaking() -> None:
    n: List[int] = []

    def write() -> str:
        n.append(1)
        return "hint"

    t = PacedTutor(write, profile="quiet")
    assert t.step(correct=True).hint is None and not n
    r = t.step(correct=False)                    # attempt 2: old rule, speaks
    assert r.decision.speak and r.hint == "hint" and n == [1]


def test_immediate_mode_speaks_on_every_wrong_step() -> None:
    t = PacedTutor(lambda: "h", immediate=True)
    results = [t.step(c).decision.speak for c in (False, False, True, False, False, False)]
    assert results == [True, True, False, True, True, True]


def test_openai_adapter() -> None:
    client = FakeOpenAI()
    t = paced_openai(client, "any-model", MSGS, temperature=0)
    assert t.step(correct=True).hint is None and client.calls == []
    assert t.step(correct=False).hint == "try the next move"
    assert client.calls[0]["model"] == "any-model" and client.calls[0]["temperature"] == 0


def test_anthropic_adapter_with_lazy_messages() -> None:
    client = FakeAnthropic()
    t = paced_anthropic(client, "any-model", lambda: MSGS)
    assert t.step(correct=False).hint == "try the next move"
    assert client.calls[0]["max_tokens"] == 300
