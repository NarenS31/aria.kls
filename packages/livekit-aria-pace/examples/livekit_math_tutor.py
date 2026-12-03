"""A LiveKit voice math tutor that waits out mental math.

Not run end to end here (it needs API keys and a LiveKit server); the adapter it uses is tested against livekit-agents 1.9.x.
Environment: LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, plus keys for the STT/LLM/TTS providers you choose, and TUTOR_LLM_MODEL.
    pip install "livekit-agents[openai,deepgram,silero]" livekit-aria-pace
    python examples/livekit_math_tutor.py dev
"""
from __future__ import annotations

import os

from livekit.agents import Agent, AgentSession, JobContext, RunContext, WorkerOptions, cli, function_tool
from livekit.plugins import deepgram, openai, silero

from livekit_aria_pace.livekit import AriaTurnDetection

INSTRUCTIONS = (
    "You are a patient math tutor on a voice call. Ask one problem at a time. Never give the final answer. "
    "When the student answers, judge it, then call record_answer with whether their FIRST try was correct."
)


class MathTutor(Agent):
    def __init__(self, aria: AriaTurnDetection) -> None:
        super().__init__(instructions=INSTRUCTIONS)
        self.aria = aria

    @function_tool
    async def record_answer(self, context: RunContext, correct: bool) -> str:
        """Record whether the student's first try on this problem was correct."""
        self.aria.observe_answer(correct)
        return "recorded"


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    aria = AriaTurnDetection()
    lo, hi = aria.recommended_endpointing()
    session = AgentSession(
        stt=deepgram.STT(),
        llm=openai.LLM(model=os.environ["TUTOR_LLM_MODEL"]),
        tts=openai.TTS(),
        vad=silero.VAD.load(),
        turn_detection=aria,
        min_endpointing_delay=lo,
        max_endpointing_delay=hi,
    )
    await session.start(room=ctx.room, agent=MathTutor(aria))
    await session.generate_reply(instructions="Greet the student and give the first problem.")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
