"""Transcript cues for spoken math. Pure regex over the tail of the partial transcript; no models, no I/O.

The cue lists are a heuristic and English-only. They are not validated against real student speech.
"""
from __future__ import annotations

import re
from typing import Pattern

HELP = "help_request"
MID_CALC = "mid_calculation"
HESITATION = "hesitation"
FINAL = "final_answer"
NEUTRAL = "neutral"

_NUM = (r"(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
        r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|half|halves|thirds?|fourths?|quarters?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?|x|y|n)")

_HELP: Pattern[str] = re.compile(
    r"\b(?:i(?:'m| am) (?:stuck|lost)|i (?:really )?(?:don'?t|do not) (?:know|get|understand)(?! (?:what|if|whether))|no idea|what(?:'s| is) (?:the )?next(?: step)?|what next|"
    r"what do i do|(?:help|hint)(?: me| please)?|give me a hint|(?:can|could) you (?:explain|help|show|give)|i give up|i need (?:a )?(?:hint|help))\b")
_NEG_HELP: Pattern[str] = re.compile(r"\b(?:don'?t|do not|no|not|without)\s+(?:need|want|ask(?:ing)? for)\s+(?:a\s+|any\s+)?(?:hint|help)\b|\bwithout (?:a )?(?:hint|help)\b|\bno hints?\b")
_MID_TAIL: Pattern[str] = re.compile(
    r"(?:\b(?:plus|minus|times|divided by|multiplied by|over|equals?|is|are|was|to the|squared by|carry the|carry|add|subtract|multiply|divide|which is|that'?s|"
    r"that gives|gives me|makes|so|and|then|by|of|from|with|the)\b|[+\-*/=^]|\.\.\.|…|—|-)[\s,]*$")
_FILLER_TAIL: Pattern[str] = re.compile(r"(?:\b(?:um+|uh+|er+|erm|hm+|hmm+|mm+|ah+|well|like|okay|ok|let me think|let me see|hold on|wait|give me a (?:sec|second|moment)|one sec)\b[\s,.…-]*)$")
_FINAL: Pattern[str] = re.compile(
    r"\b(?:(?:the |my )?answer is(?: " + _NUM + r")*|my answer|i got(?: " + _NUM + r")*|that'?s (?:it|my answer)|is that (?:right|correct)|(?:is|was)(?: " + _NUM + r")+ (?:right|correct)|am i right|so (?:x|y|n) (?:equals?|is) " + _NUM + r"(?: " + _NUM + r")*)\W*$")
_QUESTION: Pattern[str] = re.compile(r"\?\s*$")
_NORM: Pattern[str] = re.compile(r"[^\w\s'.+\-*/=^?…]")


def normalise(text: str) -> str:
    """Lowercase, drop most punctuation, keep operators and the trailing ellipsis marks, and keep only the last 30 words."""
    words = _NORM.sub(" ", text.lower()).split()
    return " ".join(words[-30:])


def classify(text: str) -> str:
    """One of HELP, MID_CALC, HESITATION, FINAL, NEUTRAL, from the end of a partial transcript."""
    t = normalise(text)
    if not t:
        return NEUTRAL
    last_clause = " ".join(t.split()[-12:])
    if _HELP.search(last_clause) and not _NEG_HELP.search(t):
        return HELP
    if _FILLER_TAIL.search(t):
        return HESITATION
    if _MID_TAIL.search(t):
        return MID_CALC
    if _FINAL.search(t) or _QUESTION.search(t):
        return FINAL
    return NEUTRAL
