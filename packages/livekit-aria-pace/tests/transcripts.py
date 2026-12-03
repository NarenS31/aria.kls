"""Ten scripted multi-turn spoken-math transcripts. Invented illustrations, not recorded students.

Segment = (partial transcript so far in this turn, silence in ms that follows, continues): `continues` is True when the student speaks again after that
silence, so ending the turn there is a premature barge-in. Each turn's last segment is the true end of the turn; its silence is how long the student waits.
A turn may be `help` (explicit request) and may carry `after`: the verified first-try result the tutor logic records once the turn ends.
"""
from typing import Any, Dict, List, Optional, Tuple

Seg = Tuple[str, int, bool]


def turn(segs: List[Seg], help: bool = False, after: Optional[bool] = None) -> Dict[str, Any]:
    return {"segs": segs, "help": help, "after": after}


TRANSCRIPTS: List[Dict[str, Any]] = [
    {"id": "arith-47x6", "prior": [], "turns": [
        turn([("okay so forty seven times six", 400, True), ("okay so forty seven times six um", 2600, True), ("forty times six is two forty", 1500, True),
              ("and seven times six is forty two", 1000, True), ("so two eighty two", 3000, False)], after=True),
        turn([("is two eighty two right", 2500, False)])]},
    {"id": "solve-2x+7", "prior": [True], "turns": [
        turn([("um so two x plus seven equals fifteen", 900, True), ("so subtract seven", 1800, True), ("two x equals", 4500, True),
              ("two x equals eight", 800, True), ("so x equals four", 3000, False)], after=True),
        turn([("so is that right", 2500, False)])]},
    {"id": "stuck-quadratic", "prior": [True, False], "turns": [
        turn([("x squared minus five x plus six", 1000, True), ("um I don't know how to start", 3000, False)], help=True, after=False)]},
    {"id": "fraction-add", "prior": [True, True], "turns": [
        turn([("one half plus one third", 700, True), ("hmm", 3000, True), ("so common denominator is six", 1300, True), ("three sixths plus", 2500, True),
              ("two sixths", 900, True), ("which is five sixths", 3000, False)], after=True),
        turn([("next one", 700, True), ("three fourths minus um", 2200, True), ("one fourth", 900, True), ("is one half", 3000, False)], after=True)]},
    {"id": "chain-rule", "prior": [True, True, False], "turns": [
        turn([("derivative of x squared plus one cubed", 800, True), ("so I bring down the three", 1400, True), ("three times x squared plus one squared", 2200, True),
              ("times the derivative of the inside which is", 3500, True), ("two x", 3000, False)], after=True)]},
    {"id": "stall-after-misses", "prior": [False, False, False], "turns": [
        turn([("let me think", 3000, False)])]},
    {"id": "help-mid-sentence", "prior": [], "turns": [
        turn([("so x plus", 1500, True), ("what's the next step", 3000, False)], help=True)]},
    {"id": "negated-help", "prior": [True], "turns": [
        turn([("I don't need a hint", 900, True), ("let me try seven times eight", 1600, True), ("fifty six", 3000, False)], after=True)]},
    {"id": "decimal", "prior": [True, False], "turns": [
        turn([("zero point two five times", 2500, True), ("forty", 900, True), ("so it's ten", 3000, False)], after=True)]},
    {"id": "trig-value", "prior": [True, True], "turns": [
        turn([("sine of pi over six", 600, True), ("sine of pi over six is um", 2800, True), ("one half", 1000, True),
              ("plus cosine of pi over three which is also one half", 1700, True), ("so the answer is one", 3000, False)], after=True),
        turn([("cosine of pi over four is", 3200, True), ("root two over two", 3000, False)], after=True)]},
]
