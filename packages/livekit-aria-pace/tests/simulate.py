from dataclasses import dataclass
from typing import Any, Dict, List

from livekit_aria_pace import AriaTurnDetector, VadBaseline


@dataclass
class Result:
    premature: int = 0          # turn ended while the student was going to keep talking
    segments_continuing: int = 0
    final_latencies: Any = None
    help_latencies: Any = None


def run(transcripts: List[Dict[str, Any]], policy: str) -> Result:
    r = Result(final_latencies=[], help_latencies=[])
    base = VadBaseline()
    for t in transcripts:
        det = AriaTurnDetector()
        for ok in t["prior"]:
            det.observe_answer(ok)
        for turn in t["turns"]:
            for text, silence, cont in turn["segs"]:
                need = base.required_silence_ms(text) if policy == "vad" else det.required_silence_ms(text)[0]
                barged = silence >= need
                if cont:
                    r.segments_continuing += 1
                    r.premature += barged
                elif barged:
                    (r.help_latencies if turn["help"] else r.final_latencies).append(need)
                else:
                    (r.help_latencies if turn["help"] else r.final_latencies).append(need)   # student waits; tutor speaks once need is reached
            if turn["after"] is not None:
                det.observe_answer(turn["after"])
    return r
