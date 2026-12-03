// The floating pill, in a shadow root so the host page's CSS cannot reach it. All text states which layer says what.
import type { CadenceState } from "../core/cadence.ts";
import type { Verdict } from "../core/combine.ts";
import { FROZEN } from "../pace/frozen.ts";

export type PillApi = { render: (v: Verdict, pauseMs: number, nObs: number, enabled: boolean, note?: string) => void; destroy: () => void };
export type PillHandlers = { toggle: (on: boolean) => void; mark: (right: boolean) => void; reset: () => void };

const A_LABEL: Record<CadenceState, string> = { idle: "waiting for you to type", productive_struggle: "productive struggle", high_risk_stall: "stall" };

export function mountPill(doc: Document, h: PillHandlers): PillApi {
  const host = doc.createElement("div");
  host.id = "aria-pace-pill";
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `
  <style>
    :host{all:initial}
    .pill{position:fixed;right:16px;bottom:16px;z-index:2147483647;font:13px/1.4 system-ui,sans-serif;color:#20211d;background:#fff;border:1px solid #20211d;border-radius:14px;box-shadow:0 2px 10px rgba(0,0,0,.18);max-width:300px}
    .bar{display:flex;align-items:center;gap:8px;padding:6px 10px;cursor:pointer}
    .dot{width:10px;height:10px;border-radius:50%;background:#999}.hold .dot{background:#2e7d32}.open .dot{background:#d9822b}
    .lbl{flex:1;font-weight:600}
    .sw{position:relative;width:34px;height:18px;background:#bbb;border-radius:9px;border:0;padding:0;cursor:pointer}.sw[aria-checked=true]{background:#20211d}
    .sw::after{content:"";position:absolute;top:2px;left:2px;width:14px;height:14px;border-radius:50%;background:#fff;transition:left .15s}.sw[aria-checked=true]::after{left:18px}
    .panel{display:none;padding:8px 10px 10px;border-top:1px solid #ddd}.pill.expanded .panel{display:block}
    .panel p{margin:4px 0}.k{color:#62635a}.btns{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}
    button.b{font:inherit;padding:3px 8px;border:1px solid #20211d;border-radius:6px;background:#fff;cursor:pointer}
    button:focus-visible{outline:3px solid #1b5fd6;outline-offset:2px}
    .fine{font-size:11px;color:#62635a;margin-top:6px}
    @media (prefers-reduced-motion:reduce){.sw::after{transition:none}}
  </style>
  <div class="pill" role="region" aria-label="ARIA Pace">
    <div class="bar" id="bar"><span class="dot"></span><span class="lbl" id="lbl">ARIA</span>
      <button class="sw" id="sw" role="switch" aria-checked="true" aria-label="Pacing on or off"></button></div>
    <div class="panel">
      <p><b>Layer A</b> <span class="k">(typing cadence, heuristic):</span> <span id="a"></span></p>
      <p><b>Layer B</b> <span class="k">(frozen quiet policy, from your marks):</span> <span id="b"></span></p>
      <p id="why" class="k"></p>
      <div class="btns"><button class="b" id="right">Got it on the first try</button><button class="b" id="wrong">Not right yet</button><button class="b" id="reset">Reset session</button></div>
      <p class="fine">Your marks are self-reported, not verified; the policy was fit on verified answers. Nothing leaves this device. Research prototype, no claim about learning.</p>
    </div>
  </div>`;
  doc.documentElement.appendChild(host);
  const $ = <T extends HTMLElement>(id: string) => root.getElementById(id) as T;
  const pill = root.querySelector(".pill") as HTMLElement;
  $("bar").addEventListener("click", (e) => { if ((e.target as Element).id !== "sw") pill.classList.toggle("expanded"); });
  $("sw").addEventListener("click", () => { const on = $("sw").getAttribute("aria-checked") !== "true"; $("sw").setAttribute("aria-checked", String(on)); h.toggle(on); });
  $("right").addEventListener("click", () => h.mark(true));
  $("wrong").addEventListener("click", () => h.mark(false));
  $("reset").addEventListener("click", () => h.reset());

  return {
    render(v, pauseMs, nObs, enabled, note) {
      $("sw").setAttribute("aria-checked", String(enabled));
      pill.classList.toggle("hold", enabled && v.hold);
      pill.classList.toggle("open", enabled && !v.hold);
      $("lbl").textContent = !enabled ? "ARIA: off" : v.hold ? "ARIA: holding hints" : "ARIA: scaffolding open";
      $("a").textContent = `${A_LABEL[v.a]}, pause ${(pauseMs / 1000).toFixed(1)} s`;
      const d = v.b.decision;
      $("b").textContent = d && d.risk !== null ? `risk ${d.risk.toFixed(2)} vs bar ${d.tau.toFixed(2)} (${d.framing === "high_risk_stall" ? "high-risk stall" : "productive struggle"}), ${nObs} marked` : `no marks yet (bar ${FROZEN.taus.quiet.toFixed(2)})`;
      $("why").textContent = note ?? v.why;
    },
    destroy: () => host.remove(),
  };
}
