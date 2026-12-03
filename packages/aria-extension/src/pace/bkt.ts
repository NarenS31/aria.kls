// Port of packages/aria-pace/src/ariapace/bkt.py. Plain TypeScript with explicit .ts imports so Node can run it unbundled (scripts/check-parity.mjs).
export type BktParams = { prior: number; learn: number; guess: number; slip: number };

const EPS = 1e-6;

/** P(no mastery in opportunities obs.length+1 .. horizon | obs); 0 once the last masteryRun answers are all right. */
export function rawRisk(obs: readonly number[], par: BktParams, horizon = 10, masteryRun = 3): number {
  if (obs.length === 0) throw new Error("rawRisk needs at least one observation");
  let run = 0;
  for (let i = obs.length - 1; i >= 0; i--) {
    if (obs[i] !== 1) break;
    run++;
  }
  if (run >= masteryRun) return 0;
  let pk = par.prior;
  let pkPost = pk;
  for (const x of obs) {
    const e1 = x === 1 ? 1 - par.slip : par.slip;
    const e0 = x === 1 ? par.guess : 1 - par.guess;
    pk = (pk * e1) / (pk * e1 + (1 - pk) * e0);
    pkPost = pk;
    pk = pk + (1 - pk) * par.learn;
  }
  let d: number[][] = [new Array(masteryRun).fill(0), new Array(masteryRun).fill(0)];
  d[1][run] = pkPost;
  d[0][run] = 1 - pkPost;
  for (let t = obs.length + 1; t <= horizon; t++) {
    const nd: number[][] = [new Array(masteryRun).fill(0), new Array(masteryRun).fill(0)];
    for (let ls = 0; ls < 2; ls++) {
      for (let r = 0; r < masteryRun; r++) {
        const m = d[ls][r];
        if (m === 0) continue;
        const trans: Array<[number, number]> = [
          [1, ls === 1 ? 1.0 : par.learn],
          [0, ls === 1 ? 0.0 : 1 - par.learn],
        ];
        for (const [ls2, pt] of trans) {
          if (pt === 0) continue;
          const pc = ls2 === 1 ? 1 - par.slip : par.guess;
          if (r + 1 < masteryRun) nd[ls2][r + 1] += m * pt * pc;
          nd[ls2][0] += m * pt * (1 - pc);
        }
      }
    }
    d = nd;
  }
  return d[0].reduce((a, b) => a + b, 0) + d[1].reduce((a, b) => a + b, 0);
}

export function calibrate(raw: number, platt: { intercept: number; slope: number }): number {
  const s = Math.min(Math.max(raw, EPS), 1 - EPS);
  const z = platt.intercept + platt.slope * Math.log(s / (1 - s));
  return 1 / (1 + Math.exp(-z));
}
