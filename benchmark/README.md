---
pretty_name: ARIA-Pace Intervention-Timing Benchmark
license: mit
language: [en]
task_categories: [other]
tags: [education, intervention-timing, knowledge-tracing, math-tutoring, reproducibility]
size_categories: [n<1K]
---

# ARIA-Pace Intervention-Timing Benchmark

A reproducibility package for **when a math tutor should speak and when it should wait**, plus a local tool for two humans to label student messages and measure agreement.

> **Scope.** Everything here is offline log replay or tooling. Nothing measures learning, and **no classroom or efficacy claim is made**. "Interruption reduction" counts how many fewer hints a policy would have given than "speak on every wrong step", on historical logs.

## What is in this folder

| path | what |
|---|---|
| `evaluate.py` | verifies frozen files and pinned numbers; with `--reproduce`, replays the shipped policy on the validation split |
| `expected.json` | the pinned numbers and the sha256 of every source file |
| `reference/` | the frozen parameter files and stored result files the numbers come from (about 1 MB) |
| `data/problem_bank.jsonl` | the 30-problem math bank (prompt, answer or equation, topic, level); answers are re-derived by SymPy in the main repository |
| `annotate.html` | offline annotation tool for two raters, with Cohen's kappa and ground-truth export |
| `kappa.py` | the same agreement computation as a command-line script |
| `tutor_audit.py` | simulated multi-problem tutor audit: baseline vs the `quiet` gate, hints and estimated tokens; writes `results/audit-results.svg` and `results/audit_summary.md`. Simulated students only. `python benchmark/tutor_audit.py` |
| `data/sample_items.jsonl` | three invented example messages for trying the tool |

## Task and metrics

Source data: ASSISTments 2009-10 skill-builder logs (`skill_builder_data_corrected_collapsed.csv`, sha256 `162ef8d2...e6e5da`), split by student (60/20/20, seed 20261015). A sequence is one student's attempts on one problem set. A sequence is **wheel-spinning** if the student has not mastered it (three correct in a row) by opportunity 10. A **decision point** is a verified-wrong first attempt at opportunity 3 to 9; the policy either speaks or stays quiet.

- **Interruption reduction** = 1 - (sequences where the policy spoke) / (sequences where always-help spoke).
- **Missed-help rate** = share of wheel-spinning sequences with a help opportunity in which the policy never spoke.

Profiles quiet, balanced and supportive differ only in the threshold on calibrated risk (0.57, 0.19, 0.09).

## Results

Research pipeline (per-skill BKT, thresholds frozen on validation):

| profile | validation reduction / missed help | test (one-time, stored) reduction / missed help |
|---|---|---|
| quiet | 49.8% / 4.8% | 52.0% / 3.7% |
| balanced | 13.0% / 0.0% | 15.1% / 0.2% |
| supportive | 2.7% / 0.0% | 3.2% / 0.0% |

The **shipped policy** in the `aria-pace` package uses pooled (not per-skill) BKT parameters, because the SDK has no skill identifier. Recomputed on the validation split:

| profile | reduction | missed help |
|---|---|---|
| quiet | 43.9% | 3.4% |
| balanced | 6.9% | 0.0% |
| supportive | 0.0% | 0.0% |

So with pooled parameters only the **quiet** profile meaningfully differs from always-help. Run `python evaluate.py --reproduce` to regenerate the second table; it is checked against `expected.json` to 1e-9.

## Reproduce

```bash
python benchmark/evaluate.py                 # no raw data needed: hashes + pinned numbers; exit code 1 on any mismatch
python benchmark/evaluate.py --reproduce     # needs the raw CSV at aria_pace/data/raw/ and numpy, pandas, scikit-learn
```

## The locked test split

The test split was evaluated **once**, with parameters frozen beforehand (`reference/TEST_LOCK`). `evaluate.py` never re-runs it: it reads the stored result and checks its sha256. Treat it as spent for model selection. Student ids are not shipped; `make_split(seed=20261015)` regenerates them from the raw file, and their hashes are in `reference/frozen_val.json`'s lineage.

## Annotation tool

Open `annotate.html` in a browser (no server, no upload). Each rater loads the same items file (`item_id`, `text` per line), picks one of seven categories (PLANNING, FLOW, CONFUSED, RUSHING, FRUSTRATED, STUCK, INSIGHT, editable) and a 1 to 5 confidence, then exports CSV or JSONL. On the Agreement tab, load both exports to get raw agreement, unweighted Cohen's kappa with a seeded bootstrap interval, a confusion matrix, an `adjudication.csv` of disagreements, and `ground_truth.jsonl`. `kappa.py` does the same from the command line; kappa and agreement are identical to the browser, the bootstrap interval differs slightly because the random generators differ.

The seven categories come from the ARIA coding rubric for think-aloud text. They are descriptions of reasoning in a passage, not diagnoses of a person, and have not been validated against any external standard. Report kappa with its interval and the number of items.

## Limits

2009-10 data from US middle-school math; pooled parameters; opportunity counts, not time; correctness only; one dataset family. Offline replay cannot say whether students learn more. Annotation of real participant text needs ethics approval and consent from your own review process.

## Citation

ARIA Research Initiative, "ARIA-Pace benchmark", 2026. https://arialearning.org
