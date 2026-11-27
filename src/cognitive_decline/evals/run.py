"""Eval step 1: run one version of the monitoring system over one split, month by month.

Versions: "memory" (this patient's past months) or "baseline" (no memory, this month only). Writes one prediction
row per check-in. Scoring is step 2 (score.py). This file holds the order of work and nothing
else; the monitoring system lives in monitoring_system/, and the simulated clinician
(clinician.py) stands in for real feedback.

Months are processed in order across ALL patients, counted from each patient's first check-in
(month 0 for everyone, then month 1, ...), as if every patient enrolled at the same time. Each
month runs in three phases, so all of a month's LLM calls can go out together, in parallel:

  Phase A, prepare (every patient, no LLM yet)
    1. observe : patient memory takes in this month's check-in (visible columns only)
    2. prompt  : the patient's conversation so far, ending with this month's check-in
  Phase B, decide (all of this month's LLM calls at once, in parallel)
    3. decide  : the LLM answers for every patient
  Phase C, record (every patient)
    4. save     : the decision is written down BEFORE any feedback is seen
    5. feedback : the simulated clinician answers (flagged months + a yearly checkup, by default),
                  and patient memory stores it for the following months

Baseline: no memory, no feedback. Its prompts for a month are also sent together.

Examples (from the repo root):
  python3 -m cognitive_decline.evals.run --system memory --split dev --limit 10
      memory version, 10 dev patients, free stub LLM: tests the whole loop for nothing
  python3 -m cognitive_decline.evals.run --system baseline --split dev --llm claude --limit 1
      baseline version (no memory), real Claude calls, 1 patient: measures time and cost per call
Output: data/evals/predictions/<system>_<split>_<clinician>_<llm>.csv plus a .config.json next to it.

Resume: if a run stops (crash, dropped connection), run the same command again.
Every month already answered is replayed from the LLM cache for free, then it carries on.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from cognitive_decline.evals.clinician import clinician_feedback
from cognitive_decline.evals.config import EvalConfig
from cognitive_decline.evals.data_access import load_split
from cognitive_decline.monitoring_system.config import SystemConfig
from cognitive_decline.monitoring_system.detector import (
    SYSTEM_PROMPT,
    build_baseline_prompt,
    build_memory_prompt,
    parse_decision,
)
from cognitive_decline.monitoring_system.llm import make_llm
from cognitive_decline.monitoring_system.patient_memory import PatientMemory
from cognitive_decline.paths import EVALS, ROOT

OUTPUT_COLUMNS = ["patient_id", "month", "flag", "system", "clinician_condition", "parse_error", "reason",
                  "clinician_feedback"]


def parse_args() -> tuple[SystemConfig, EvalConfig, argparse.Namespace]:
    """Command-line options. Each one overrides a SystemConfig or EvalConfig default."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", choices=["memory", "baseline"], default="memory")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--limit", type=int, default=None, help="only this many patients (cheap test runs)")
    p.add_argument("--llm", choices=["stub", "claude"], default="stub")
    p.add_argument("--model", default=SystemConfig.model)
    p.add_argument("--workers", type=int, default=SystemConfig.max_workers,
                   help="how many LLM calls run at once")
    p.add_argument("--clinician", choices=["perfect", "noisy", "misses_early"], default="perfect")
    p.add_argument("--feedback-policy", choices=["flags_plus_yearly", "flags_only", "all"],
                   default=EvalConfig.feedback_policy)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    cfg = SystemConfig(system=a.system, llm=a.llm, model=a.model, max_workers=a.workers)
    ecfg = EvalConfig(clinician_condition=a.clinician, feedback_policy=a.feedback_policy)
    return cfg, ecfg, a


def patient_rng(patient_id: str) -> np.random.Generator:
    """A random generator seeded from the patient ID, so the noisy clinician is repeatable."""
    return np.random.default_rng(int(patient_id.lstrip("P")))


def is_reviewed(ecfg: EvalConfig, month: int, flagged: bool) -> bool:
    """Does the clinician review this month? month counts from 0 at the patient's first check-in."""
    if ecfg.feedback_policy == "all":
        return True
    yearly_checkup = (month + 1) % ecfg.yearly_review_months == 0
    return bool(flagged) or (ecfg.feedback_policy == "flags_plus_yearly" and yearly_checkup)


def run(cfg: SystemConfig, ecfg: EvalConfig, split: str, limit: int | None,
        out_path: Path) -> tuple[pd.DataFrame, dict]:
    """Run one version over one split. Returns (predictions, run stats); writes both to disk."""
    vis_checkins, vis_patients, ans_checkins, ans_patients = load_split(split, limit)

    # Group rows by month once, so the loop below can walk the months in order
    by_month = {m: g for m, g in vis_checkins.groupby("month")}
    background = vis_patients.set_index("patient_id").to_dict("index")

    # Answer lookups, used ONLY by the simulated clinician in phase C, after decisions are saved
    gold = ans_checkins.set_index(["patient_id", "month"])[["gold_p", "gold_dementia"]].to_dict("index")
    raceeth = ans_patients.set_index("patient_id")["raceeth"].to_dict()

    llm = make_llm(cfg, EVALS / "llm_cache.sqlite")
    memories = {}  # patient_id -> PatientMemory
    rngs = {}
    rows = []
    started = time.time()
    condition = ecfg.clinician_condition if cfg.system == "memory" else "none"

    months = sorted(by_month)
    for month in months:
        month_rows = by_month[month].to_dict("records")
        if month % 12 == 0:
            print(f"month {month}/{months[-1]}: {len(rows):,} check-ins done, {llm.misses:,} new LLM calls, "
                  f"{(time.time() - started) / 60:.1f} min", flush=True)

        if cfg.system == "baseline":
            # ---- No memory: this month only, all patients' prompts sent together ----------
            requests = [(SYSTEM_PROMPT, *build_baseline_prompt(r, background[r["patient_id"]]))
                        for r in month_rows]
            for r, answer in zip(month_rows, llm.complete_many(requests)):
                d = parse_decision(answer)
                rows.append({"patient_id": r["patient_id"], "month": month, **d, "system": "baseline",
                             "clinician_condition": condition})
            continue

        # ---- Phase A: prepare every patient (no LLM, no feedback yet) ---------------------
        pids = [r["patient_id"] for r in month_rows]
        requests = []   # one prompt per patient, same order as pids
        for pid, r in zip(pids, month_rows):
            mem = memories.setdefault(pid, PatientMemory(pid, background[pid]))
            mem.observe(r)                                                   # 1
            requests.append((SYSTEM_PROMPT, *build_memory_prompt(mem)))      # 2

        # ---- Phase B: all of this month's LLM calls at once ------------------------------
        answers = llm.complete_many(requests)                               # 3

        # ---- Phase C: save each decision, THEN get feedback -------------------------------
        for pid, answer in zip(pids, answers):
            mem = memories[pid]
            decision = parse_decision(answer)
            mem.record_decision(decision["flag"])                            # 4
            row = {"patient_id": pid, "month": month, **decision, "system": "memory",
                   "clinician_condition": condition}
            rows.append(row)

            # 5: the clinician answers, AFTER the decision is saved above
            if is_reviewed(ecfg, month, decision["flag"]):
                g = gold[(pid, month)]
                rng = rngs.setdefault(pid, patient_rng(pid))
                fb = clinician_feedback(decision["flag"], g["gold_dementia"], g["gold_p"], raceeth[pid],
                                        condition=ecfg.clinician_condition,
                                        error_rate=ecfg.clinician_error_rate, rng=rng)
                row["clinician_feedback"] = fb
                mem.record_feedback(fb)

    llm.close()
    out = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    # Save the exact settings next to the output, so the run can be reproduced
    stats = {"split": split, "limit": limit, "n_patients": int(out.patient_id.nunique()),
             "n_checkins": len(out),
             "cache_hits": llm.hits, "new_llm_calls": llm.misses,
             "parse_errors": int(out.parse_error.sum()),
             "clinician_reviews": int(out.clinician_feedback.notna().sum()),
             "seconds": round(time.time() - started, 1), **llm.usage()}
    saved = {"system": cfg.to_dict(), "eval": ecfg.to_dict(), "run": stats}
    out_path.with_suffix(".config.json").write_text(json.dumps(saved, indent=2))
    return out, stats


def main():
    # The repo's .env (gitignored) holds ANTHROPIC_API_KEY, and wins over any key in the shell
    load_dotenv(ROOT / ".env", override=True)
    cfg, ecfg, a = parse_args()
    name = f"{cfg.system}_{a.split}_{ecfg.clinician_condition if cfg.system == 'memory' else 'none'}_{cfg.llm}"
    if a.limit:
        name += f"_n{a.limit}"
    out_path = a.out or EVALS / "predictions" / f"{name}.csv"
    out, stats = run(cfg, ecfg, a.split, a.limit, out_path)
    print(f"wrote {out_path}  ({len(out)} check-ins, {out.patient_id.nunique()} patients)")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
