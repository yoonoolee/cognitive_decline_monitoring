"""Run one system over one split and write one output row per check-in.

This is the file you run. It holds the order of work and nothing else; every step lives in src/.

Months are processed in calendar order across ALL patients (month 0 for everyone, then month 1,
...), and each month runs in three phases:

  Phase A, prepare (every patient, no LLM yet)
    1. observe : patient memory takes in this month's check-in (visible columns only)
    2. card    : code computes the summary card from memory
    3. lookup  : clinician memory reports verdicts in similar situations (other patients)
    4. gate    : code decides whether anything changed enough to pay for an LLM call
  Phase B, decide (all of this month's LLM calls at once, in parallel)
    5. decide  : the LLM answers, or the last decision is reused
  Phase C, record and learn (every patient)
    6. save     : the decision is written down BEFORE any feedback is seen
    7. feedback : the simulated clinician answers (only on flagged months, by default)
    8. learn    : both memories store the answer

Why phases: every patient in month m sees clinician memory exactly as it was at the end of month
m-1. So results don't depend on which patient happens to come first within a month, and all of a
month's calls can go out together (in parallel now, or as one Batch API batch later).

Baseline: no memory, no gate, no feedback. Its prompts for a month are also sent together.

Examples (from the repo root):
  python3 scripts/harness/run_harness.py --system memory --split dev --limit 10
      memory system, 10 dev patients, free stub LLM: tests the whole loop for nothing
  python3 scripts/harness/run_harness.py --system baseline --split dev --llm claude --limit 10
      no-memory baseline, real Claude calls, 10 patients: measures tokens and cost
Output: data/outputs/<system>_<split>_<clinician>_<llm>.csv plus a .config.json next to it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinician import clinician_feedback  # noqa: E402
from clinician_memory import ClinicianMemory  # noqa: E402
from data_access import load_split  # noqa: E402
from detector import SYSTEM_PROMPT, build_baseline_prompt, build_memory_prompt, parse_decision  # noqa: E402
from gate import gate_decision  # noqa: E402
from harness_config import HarnessConfig  # noqa: E402
from llm import make_llm  # noqa: E402
from patient_memory import PatientMemory  # noqa: E402

OUT_DIR = ROOT / "data" / "outputs"
OUTPUT_COLUMNS = ["patient_id", "month", "flag", "confidence", "system", "clinician_condition",
                  "llm_called", "gate_reason", "parse_error", "reason"]


def parse_args() -> tuple[HarnessConfig, argparse.Namespace]:
    """Command-line options. Each one overrides a HarnessConfig default."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", choices=["memory", "baseline"], default="memory")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--limit", type=int, default=None, help="only this many patients (cheap test runs)")
    p.add_argument("--llm", choices=["stub", "claude"], default="stub")
    p.add_argument("--model", default=HarnessConfig.model)
    p.add_argument("--workers", type=int, default=HarnessConfig.max_workers,
                   help="how many LLM calls run at once")
    p.add_argument("--clinician", choices=["perfect", "noisy", "biased"], default="perfect")
    p.add_argument("--feedback-policy", choices=["flags_only", "all"], default="flags_only")
    p.add_argument("--no-gate", action="store_true", help="call the LLM every month (costly)")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    cfg = HarnessConfig(system=a.system, llm=a.llm, model=a.model, max_workers=a.workers,
                        clinician_condition=a.clinician, feedback_policy=a.feedback_policy,
                        gate_enabled=not a.no_gate)
    return cfg, a


def patient_rng(patient_id: str) -> np.random.Generator:
    """A random generator seeded from the patient ID, so the noisy clinician is repeatable."""
    return np.random.default_rng(int(patient_id.lstrip("P")))


def run(cfg: HarnessConfig, split: str, limit: int | None, out_path: Path) -> pd.DataFrame:
    vis_checkins, vis_patients, ans_checkins, ans_patients = load_split(split, limit)

    # Group rows by month once, so the loop below can walk calendar months in order
    by_month = {m: g for m, g in vis_checkins.groupby("month")}
    background = vis_patients.set_index("patient_id").to_dict("index")

    # Answer lookups, used ONLY by the simulated clinician in phase C, after decisions are saved
    gold = ans_checkins.set_index(["patient_id", "month"])[["gold_p", "gold_dementia"]].to_dict("index")
    raceeth = ans_patients.set_index("patient_id")["raceeth"].to_dict()

    llm = make_llm(cfg, OUT_DIR / "llm_cache.sqlite")
    memories = {}                     # patient_id -> PatientMemory
    clin_mem = ClinicianMemory(cfg)   # one shared store for the whole run
    rngs = {}
    rows = []
    started = time.time()
    condition = cfg.clinician_condition if cfg.system == "memory" else "none"

    for month in sorted(by_month):
        month_rows = by_month[month].to_dict("records")

        if cfg.system == "baseline":
            # ---- No memory: this month only, all patients' prompts sent together ----------
            requests = [(SYSTEM_PROMPT, *build_baseline_prompt(r, background[r["patient_id"]]))
                        for r in month_rows]
            for r, answer in zip(month_rows, llm.complete_many(requests)):
                d = parse_decision(answer)
                rows.append([r["patient_id"], month, d["flag"], d["confidence"], "baseline",
                             condition, True, "", d["parse_error"], d["reason"]])
            continue

        # ---- Phase A: prepare every patient (no LLM, no feedback yet) ---------------------
        prepared = []   # (pid, card, call, why) per patient this month
        requests = []   # prompts for the patients whose gate said "call"
        for r in month_rows:
            pid = r["patient_id"]
            mem = memories.get(pid)
            if mem is None:
                mem = memories[pid] = PatientMemory(pid, background[pid], cfg)
            mem.observe(r)                                                   # 1
            card = mem.card()                                                # 2
            lesson = clin_mem.lookup(card, pid)                              # 3
            call, why = gate_decision(card, mem.last_llm_card, mem.months_since_llm, cfg)  # 4
            if call:
                user, meta = build_memory_prompt(card, lesson)
                requests.append((SYSTEM_PROMPT, user, meta))
            prepared.append((pid, card, call, why))

        # ---- Phase B: all of this month's LLM calls at once ------------------------------
        answers = iter(llm.complete_many(requests))                         # 5

        # ---- Phase C: save each decision, THEN get feedback and learn ---------------------
        for pid, card, call, why in prepared:
            mem = memories[pid]
            if call:
                decision = parse_decision(next(answers))
                mem.remember_llm_card(card)
            else:
                decision = {"flag": card["prev_flag"], "confidence": card["prev_confidence"],
                            "reason": "reused last decision", "parse_error": False}

            mem.record_decision(decision["flag"], decision["confidence"], called_llm=call)  # 6
            rows.append([pid, month, decision["flag"], decision["confidence"], "memory",
                         condition, call, why, decision["parse_error"], decision["reason"]])

            # 7: the clinician answers, AFTER the decision is saved above
            reviewed = cfg.feedback_policy == "all" or decision["flag"]
            if reviewed:
                g = gold[(pid, month)]
                rng = rngs.setdefault(pid, patient_rng(pid))
                fb = clinician_feedback(decision["flag"], g["gold_dementia"], g["gold_p"], raceeth[pid],
                                        condition=cfg.clinician_condition,
                                        error_rate=cfg.clinician_error_rate, rng=rng)
                says_dementia = mem.record_feedback(fb)                      # 8
                clin_mem.add_case(card, pid, says_dementia)

    llm.close()
    out = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    # Save the exact settings next to the output, so the run can be reproduced
    cfg.extra = {"split": split, "limit": limit, "n_patients": int(out.patient_id.nunique()),
                 "n_checkins": len(out), "llm_calls_needed": int(out.llm_called.sum()),
                 "cache_hits": llm.hits, "new_api_calls": llm.misses,
                 "parse_errors": int(out.parse_error.sum()),
                 "clinician_reviews": clin_mem.reviews, "clinician_votes": clin_mem.size(),
                 "seconds": round(time.time() - started, 1)}
    out_path.with_suffix(".config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    return out


def main():
    cfg, a = parse_args()
    name = f"{cfg.system}_{a.split}_{cfg.clinician_condition if cfg.system == 'memory' else 'none'}_{cfg.llm}"
    if a.limit:
        name += f"_n{a.limit}"
    out_path = a.out or OUT_DIR / f"{name}.csv"
    out = run(cfg, a.split, a.limit, out_path)
    print(f"wrote {out_path}  ({len(out)} check-ins, {out.patient_id.nunique()} patients)")
    print(json.dumps(cfg.extra, indent=2))


if __name__ == "__main__":
    main()
