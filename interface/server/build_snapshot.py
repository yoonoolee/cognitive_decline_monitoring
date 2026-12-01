"""Build the panel the interface serves.

Reads a few test-split patients, grades their check-ins with the monitoring system's
scorer, and flags each month with the stub detector. Reviews come from the same
simulated clinician the evals use (perfect, flags plus a yearly checkup). The
result matches a predictions file: one row per check-in, without gold labels.
"""
import json
from pathlib import Path

import pandas as pd

from cognitive_decline.evals.clinician import clinician_feedback
from cognitive_decline.evals.config import EvalConfig
from cognitive_decline.evals.run import is_reviewed
from cognitive_decline.monitoring_system.detector import parse_decision
from cognitive_decline.monitoring_system.llm import StubLLM
from cognitive_decline.monitoring_system.patient_memory import DOMAIN_MAX, domain_scores
from cognitive_decline.monitoring_system.quiz import TOTAL_MAX, score_checkin
from cognitive_decline.paths import SYNTH

# One or two of each scenario, short enough to read as a single curve.
ORDER = ["P04526", "P05895", "P01974", "P01805", "P00390", "P00570", "P01216", "P01296"]

OUT = Path(__file__).resolve().parent / "snapshot.json"


def load_checkins(ids):
    wanted = set(ids)
    cols = ["patient_id", "month", "date", "answers", "gold_p", "gold_dementia"]
    frames = []
    for path in sorted(SYNTH.glob("checkins_*.csv.gz")):
        for chunk in pd.read_csv(path, usecols=cols, chunksize=200_000):
            chunk = chunk[chunk.patient_id.isin(wanted)]
            if not chunk.empty:
                frames.append(chunk)
    return pd.concat(frames, ignore_index=True)


def main():
    patients = pd.read_csv(SYNTH / "patients.csv").set_index("patient_id")
    checkins = load_checkins(ORDER)
    stub = StubLLM()
    ecfg = EvalConfig()
    panel = []

    for pid in ORDER:
        info = patients.loc[pid]
        rows = checkins[checkins.patient_id == pid].sort_values("month")
        race = info.raceeth
        months = []
        for row in rows.itertuples(index=False):
            scores = domain_scores(score_checkin(row.date, int(row.month), row.answers))
            decision = parse_decision(stub.complete("", [], {"total": scores["total"]}).text)
            review = None
            if is_reviewed(ecfg, int(row.month), decision["flag"]):
                review = clinician_feedback(
                    decision["flag"], int(row.gold_dementia), float(row.gold_p), race,
                    condition=ecfg.clinician_condition,
                )
            months.append({
                "month": int(row.month),
                "date": str(row.date)[:10],
                "memory": scores["memory"],
                "orientation": scores["orientation"],
                "attention": scores["attention"],
                "naming": scores["naming"],
                "total": scores["total"],
                "flag": bool(decision["flag"]),
                "review": review,
            })
        totals = [m["total"] for m in months]
        marks = [totals[round(i * (len(totals) - 1) / 4)] for i in range(5)]
        print(f"{pid}  n={len(months):3d}  totals {marks}  flags {sum(m['flag'] for m in months)}")
        panel.append({
            "id": pid,
            "birth_year": int(info.birth_year),
            "sex": str(info.sex),
            "education": str(info.education),
            "months": months,
        })

    snapshot = {
        "scales": {**{k: int(v) for k, v in DOMAIN_MAX.items()}, "total": int(TOTAL_MAX)},
        "patients": panel,
    }
    OUT.write_text(json.dumps(snapshot))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
