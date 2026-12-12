"""Post-hoc check: how far does a "copy the last clinician review" rule get, with no model at all?

Rule: in month m, flag if and only if the most recent clinician review before month m said
dementia ("confirm" of a flag, or "dismiss" of a no-flag). Before a patient's first review, no flag.

This is not an independent system: it replays the clinician feedback from a memory run, and which
months were reviewed depends on that run's own flags. It measures how much information each
clinician answer carries (the gold label equals last month's almost every month).

    python3 -m cognitive_decline.evals.copy_rule data/evals/predictions/memory_test_*_claude.csv
"""
import argparse

import pandas as pd

from cognitive_decline.evals.score import from_counts, load_runs


def copy_rule_flags(df: pd.DataFrame) -> pd.Series:
    """The rule's flag for each row of one memory run (rows of any order; returned in df's index)."""
    d = df.sort_values(["patient_id", "month"])
    flag = d.flag.astype(float)
    said_dementia = flag.where(d.clinician_feedback == "confirm", 1 - flag)  # 1 = review said dementia
    said_dementia = said_dementia.where(d.clinician_feedback.notna())        # only reviewed months
    last = said_dementia.groupby(d.patient_id).shift(1)                     # reviews before this month
    last = last.groupby(d.patient_id).ffill()
    return last.fillna(0).astype(bool).reindex(df.index)


def metrics(y: pd.Series, f: pd.Series) -> dict[str, float]:
    counts = [(y & f).sum(), (~y & f).sum(), (y & ~f).sum(), (~y & ~f).sum()]
    return {k: float(v) for k, v in from_counts(pd.Series(counts, dtype=float).to_numpy()).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions", nargs="+", help="memory-version prediction CSVs")
    args = parser.parse_args()
    rows = []
    for label, df in load_runs(args.predictions).items():
        if label == "baseline":
            continue  # no clinician feedback to copy
        rule = copy_rule_flags(df)
        rows.append({"run": label, "system": "memory", **metrics(df.y, df.f)})
        rows.append({"run": label, "system": "copy-last-review rule", **metrics(df.y, rule),
                     "agreement_with_memory": float((rule == df.f).mean())})
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
