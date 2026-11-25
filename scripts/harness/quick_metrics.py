"""TEMPORARY sanity-check metrics for harness outputs, until the team's eval script exists.

Use only on DEV outputs while building. Final numbers must come from the shared eval script, so
metrics are computed in one place only (if two scripts compute them, they can quietly disagree).

Reads a harness output CSV, joins the gold labels and scenario (never seen by the system), and
prints per scenario: accuracy, precision, recall, false alarm rate, and how often the LLM was called.

  python3 scripts/harness/quick_metrics.py data/outputs/memory_dev_perfect_stub.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SYNTH = ROOT / "data" / "synthetic"


def metrics(df: pd.DataFrame) -> pd.Series:
    y, f = df.gold_dementia.astype(bool), df.flag.astype(bool)
    tp, fp = (y & f).sum(), (~y & f).sum()
    fn, tn = (y & ~f).sum(), (~y & ~f).sum()
    nan = float("nan")
    return pd.Series({
        "checkins": len(df),
        "accuracy": (tp + tn) / len(df),
        "precision": tp / (tp + fp) if tp + fp else nan,   # of all flags, share that were right
        "recall": tp / (tp + fn) if tp + fn else nan,      # of all dementia months, share caught
        "false_alarm_rate": fp / (fp + tn) if fp + tn else nan,  # of non-dementia months, share flagged
        "llm_call_rate": df.llm_called.mean(),
    })


def main(path: str):
    out = pd.read_csv(path)
    gold = pd.concat(pd.read_csv(f, usecols=["patient_id", "month", "gold_dementia"])
                     for f in SYNTH.glob("checkins_*.csv.gz"))
    scen = pd.read_csv(SYNTH / "patients.csv", usecols=["patient_id", "scenario"])
    df = out.merge(gold, on=["patient_id", "month"]).merge(scen, on="patient_id")
    table = df.groupby("scenario").apply(metrics, include_groups=False)
    table.loc["ALL"] = metrics(df)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    print(table.round(3))


if __name__ == "__main__":
    main(sys.argv[1])
