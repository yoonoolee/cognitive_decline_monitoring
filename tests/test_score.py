"""Checks for the eval scoring math. Run: python3 tests/test_score.py"""
import numpy as np
import pandas as pd

from cognitive_decline.evals import score


def toy_run(flags, gold, scenario="slow", n_patients=4):
    """One run: every patient has the same months, with the given flags and gold labels."""
    rows = []
    for p in range(n_patients):
        for m, (f, y) in enumerate(zip(flags, gold)):
            rows.append({"patient_id": f"P{p}", "month": m, "f": bool(f), "y": bool(y), "scenario": scenario})
    return pd.DataFrame(rows)


def test_metric_definitions():
    # 100 months: 20 dementia, 15 caught; 8 of the 80 normal months flagged
    c = np.array([15, 8, 5, 72], dtype=float)  # TP, FP, FN, TN
    m = score.from_counts(c)
    assert m["recall"] == 15 / 20
    assert m["false_alarm_rate"] == 8 / 80
    assert m["precision"] == 15 / 23
    assert m["accuracy"] == 87 / 100


def test_stable_has_no_recall():
    stable = toy_run(flags=[0, 1, 0, 0], gold=[0, 0, 0, 0], scenario="stable")
    out = score.compare({"baseline": stable}, np.random.default_rng(0)).set_index("metric")
    assert np.isnan(out.loc["recall", "value"]) and np.isnan(out.loc["precision", "value"])
    assert out.loc["false_alarm_rate", "value"] == 0.25


def test_paired_difference():
    gold = [0, 0, 1, 1]
    base = toy_run(flags=[0, 0, 0, 1], gold=gold)  # catches 1 of 2 dementia months
    mem = toy_run(flags=[0, 0, 1, 1], gold=gold)   # catches both
    out = score.compare({"baseline": base, "memory (perfect clinician)": mem}, np.random.default_rng(0))
    rec = out[(out.run != "baseline") & (out.metric == "recall")].iloc[0]
    assert rec.value == 1.0 and rec.diff_vs_baseline == 0.5
    # Every patient is identical, so every resample gives the same difference: the CI is a point
    assert rec.diff_ci_low == rec.diff_ci_high == 0.5


def test_delay_counts_missed_patients():
    """A never-caught patient drops out of the caught-only mean but counts in the minimum mean."""
    gold = [0, 1, 1, 1, 1]                                        # dementia from month 1 (onset)
    fast = toy_run(flags=[0, 1, 1, 1, 1], gold=gold, n_patients=1)  # flagged at onset: delay 0
    late = toy_run(flags=[0, 0, 0, 1, 1], gold=gold, n_patients=1)  # first flag month 3: delay 2
    never = toy_run(flags=[0, 0, 0, 0, 0], gold=gold, n_patients=1)  # followed months 1-4: at least 4
    late["patient_id"], never["patient_id"] = "P1", "P2"
    det = score.detection({"memory (perfect clinician)": pd.concat([fast, late, never])})
    row = det[det.group == "ALL"].iloc[0]
    assert row.share_caught == 2 / 3
    assert row.mean_delay_months == (0 + 2) / 2                   # caught patients only
    assert row.mean_delay_incl_missed_months == (0 + 2 + 4) / 3   # missed patient counts as 4


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
