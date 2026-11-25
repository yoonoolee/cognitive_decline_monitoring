"""Eval step 2: score prediction files against the gold labels: memory version vs. baseline version.

Give it the prediction CSVs of one split (made by run.py). It joins the gold label and scenario
(never seen by the monitoring system) on patient_id + month and writes to data/evals/scores/<split>/:

  metrics.csv      per scenario and ALL: accuracy, precision, recall, false alarm rate, each with a
                   95% confidence interval, and each memory run's difference from the baseline
  over_time.csv    the same metrics by how long the system has known the patient (months 1-6,
                   7-12, 13-24, ...): does more history make the system more accurate?
  over_time.png    chart of over_time.csv
  detection.csv    for patients who develop dementia: share caught, and months from the first
                   dementia month to the first flag

Definitions (one row = one check-in; "positive" = gold says dementia):
  accuracy          share of all check-ins called correctly
  precision         of the check-ins the monitoring system flagged, share that were dementia
  recall            of the dementia check-ins, share the monitoring system flagged
  false alarm rate  of the non-dementia check-ins, share the monitoring system flagged
The stable scenario never has dementia, so recall and precision don't exist there (shown as n/a).

Confidence intervals: a patient's months are not independent (one patient is many rows), so the
bootstrap resamples PATIENTS, not rows. Differences from the baseline use the same resampled
patients for both versions (a paired comparison), which is fair because both saw the same patients.

  python3 -m cognitive_decline.evals.score data/evals/predictions/baseline_dev_none_vllm.csv data/evals/predictions/memory_dev_*_vllm.csv
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write image files without opening a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cognitive_decline.paths import EVALS, ROOT, SYNTH  # noqa: E402

OUT_DIR = EVALS / "scores"

METRICS = ["accuracy", "precision", "recall", "false_alarm_rate"]
# History bins: months since the patient's first check-in (month 0 = first check-in)
HISTORY_EDGES = [0, 6, 12, 24, 48, 96, np.inf]
HISTORY_LABELS = ["1-6", "7-12", "13-24", "25-48", "49-96", "97+"]
N_BOOT = 1000
SEED = 0

# Chart colors: validated categorical palette (blue, orange, aqua, yellow), fixed order by run
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]


# ---- Loading -----------------------------------------------------------------------------
def run_label(df: pd.DataFrame) -> str:
    """'baseline' or 'memory (perfect clinician)', from the run's own columns."""
    system, condition = df["system"].iloc[0], df["clinician_condition"].iloc[0]
    return "baseline" if system == "baseline" else f"memory ({condition} clinician)"


def load_runs(paths: list[str]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Read each run and attach gold labels and scenario. Returns ({label: rows}, gold)."""
    runs = {}
    for p in paths:
        df = pd.read_csv(p)
        label = run_label(df)
        if label in runs:
            sys.exit(f"two files are both '{label}': pass one file per system/clinician")
        runs[label] = df
    ids = set().union(*(set(df.patient_id) for df in runs.values()))
    gold = pd.concat(
        chunk[chunk.patient_id.isin(ids)]
        for f in sorted(SYNTH.glob("checkins_*.csv.gz"))
        for chunk in pd.read_csv(f, usecols=["patient_id", "month", "gold_dementia"], chunksize=200_000))
    scen = pd.read_csv(SYNTH / "patients.csv", usecols=["patient_id", "scenario"])
    gold = gold.merge(scen, on="patient_id")
    for label, df in runs.items():
        merged = df.merge(gold, on=["patient_id", "month"], how="left", validate="one_to_one")
        if merged.gold_dementia.isna().any():
            sys.exit(f"{label}: some rows have no gold label (wrong split or stale data?)")
        merged["y"] = merged.gold_dementia.astype(bool)
        merged["f"] = merged.flag.astype(bool)
        merged["history"] = pd.cut(merged.month + 1, HISTORY_EDGES, labels=HISTORY_LABELS)
        runs[label] = merged
    return runs, gold


# ---- Metrics -----------------------------------------------------------------------------
def patient_counts(df: pd.DataFrame, patients: np.ndarray) -> np.ndarray:
    """(n_patients x 4) array of TP, FP, FN, TN counts, rows in the order of `patients`."""
    c = pd.DataFrame({"tp": df.y & df.f, "fp": ~df.y & df.f, "fn": df.y & ~df.f, "tn": ~df.y & ~df.f,
                      "patient_id": df.patient_id}).groupby("patient_id").sum()
    return c.reindex(patients, fill_value=0).to_numpy(dtype=float)


def from_counts(c: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics from summed counts. c has TP, FP, FN, TN on its last axis; 0/0 gives NaN.

    With no dementia months at all (e.g. the stable scenario), precision is NaN too: every flag is
    then wrong by definition, so precision would just say "0" and measure nothing.
    """
    tp, fp, fn, tn = (c[..., i] for i in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"accuracy": (tp + tn) / (tp + fp + fn + tn),
                "precision": np.where(tp + fn > 0, tp / (tp + fp), np.nan),
                "recall": tp / (tp + fn),
                "false_alarm_rate": fp / (fp + tn)}


def compare(runs: dict[str, pd.DataFrame], rng: np.random.Generator) -> pd.DataFrame:
    """Metrics with 95% CIs for each run on one group of rows, plus differences from baseline.

    Every run is scored on the same bootstrap resamples of patients (paired comparison).
    """
    patients = np.array(sorted(set().union(*(set(df.patient_id) for df in runs.values()))))
    n = len(patients)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)  # (N_BOOT x n): times each patient is drawn
    point, boot = {}, {}
    for label, df in runs.items():
        counts = patient_counts(df, patients)
        point[label], boot[label] = from_counts(counts.sum(0)), from_counts(weights @ counts)

    rows = []
    for label, df in runs.items():
        for m in METRICS:
            row = {"run": label, "metric": m, "value": float(point[label][m]), "checkins": len(df),
                   "patients": df.patient_id.nunique(),
                   "ci_low": np.nanpercentile(boot[label][m], 2.5) if np.isfinite(point[label][m]) else np.nan,
                   "ci_high": np.nanpercentile(boot[label][m], 97.5) if np.isfinite(point[label][m]) else np.nan}
            if "baseline" in runs and label != "baseline" and np.isfinite(point[label][m]):
                diff = boot[label][m] - boot["baseline"][m]
                row.update(diff_vs_baseline=point[label][m] - point["baseline"][m],
                           diff_ci_low=np.nanpercentile(diff, 2.5), diff_ci_high=np.nanpercentile(diff, 97.5))
            rows.append(row)
    return pd.DataFrame(rows)


def by_group(runs: dict[str, pd.DataFrame], extra_keys: list[str], rng) -> pd.DataFrame:
    """compare() for ALL and for each scenario (and each value of extra_keys, e.g. history bin)."""
    first = next(iter(runs.values()))
    groups = [("ALL", None)] + [(s, s) for s in sorted(first.scenario.unique())]
    keys = [()] if not extra_keys else sorted(first.groupby(extra_keys, observed=True).groups)
    parts = []
    for name, scen in groups:
        for key in keys:
            key = key if isinstance(key, tuple) else (key,)
            sub = {}
            for label, df in runs.items():
                mask = np.ones(len(df), dtype=bool) if scen is None else (df.scenario == scen).to_numpy()
                for col, val in zip(extra_keys, key):
                    mask &= (df[col] == val).to_numpy()
                sub[label] = df[mask]
            if all(len(d) for d in sub.values()):
                part = compare(sub, rng).assign(group=name, **dict(zip(extra_keys, key)))
                parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    return out[["group", *extra_keys] + [c for c in out.columns if c not in ("group", *extra_keys)]]


def detection(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For patients whose gold label ever says dementia: was it caught, and how many months late?

    onset = first dementia month; caught = flagged at or after onset; delay = months from onset
    to that first flag (0 = flagged in the onset month itself).
    """
    rows = []
    for label, df in runs.items():
        per = []
        for pid, g in df.sort_values("month").groupby("patient_id"):
            if not g.y.any():
                continue
            onset = g.month[g.y].iloc[0]
            later_flags = g.month[(g.month >= onset) & g.f]
            per.append({"scenario": g.scenario.iloc[0], "caught": len(later_flags) > 0,
                        "delay": later_flags.iloc[0] - onset if len(later_flags) else np.nan})
        per = pd.DataFrame(per)
        for name, g in [("ALL", per)] + list(per.groupby("scenario")):
            rows.append({"group": name, "run": label, "patients_with_dementia": len(g),
                         "share_caught": g.caught.mean(), "median_delay_months": g.delay.median(),
                         "mean_delay_months": g.delay.mean()})
    return pd.DataFrame(rows)


# ---- Output ------------------------------------------------------------------------------
def fmt(row) -> str:
    """'0.912 [0.90, 0.93]' or 'n/a'."""
    if not np.isfinite(row.value):
        return "n/a"
    return f"{row.value:.3f} [{row.ci_low:.2f}, {row.ci_high:.2f}]"


def plot_over_time(over: pd.DataFrame, labels: list[str], path: Path) -> None:
    """Small multiples: one row per metric, one column per group; x = months of history."""
    groups = list(dict.fromkeys(over.group))
    metrics = ["accuracy", "recall", "false_alarm_rate"]
    fig, axes = plt.subplots(len(metrics), len(groups), figsize=(3.2 * len(groups), 2.6 * len(metrics)),
                             sharex=True, sharey="row", squeeze=False)
    x = np.arange(len(HISTORY_LABELS))
    for i, m in enumerate(metrics):
        for j, g in enumerate(groups):
            ax = axes[i][j]
            for k, label in enumerate(labels):
                d = (over[(over.group == g) & (over.metric == m) & (over.run == label)]
                     .set_index("history").reindex(HISTORY_LABELS))
                ax.plot(x, d.value, color=COLORS[k % len(COLORS)], marker=MARKERS[k % len(MARKERS)],
                        markersize=6, markeredgecolor="white", markeredgewidth=1.5, linewidth=2,
                        label=label, solid_capstyle="round")
            if over[(over.group == g) & (over.metric == m)].value.isna().all():
                ax.text(0.5, 0.5, "n/a (never dementia)", transform=ax.transAxes, ha="center",
                        color="#666666", fontsize=9)
            ax.grid(axis="y", color="#e6e6e6", linewidth=1)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color("#cccccc")
            ax.tick_params(colors="#666666", labelsize=8)
            if i == 0:
                ax.set_title(g, fontsize=10, color="#191919")
            if j == 0:
                ax.set_ylabel(m.replace("_", " "), fontsize=9, color="#191919")
            if i == len(metrics) - 1:
                ax.set_xticks(x, HISTORY_LABELS)
                ax.set_xlabel("months of history", fontsize=8, color="#666666")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", nargs="+", help="prediction CSVs from run.py, all from the same split")
    p.add_argument("--name", default=None, help="output folder name (default: the split, from the file names)")
    a = p.parse_args()

    runs, _ = load_runs(a.predictions)
    # baseline first, then memory runs in a fixed order, so colors follow the run, not file order
    labels = sorted(runs, key=lambda s: (s != "baseline", s))
    runs = {k: runs[k] for k in labels}
    name = a.name or Path(a.predictions[0]).stem.split("_")[1]
    out_dir = OUT_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    metrics = by_group(runs, [], rng)
    over = by_group(runs, ["history"], rng)
    det = detection(runs)
    calls = pd.DataFrame([{"run": k, "checkins": len(d), "patients": d.patient_id.nunique(),
                           "llm_call_rate": d.llm_called.mean(), "parse_error_rate": d.parse_error.mean(),
                           "clinician_reviews": (d.clinician_feedback.fillna("") != "").sum()}
                          for k, d in runs.items()])

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    over.to_csv(out_dir / "over_time.csv", index=False)
    det.to_csv(out_dir / "detection.csv", index=False)
    plot_over_time(over, labels, out_dir / "over_time.png")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(calls.to_string(index=False), "\n")
    table = metrics.assign(cell=metrics.apply(fmt, axis=1)).pivot_table(
        index=["group", "run"], columns="metric", values="cell", aggfunc="first")[METRICS]
    print("Metrics, 95% CI [low, high]:")
    print(table.to_string(), "\n")
    diffs = metrics.dropna(subset=["diff_vs_baseline"]) if "diff_vs_baseline" in metrics else pd.DataFrame()
    if len(diffs):
        diffs = diffs.assign(cell=diffs.apply(lambda r: f"{r.diff_vs_baseline:+.3f} [{r.diff_ci_low:+.2f}, {r.diff_ci_high:+.2f}]", axis=1))
        print("Memory minus baseline, 95% CI (CI not crossing 0 = a real difference):")
        print(diffs.pivot_table(index=["group", "run"], columns="metric", values="cell", aggfunc="first")
              .reindex(columns=METRICS).fillna("n/a").to_string(), "\n")
    print("Detection of dementia (patients who develop it):")
    print(det.round(3).to_string(index=False))
    print(f"\nwrote {out_dir.relative_to(ROOT)}/: metrics.csv, over_time.csv, over_time.png, detection.csv")


if __name__ == "__main__":
    main()
