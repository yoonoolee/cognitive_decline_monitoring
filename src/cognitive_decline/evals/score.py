"""Eval step 2: score prediction files against the gold labels: memory version vs. baseline version.

Give it the prediction CSVs of one split (made by run.py). It joins the gold label and scenario
(never seen by the monitoring system) on patient_id + month and writes to data/evals/scores/<split>/:

  metrics.csv      per scenario and ALL: accuracy, precision, recall, false alarm rate, each with a
                   95% confidence interval, and each memory run's difference from the baseline
  over_time.csv    the same metrics for each year since each patient's first check-in (year 1 =
                   months 0-11): does the system get more accurate as it learns the patient?
  over_time.png    chart of over_time.csv
  detection.csv    for patients who develop dementia: share caught, and months from the first
                   dementia month to the first flag (caught patients only, and a minimum that also
                   counts patients who were never caught)

Definitions (one row = one check-in; "positive" = gold says dementia):
  accuracy          share of all check-ins called correctly
  precision         of the check-ins the monitoring system flagged, share that were dementia
  recall            of the dementia check-ins, share the monitoring system flagged
  false alarm rate  of the non-dementia check-ins, share the monitoring system flagged
The stable scenario never has dementia, so recall and precision don't exist there (shown as n/a).

Confidence intervals: a patient's months are not independent (one patient is many rows), so the
bootstrap resamples PATIENTS, not rows. Differences from the baseline use the same resampled
patients for both versions (a paired comparison), which is fair because both saw the same patients.

  python3 -m cognitive_decline.evals.score data/evals/predictions/baseline_dev_none_claude.csv data/evals/predictions/memory_dev_*_claude.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from cognitive_decline.evals.clinician import CONDITIONS
from cognitive_decline.paths import EVALS, ROOT, SYNTH

OUT_DIR = EVALS / "scores"

METRICS = ["accuracy", "precision", "recall", "false_alarm_rate"]
# Reporting order everywhere: no decline, then slow, rapid, and decline-then-recovery
SCENARIOS = ["stable", "slow", "rapid", "recovery"]
# Run order everywhere: baseline, then the clinician types from best to worst
RUN_ORDER = ["baseline", *(f"memory ({c} clinician)" for c in CONDITIONS)]
N_BOOT = 1000
# Over time: years shown only while at least this many patients are still being followed
MIN_PATIENTS_PER_YEAR = 5
SEED = 0

# Chart colors: validated categorical palette (blue, orange, aqua, yellow), fixed order by run
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


# ---- Loading -----------------------------------------------------------------------------
def run_label(df: pd.DataFrame) -> str:
    """'baseline' or 'memory (perfect clinician)', from the run's own columns."""
    system, condition = df["system"].iloc[0], df["clinician_condition"].iloc[0]
    return "baseline" if system == "baseline" else f"memory ({condition} clinician)"


def load_runs(paths) -> dict[str, pd.DataFrame]:
    """Read each run's predictions and attach the gold label and scenario. Returns {label: rows}, baseline first, then memory runs in a
    fixed order, so each run keeps its color in every chart."""
    runs = {}
    for p in paths:
        df = pd.read_csv(p)
        label = run_label(df)
        if label in runs:
            raise ValueError(f"two files are both '{label}': pass one file per system/clinician")
        runs[label] = df
    ids = set().union(*(set(df.patient_id) for df in runs.values()))
    gold = pd.concat(
        chunk[chunk.patient_id.isin(ids)]
        for f in sorted(SYNTH.glob("checkins_*.csv.gz"))
        for chunk in pd.read_csv(f, usecols=["patient_id", "month", "gold_p", "gold_dementia"], chunksize=200_000))
    patients = pd.read_csv(SYNTH / "patients.csv", usecols=["patient_id", "scenario"])
    gold = gold.merge(patients, on="patient_id")
    for label, df in runs.items():
        merged = df.merge(gold, on=["patient_id", "month"], how="left", validate="one_to_one")
        if merged.gold_dementia.isna().any():
            raise ValueError(f"{label}: some rows have no gold label (wrong split or stale data?)")
        merged["y"] = merged.gold_dementia.astype(bool)
        merged["f"] = merged.flag.astype(bool)
        runs[label] = merged
    return {k: runs[k] for k in sorted(runs, key=RUN_ORDER.index)}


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


def by_scenario(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """(scenario, rows) pairs in SCENARIOS order, skipping scenarios with no rows."""
    return [(s, df[df.scenario == s]) for s in SCENARIOS if (df.scenario == s).any()]


def by_group(runs: dict[str, pd.DataFrame], rng) -> pd.DataFrame:
    """compare() for ALL and for each scenario."""
    first = next(iter(runs.values()))
    parts = []
    for name in ["ALL", *(s for s in SCENARIOS if s in set(first.scenario))]:
        sub = {label: df if name == "ALL" else df[df.scenario == name] for label, df in runs.items()}
        parts.append(compare(sub, rng).assign(group=name))
    out = pd.concat(parts, ignore_index=True)
    return out[["group"] + [c for c in out.columns if c != "group"]]


def over_time(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Each metric for each year since each patient's first check-in (year 1 = months 0-11), for
    ALL and each scenario: one value per run, group and year, pooling every answer in that year.

    A single month has too few dementia months to measure recall (often 0-2), so months are pooled
    by year. Years are shown only while at least MIN_PATIENTS_PER_YEAR patients are still followed,
    so the end of the chart doesn't swing on one or two long-history patients.
    """
    first = next(iter(runs.values()))
    followed = first.assign(year=first.month // 12 + 1).groupby("year").patient_id.nunique()
    last_year = followed[followed >= MIN_PATIENTS_PER_YEAR].index.max()
    rows = []
    for label, df in runs.items():
        df = df.assign(year=df.month // 12 + 1)
        df = df[df.year <= last_year]
        for name, g in [("ALL", df), *by_scenario(df)]:
            c = pd.DataFrame({"tp": g.y & g.f, "fp": ~g.y & g.f, "fn": g.y & ~g.f, "tn": ~g.y & ~g.f,
                              "year": g.year}).groupby("year").sum()
            values = from_counts(c.to_numpy(dtype=float))
            for m in METRICS:
                rows.append(pd.DataFrame({"group": name, "run": label, "year": c.index, "metric": m,
                                          "value": values[m],
                                          "patients": g.groupby("year").patient_id.nunique().to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def detection(runs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For patients whose gold label ever says dementia: was it caught, and how many months late?

    onset = first dementia month; caught = flagged at or after onset; delay = months from onset
    to that first flag (0 = flagged in the onset month itself).

    Two delay averages:
      mean_delay_months                  caught patients only. A patient who is never caught has
                                         no first flag, so they drop out. This flatters a run that
                                         misses the hard cases (fewer, easier patients averaged).
      mean_delay_incl_missed_months      every dementia patient. A never-caught patient counts as
                                         the months they were followed from onset with no flag
                                         (last month - onset + 1). Their real delay is at least
                                         that long, so this mean is a minimum ("at least X months").
    """
    rows = []
    for label, df in runs.items():
        per = []
        for _, g in df.sort_values("month").groupby("patient_id"):
            if not g.y.any():
                continue
            onset = g.month[g.y].iloc[0]
            later_flags = g.month[(g.month >= onset) & g.f]
            caught = len(later_flags) > 0
            delay = later_flags.iloc[0] - onset if caught else np.nan
            # Never caught: the earliest the first flag could still come is the month after the
            # last check-in, so the delay is at least (last month + 1) - onset. A lower bound,
            # because the patient was followed no longer than that.
            delay_min = delay if caught else g.month.max() + 1 - onset
            per.append({"scenario": g.scenario.iloc[0], "caught": caught,
                        "delay": delay, "delay_min": delay_min})
        per = pd.DataFrame(per)
        for name, g in [("ALL", per), *by_scenario(per)]:
            rows.append({"group": name, "run": label, "patients_with_dementia": len(g),
                         "share_caught": g.caught.mean(), "median_delay_months": g.delay.median(),
                         "mean_delay_months": g.delay.mean(),
                         "mean_delay_incl_missed_months": g.delay_min.mean()})
    return pd.DataFrame(rows)


# ---- Output ------------------------------------------------------------------------------
def fmt(row, ci: bool = True) -> str:
    """'0.912 [0.90, 0.93]', or '0.912' without the CI, or 'n/a'."""
    if not np.isfinite(row.value):
        return "n/a"
    return f"{row.value:.3f} [{row.ci_low:.2f}, {row.ci_high:.2f}]" if ci else f"{row.value:.3f}"


def metrics_table(metrics: pd.DataFrame, ci: bool = True) -> pd.DataFrame:
    """by_group() output as one row per group and run: 'value [95% CI]' per metric (ci=False: value only)."""
    return (metrics.assign(cell=metrics.apply(fmt, axis=1, ci=ci))
            .pivot_table(index=["group", "run"], columns="metric", values="cell", aggfunc="first", sort=False)
            .reindex(columns=METRICS).rename_axis(columns=None))


def diff_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """Each memory run minus the baseline, with a 95% CI. A CI that doesn't cross 0 is a real
    difference."""
    if "diff_vs_baseline" not in metrics:
        return pd.DataFrame()
    d = metrics.dropna(subset=["diff_vs_baseline"])
    d = d.assign(cell=[f"{r.diff_vs_baseline:+.3f} [{r.diff_ci_low:+.2f}, {r.diff_ci_high:+.2f}]"
                       for r in d.itertuples()])
    return (d.pivot_table(index=["group", "run"], columns="metric", values="cell", aggfunc="first", sort=False)
            .reindex(columns=METRICS).fillna("n/a").rename_axis(columns=None))


def _style(ax) -> None:
    """Recessive grid and axes, so the data is the loudest thing on the chart."""
    ax.grid(axis="y", color="#e6e6e6", linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors="#666666", labelsize=8)


def plot_over_time(over: pd.DataFrame, labels: list[str]) -> Figure:
    """Small multiples: one row per metric, one column per group; x = year, one line per run."""
    groups = list(dict.fromkeys(over.group))
    metrics = ["accuracy", "recall", "false_alarm_rate"]
    fig = Figure(figsize=(3.2 * len(groups), 2.6 * len(metrics)))
    axes = fig.subplots(len(metrics), len(groups), sharex=True, sharey="row", squeeze=False)
    for i, m in enumerate(metrics):
        for j, g in enumerate(groups):
            ax = axes[i][j]
            for k, label in enumerate(labels):
                d = over[(over.group == g) & (over.metric == m) & (over.run == label)]
                ax.plot(d.year, d.value, color=COLORS[k % len(COLORS)], marker="o", markersize=4,
                        linewidth=1.5, label=label)
            if over[(over.group == g) & (over.metric == m)].value.isna().all():
                ax.text(0.5, 0.5, "n/a", transform=ax.transAxes, ha="center", color="#666666", fontsize=9)
            _style(ax)
            if i == 0:
                ax.set_title(g, fontsize=10, color="#191919")
            if j == 0:
                ax.set_ylabel(m.replace("_", " "), fontsize=9, color="#191919")
            if i == len(metrics) - 1:
                ax.set_xlabel("year since first check-in", fontsize=8, color="#666666")
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(labels), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", nargs="+", help="prediction CSVs from run.py, all from the same split")
    p.add_argument("--name", default=None, help="output folder name (default: the split, from the file names)")
    a = p.parse_args()

    runs = load_runs(a.predictions)
    labels = list(runs)
    name = a.name or Path(a.predictions[0]).stem.split("_")[1]
    out_dir = OUT_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    metrics = by_group(runs, rng)
    over = over_time(runs)
    det = detection(runs)

    metrics.to_csv(out_dir / "metrics.csv", index=False)
    over.to_csv(out_dir / "over_time.csv", index=False)
    det.to_csv(out_dir / "detection.csv", index=False)
    plot_over_time(over, labels).savefig(out_dir / "over_time.png", dpi=150, facecolor="white")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("Metrics, 95% CI [low, high]:")
    print(metrics_table(metrics).to_string(), "\n")
    diffs = diff_table(metrics)
    if len(diffs):
        print("Memory minus baseline, 95% CI (CI not crossing 0 = a real difference):")
        print(diffs.to_string(), "\n")
    print("Detection of dementia (patients who develop it):")
    print(det.round(3).to_string(index=False))
    print(f"\nwrote {out_dir.relative_to(ROOT)}/: metrics.csv, over_time.csv, over_time.png, detection.csv")


if __name__ == "__main__":
    main()
