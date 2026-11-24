"""Step 5: sanity and realism checks on data/synthetic/. Prints a report and saves example plots.

  1. At real interviews, does the monthly gold label reproduce the real Modified Hurd label?
  2. How much of each scenario's time is labeled dementia?
  3. Realism: are synthetic check-ins at real interview months close to the real HRS scores,
     and is the month-to-month noise reasonable?
  4. Plots: observed recall + gold probability for 2 patients per scenario.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "data/synthetic"


def main():
    c = pd.read_csv(SYN / "checkins.csv")
    p = pd.read_csv(SYN / "patients.csv")
    c = c.merge(p[["patient_id", "scenario", "history"]], on="patient_id")

    real = c[c["is_real_wave"] & c["real_hurd_p"].notna()]
    d = (real["gold_p"] - real["real_hurd_p"]).abs()
    print("1. gold label at real interviews vs real HRS Hurd")
    print(f"   real-interview months: {len(real)}   |gold p - real p| < 0.001: {(d < 1e-3).mean():.1%}   "
          f"max diff: {d.max():.4f}\n")

    print("2. share of months labeled dementia, by scenario")
    print(c.groupby("scenario")["gold_dementia"].mean().round(3).to_string(), "\n")

    print("3. realism")
    print("   mean observed scores, all months, by scenario:")
    print(c.groupby("scenario")[["score_iword", "score_dword", "score_ser7"]].mean().round(2).to_string())
    diff = c.sort_values(["patient_id", "month"]).groupby("patient_id")["score_iword"].diff().abs()
    print(f"   mean month-to-month change in immediate recall: {diff.mean():.2f} words")
    print(f"   months with a 'bad month' dip: {c['bad_month'].mean():.1%};  months with a note: {(c['note'].fillna('') != '').mean():.1%}\n")

    fig, axes = plt.subplots(4, 2, figsize=(11, 11), sharex=False)
    for row, (scen, grp) in enumerate(c.groupby("scenario")):
        for col, pid in enumerate(grp["patient_id"].drop_duplicates().iloc[:2]):
            x = grp[grp["patient_id"] == pid]
            ax = axes[row, col]
            ax.plot(x["month"], x["score_iword"], lw=1, color="#888", label="observed immediate recall")
            ax.set_ylim(0, 10.5)
            ax2 = ax.twinx()
            ax2.plot(x["month"], x["gold_p"], lw=2, color="#c0392b", label="gold dementia probability")
            ax2.set_ylim(0, 1)
            w = x[x["is_real_wave"]]
            ax2.scatter(w["month"], w["real_hurd_p"], color="k", zorder=3, s=18, label="real HRS interview")
            ax.set_title(f"{scen} - {pid}", fontsize=10)
            if row == 0 and col == 0:
                ax.legend(loc="upper left", fontsize=7)
                ax2.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(SYN / "example_patients.png", dpi=110)
    print(f"4. saved data/synthetic/example_patients.png")


if __name__ == "__main__":
    main()
