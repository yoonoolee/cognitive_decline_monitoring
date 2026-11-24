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


def every_two_years(c):
    """Realism check: take one synthetic check-in every 24 months (starting at month 12, so it
    lands between real interviews) and compare to the same patients' real HRS interviews:
    score levels, 2-year changes, and the share labeled dementia."""
    sel = pd.read_csv(ROOT / "data/processed/selected_patients.csv", dtype={"hhid": str, "pn": str})
    waves = pd.read_csv(ROOT / "data/processed/patient_waves.csv", dtype={"hhid": str, "pn": str})
    real = waves.merge(sel[["patient_id", "hhid", "pn", "first_year", "last_year", "scenario"]], on=["hhid", "pn"])
    real = real[real["year"].between(real["first_year"], real["last_year"]) & real["hurd_p"].notna()]
    real = real.assign(
        iword=real["imrc"], dword=real["dlrc"], ser7=real["ser7"],
        date=real[["mo", "dy", "yr", "dw"]].sum(axis=1, min_count=4), dem=real["hurd_dem"],
    ).sort_values(["patient_id", "year"])

    syn = c[(c["month"] - 12) % 24 == 0].sort_values(["patient_id", "month"])
    syn = syn.assign(
        iword=syn["score_iword"], dword=syn["score_dword"], ser7=syn["score_ser7"],
        date=syn[["score_mo", "score_dy", "score_yr", "score_dw"]].sum(axis=1), dem=syn["gold_dementia"],
    )

    cols = ["iword", "dword", "ser7", "date"]
    rows = []
    for name, d in [("real HRS", real), ("synthetic", syn)]:
        ch = d.groupby("patient_id")[cols].diff()
        r = {"data": name, "n": len(d)}
        for k in cols:
            r[f"{k} mean"] = d[k].mean()
            r[f"{k} sd"] = d[k].std()
            r[f"{k} 2yr-change sd"] = ch[k].std()
        r["% dementia"] = 100 * d["dem"].mean()
        rows.append(r)
    t = pd.DataFrame(rows).set_index("data").T.round(2)
    print("   every-2-years comparison, same patients (synthetic sampled between real interviews):")
    print(t.to_string(), "\n")
    print("   % labeled dementia by scenario (real interviews vs synthetic every 2 years):")
    print(pd.DataFrame({"real HRS": real.groupby("scenario")["dem"].mean() * 100,
                        "synthetic": syn.groupby("scenario")["dem"].mean() * 100}).round(1).to_string(), "\n")


def main():
    # Skip the big answer columns to keep memory low
    skip = {"answers", "answer_key"}
    c = pd.concat(pd.read_csv(f, usecols=lambda col: col not in skip) for f in sorted(SYN.glob("checkins_*.csv.gz")))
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

    every_two_years(c)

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
