"""Step 2: assign each HRS person to one scenario from their real Modified Hurd history, then sample.

Reads data/processed/patient_waves.csv. Writes data/processed/selected_patients.csv.

Who is eligible: 3+ waves with a real Hurd label, never a proxy interview (our patients
take the quiz themselves).

Scenario rules, checked in this order so nobody lands in two scenarios:
  1. recovery : Hurd says "yes" at some wave and "no" at a later wave
  2. rapid    : goes "no" -> "yes" with a jump in Hurd probability of >= RAPID_JUMP in one wave
  3. slow     : ends "yes"; probability rises >= SLOW_RISE overall, mostly upward
                (>= SLOW_UP_FRAC of wave-to-wave steps go up), no single jump >= RAPID_JUMP
  4. stable   : "no" at every wave and probability always < STABLE_MAX_P
  Anyone matching none of these is not used.

History length (number of real waves): short 3-4, medium 5-7, long 8+.
Every eligible person is kept. Two flags mark subsets:
  balanced    : largest subset with the same number per scenario in each history length
  eval_subset : small balanced subset (EVAL_PER_SCENARIO per scenario) for LLM-based evals
Practice effect and "bad month" are not selected here; the generator adds them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "data/processed/patient_waves.csv"
OUT = ROOT / "data/processed/selected_patients.csv"

SEED = 290
EVAL_PER_SCENARIO = 60  # small balanced eval subset: 20 per history length

RAPID_JUMP = 0.30
SLOW_RISE = 0.10
SLOW_UP_FRAC = 0.6
STABLE_MAX_P = 0.10


def history_length(n):
    return "short" if n <= 4 else "medium" if n <= 7 else "long"


def scenario(p, dem):
    dp = np.diff(p)
    if (dem[:-1] > dem[1:]).any():
        return "recovery"
    converts = np.diff(dem) == 1
    if (converts & (dp >= RAPID_JUMP)).any():
        return "rapid"
    if dem[-1] == 1 and p[-1] - p[0] >= SLOW_RISE and (dp > 0).mean() >= SLOW_UP_FRAC and dp.max() < RAPID_JUMP:
        return "slow"
    if dem.max() == 0 and p.max() < STABLE_MAX_P:
        return "stable"
    return None


def main():
    df = pd.read_csv(IN, dtype={"hhid": str, "pn": str})
    lab = df[df["hurd_p"].notna()].sort_values(["hhid", "pn", "year"])

    rows = []
    for (hhid, pn), x in lab.groupby(["hhid", "pn"], sort=False):
        if len(x) < 3 or (x["proxy"] != 0).any():
            continue
        s = scenario(x["hurd_p"].to_numpy(), x["hurd_dem"].to_numpy())
        if s:
            rows.append(dict(hhid=hhid, pn=pn, scenario=s, n_waves=len(x),
                             history=history_length(len(x)),
                             first_year=int(x["year"].iloc[0]), last_year=int(x["year"].iloc[-1])))
    pool = pd.DataFrame(rows)
    print("eligible people per scenario x history length:")
    print(pool.pivot_table(index="scenario", columns="history", values="pn", aggfunc="count"), "\n")

    # Keep every eligible person, in a random order within each scenario x history group.
    # balanced = the largest subset with the same count per scenario in each history group.
    # eval_subset = a small balanced subset (EVAL_PER_SCENARIO per scenario) for LLM evals.
    rng = np.random.default_rng(SEED)
    pool = pool.sort_values(["scenario", "history", "hhid", "pn"]).reset_index(drop=True)
    pool["rank"] = 0
    for _, idx in pool.groupby(["scenario", "history"]).groups.items():
        pool.loc[idx, "rank"] = rng.permutation(len(idx))
    bin_max = pool.groupby(["scenario", "history"]).size().groupby("history").min()
    pool["balanced"] = pool["rank"] < pool["history"].map(bin_max)
    pool["eval_subset"] = pool["rank"] < EVAL_PER_SCENARIO // 3
    sel = pool.sort_values(["scenario", "history", "rank"]).drop(columns="rank").reset_index(drop=True)
    sel.insert(0, "patient_id", [f"P{i:05d}" for i in range(len(sel))])

    assert not sel.duplicated(["hhid", "pn"]).any()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(sel)} patients "
          f"({sel['balanced'].sum()} balanced, {sel['eval_subset'].sum()} in eval subset)")
    for col in ["balanced", "eval_subset"]:
        print(f"\n{col}:")
        print(sel[sel[col]].pivot_table(index="scenario", columns="history", values="pn", aggfunc="count"))


if __name__ == "__main__":
    main()
