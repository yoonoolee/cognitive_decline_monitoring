"""Freeze the dev / test split of patients (run once, then commit the output files).

Why a split at all: the LLM is never trained, but the monitoring system has settings we tune by
looking at
results (prompt wording, gate thresholds, memory windows). Patients we look at while tuning must
not count in the final results, or the results flatter the monitoring system. So:

  dev  (~200 patients): used while building and tuning the system. Left out of final results.
  test (everyone else): never looked at until settings are frozen. Final results come from here.

Split is BY PATIENT (all of a patient's months go to one side), never by month: if a patient's
early months were in dev and late months in test, patient memory would already "know" them.

The dev sample is stratified by scenario x history length, proportional to the full pool. The pool
keeps every eligible HRS person, so the proportions match the real HRS mix (mostly stable).

Writes:
  data/splits/dev_ids.csv   one column: patient_id
  data/splits/test_ids.csv  one column: patient_id

Run from the repo root:  python3 -m cognitive_decline.evals.make_splits
Single source of truth: every other script reads these files instead of picking patients itself.
"""

import numpy as np
import pandas as pd

from cognitive_decline.paths import ROOT

PATIENTS = ROOT / "data" / "synthetic" / "patients.csv"
OUT_DIR = ROOT / "data" / "splits"

DEV_SIZE = 200
SEED = 20261124  # fixed so re-running gives the same split


def stratified_counts(sizes: pd.Series, total: int) -> pd.Series:
    """How many dev patients to take from each stratum so the counts add up to exactly `total`.

    Uses the "largest remainder" method: give each stratum the whole-number part of its fair share,
    then hand the leftover slots to the strata with the biggest fractional parts.
    """
    exact = sizes / sizes.sum() * total
    counts = np.floor(exact).astype(int)
    leftover = total - counts.sum()
    # Strata with the biggest fractional remainders get one extra patient each
    order = (exact - counts).sort_values(ascending=False).index
    counts.loc[order[:leftover]] += 1
    return counts


def main():
    patients = pd.read_csv(PATIENTS)
    rng = np.random.default_rng(SEED)

    sizes = patients.groupby(["scenario", "history"]).size()
    counts = stratified_counts(sizes, DEV_SIZE)

    dev_ids = []
    for (scenario, history), n_take in counts.items():
        pool = patients[(patients.scenario == scenario) & (patients.history == history)]
        picked = rng.choice(pool.patient_id.to_numpy(), size=n_take, replace=False)
        dev_ids.extend(sorted(picked))

    dev = pd.DataFrame({"patient_id": sorted(dev_ids)})
    test = pd.DataFrame({"patient_id": sorted(set(patients.patient_id) - set(dev_ids))})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev.to_csv(OUT_DIR / "dev_ids.csv", index=False)
    test.to_csv(OUT_DIR / "test_ids.csv", index=False)

    # Sanity checks: no overlap, nobody lost
    assert not set(dev.patient_id) & set(test.patient_id)
    assert len(dev) + len(test) == len(patients)

    print(f"dev: {len(dev)} patients, test: {len(test)} patients")
    print(patients[patients.patient_id.isin(dev.patient_id)]
          .groupby(["scenario", "history"]).size().unstack())


if __name__ == "__main__":
    main()
