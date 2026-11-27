"""Freeze the dev and test patients (run once, then commit the output files).

Why a split at all: the LLM is never trained, but the monitoring system has settings we tune by
looking at results (prompt wording, memory windows). Patients we look at while
tuning must not count in the final results, or the results flatter the system. So:

  dev  (20 patients): a practice run to catch problems before the real run. Not reported.
  test (80 patients): the run whose results are reported.

Split is BY PATIENT (all of a patient's months go to one side), never by month: if a patient's
early months were in dev and late months in test, patient memory would already "know" them.

Both sets follow the real-life scenario mix. The pool keeps every eligible HRS person, so its mix
is the real HRS mix (about 68% stable, 13% slow, 10% rapid, 9% recovery). Each set is picked at
random within each scenario, with counts that match that mix as closely as whole patients allow.
The rest of the pool is not used.

Writes:
  data/splits/dev_ids.csv   one column: patient_id
  data/splits/test_ids.csv  one column: patient_id

Run from the repo root:  python3 -m cognitive_decline.evals.make_splits
Single source of truth: every other module reads these files instead of picking patients itself.
"""

import numpy as np
import pandas as pd

from cognitive_decline.evals.score import SCENARIOS
from cognitive_decline.paths import SPLITS, SYNTH

SIZES = {"dev": 20, "test": 80}
SEED = 20261126  # fixed so re-running gives the same split


def stratified_counts(sizes: pd.Series, total: int) -> pd.Series:
    """How many patients to take from each group so the counts add up to exactly `total`.

    Uses the "largest remainder" method: give each group the whole-number part of its fair share,
    then hand the leftover slots to the groups with the biggest fractional parts.
    """
    exact = sizes / sizes.sum() * total
    counts = np.floor(exact).astype(int)
    leftover = total - counts.sum()
    order = (exact - counts).sort_values(ascending=False).index
    counts.loc[order[:leftover]] += 1
    return counts


def main():
    patients = pd.read_csv(SYNTH / "patients.csv")
    rng = np.random.default_rng(SEED)
    counts = {name: stratified_counts(patients.groupby("scenario").size(), size) for name, size in SIZES.items()}

    picked = {name: [] for name in SIZES}
    for scenario, pool in patients.groupby("scenario"):
        # One random order per scenario, cut into dev then test, so no patient is in both
        ids = rng.permutation(pool.patient_id.to_numpy())
        start = 0
        for name in SIZES:
            n = counts[name][scenario]
            picked[name].extend(ids[start:start + n])
            start += n

    SPLITS.mkdir(parents=True, exist_ok=True)
    for name, ids in picked.items():
        pd.DataFrame({"patient_id": sorted(ids)}).to_csv(SPLITS / f"{name}_ids.csv", index=False)

    assert not set(picked["dev"]) & set(picked["test"])
    print(pd.DataFrame(counts).T[SCENARIOS])


if __name__ == "__main__":
    main()
