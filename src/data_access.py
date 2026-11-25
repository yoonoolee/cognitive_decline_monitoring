"""The leakage boundary: the only place the harness reads synthetic data from disk.

Where this sits: bottom of the harness. Everything above it (memory, gate, prompts) only ever sees
what `load_split` hands it in `visible`. Answer columns go into a separate `answers` table that only
the simulated clinician and the metrics code read.

Leakage = answer information reaching the system before it makes its call. The defence here is an
ALLOWLIST: a column reaches the system only if it is named below. A new column added to the data
later is blocked by default, which is safer than a blocklist (a list of banned columns), where a
forgotten column slips through.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYNTH = ROOT / "data" / "synthetic"
SPLITS = ROOT / "data" / "splits"

# The 12 graded quiz items, with the highest possible score on each.
ITEM_MAX = {
    "iword": 10, "dword": 10,                 # immediate / delayed recall of 10 words
    "mo": 1, "dy": 1, "yr": 1, "dw": 1,       # date naming: month, day, year, weekday
    "ser7": 5, "bwc20": 2,                    # serial 7s, counting backwards from 20
    "scis": 1, "cact": 1, "pres": 1, "vp": 1, # naming: scissors, cactus, president, vice president
}
SCORE_COLS = [f"score_{item}" for item in ITEM_MAX]
TOTAL_MAX = sum(ITEM_MAX.values())  # 35

# ---- What the SYSTEM may see -------------------------------------------------------------
VISIBLE_CHECKIN_COLS = ["patient_id", "month", "date", "note"] + SCORE_COLS
VISIBLE_PATIENT_COLS = ["patient_id", "birth_year", "sex", "education"]

# ---- What only the clinician simulator and metrics may see ---------------------------------
ANSWER_CHECKIN_COLS = ["patient_id", "month", "gold_p", "gold_dementia"]
ANSWER_PATIENT_COLS = ["patient_id", "raceeth", "scenario"]  # raceeth sets the clinician's cutoff

# Columns that must NEVER appear in anything the system sees. Used by the leakage test.
FORBIDDEN = {"gold_p", "gold_dementia", "real_hurd_p", "bad_month", "is_real_wave",
             "scenario", "history", "balanced", "eval_subset", "n_real_waves", "n_months",
             "practice_strength", "raceeth", "answer_key"}


def load_split_ids(split: str) -> list[str]:
    """Patient IDs for "dev" or "test", from the frozen files made by scripts/data/make_splits.py."""
    path = SPLITS / f"{split}_ids.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python3 scripts/data/make_splits.py")
    return pd.read_csv(path).patient_id.tolist()


def load_split(split: str, limit: int | None = None, seed: int = 0):
    """Load one split, already divided into what the system may and may not see.

    split: "dev" or "test"
    limit: if given, keep only this many patients (random but repeatable), for cheap test runs
    seed:  which random patients `limit` keeps

    Returns (visible_checkins, visible_patients, answer_checkins, answer_patients), all DataFrames.
    """
    ids = load_split_ids(split)
    if limit is not None and limit < len(ids):
        ids = pd.Series(ids).sample(n=limit, random_state=seed).tolist()
    wanted = set(ids)

    # Read only the columns we use. Skipping the big JSON text columns keeps memory low.
    needed = set(VISIBLE_CHECKIN_COLS) | set(ANSWER_CHECKIN_COLS)
    frames = []
    for path in sorted(SYNTH.glob("checkins_*.csv.gz")):
        df = pd.read_csv(path, usecols=lambda c: c in needed)
        frames.append(df[df.patient_id.isin(wanted)])
    checkins = pd.concat(frames, ignore_index=True).sort_values(["patient_id", "month"])
    checkins["note"] = checkins["note"].fillna("")

    patients = pd.read_csv(SYNTH / "patients.csv")
    patients = patients[patients.patient_id.isin(wanted)]

    # The split happens HERE. Visible frames get exactly the allowlisted columns, nothing else.
    visible_checkins = checkins[VISIBLE_CHECKIN_COLS].reset_index(drop=True)
    visible_patients = patients[VISIBLE_PATIENT_COLS].reset_index(drop=True)
    answer_checkins = checkins[ANSWER_CHECKIN_COLS].reset_index(drop=True)
    answer_patients = patients[ANSWER_PATIENT_COLS].reset_index(drop=True)
    return visible_checkins, visible_patients, answer_checkins, answer_patients
