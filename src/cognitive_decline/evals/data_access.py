"""The leakage boundary: the only place the evals read synthetic data from disk.

Where this sits: between the data and the monitoring system. Everything above it (memory, gate,
prompts) only ever sees what `load_split` hands it in `visible`. Answer columns go into a separate
`answers` table that only the simulated clinician and the scoring code read.

Leakage = answer information reaching the monitoring system before it makes its call. The defence
here is an ALLOWLIST: a column reaches the monitoring system only if it is named below. A new column
added to the data later is blocked by default, which is safer than a blocklist (a list of banned
columns), where a forgotten column slips through.

The monitoring system starts from each check-in's RAW answers (the words recalled, the numbers
said), scored here in code by its scorer (monitoring_system/quiz.py), the same path a check-in typed
into the UI will take. The pre-computed score columns in the data files are never read.
"""
import pandas as pd

from cognitive_decline.monitoring_system.quiz import SCORE_COLS, score_checkin
from cognitive_decline.paths import SPLITS, SYNTH

# ---- What the MONITORING SYSTEM may see -------------------------------------------------------------
# Read from disk: the raw check-in. score_* columns are then computed by `score_checkin`.
RAW_CHECKIN_COLS = ["patient_id", "month", "date", "note", "answers"]
VISIBLE_CHECKIN_COLS = ["patient_id", "month", "date", "note"] + SCORE_COLS
VISIBLE_PATIENT_COLS = ["patient_id", "birth_year", "sex", "education"]

# ---- What only the clinician simulator and metrics may see ---------------------------------
ANSWER_CHECKIN_COLS = ["patient_id", "month", "gold_p", "gold_dementia"]
ANSWER_PATIENT_COLS = ["patient_id", "raceeth", "scenario"]  # raceeth sets the clinician's cutoff

# Columns that must NEVER appear in anything the monitoring system sees. Used by the leakage test.
FORBIDDEN = {"gold_p", "gold_dementia", "real_hurd_p", "bad_month", "is_real_wave",
             "scenario", "history", "balanced", "eval_subset", "n_real_waves", "n_months",
             "practice_strength", "raceeth", "answer_key"}


def load_split_ids(split: str) -> list[str]:
    """Patient IDs for "dev" or "test", from the frozen files made by evals/make_splits.py."""
    path = SPLITS / f"{split}_ids.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python3 -m cognitive_decline.evals.make_splits")
    return pd.read_csv(path).patient_id.tolist()


def load_split(split: str, limit: int | None = None, seed: int = 0):
    """Load one split, already divided into what the monitoring system may and may not see.

    split: "dev" or "test"
    limit: if given, keep only this many patients (random but repeatable), for cheap test runs
    seed:  which random patients `limit` keeps

    Returns (visible_checkins, visible_patients, answer_checkins, answer_patients), all DataFrames.
    """
    ids = load_split_ids(split)
    if limit is not None and limit < len(ids):
        ids = pd.Series(ids).sample(n=limit, random_state=seed).tolist()
    wanted = set(ids)

    # Read only the columns we use, in chunks: the raw answers are long JSON text, and scoring
    # them chunk by chunk keeps memory low on the full test split.
    needed = set(RAW_CHECKIN_COLS) | set(ANSWER_CHECKIN_COLS)
    frames = []
    for path in sorted(SYNTH.glob("checkins_*.csv.gz")):
        for chunk in pd.read_csv(path, usecols=lambda c: c in needed, chunksize=100_000):
            chunk = chunk[chunk.patient_id.isin(wanted)]
            if chunk.empty:
                continue
            scores = pd.DataFrame([score_checkin(d, m, a) for d, m, a in
                                   zip(chunk["date"], chunk["month"], chunk["answers"])], index=chunk.index)
            frames.append(pd.concat([chunk.drop(columns="answers"), scores], axis=1))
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
