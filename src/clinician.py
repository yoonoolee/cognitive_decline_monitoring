"""Simulated clinician feedback: confirm or dismiss the system's call, decided from the gold label.

No clinician feedback exists in public HRS data, so this stands in for it. Three conditions:

  "perfect" : always agrees with the gold label.
  "noisy"   : like perfect, but gives the wrong answer at random `error_rate` of the time.
  "biased"  : misses early decline. When the gold label says dementia but the probability is
              less than `margin` above the patient's cutoff, the clinician treats it as "no
              dementia" ("probably just normal aging"). Every other case is answered correctly.
              Deterministic: the same case always gets the same answer.

Answers: "confirm" means the clinician agrees with the system's call (flag or no flag);
"dismiss" means they disagree.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hurd import CUTOFFS  # noqa: E402

CONDITIONS = ("perfect", "noisy", "biased")


def clinician_believes_dementia(gold_dementia, gold_p, raceeth, condition="perfect", margin=0.10):
    """What the clinician thinks is true (before any random noise)."""
    if condition == "biased" and gold_dementia and gold_p - CUTOFFS[raceeth] < margin:
        return False  # borderline dementia: dismissed as normal aging
    return bool(gold_dementia)


def clinician_feedback(flagged, gold_dementia, gold_p=None, raceeth=None, condition="perfect",
                       error_rate=0.10, margin=0.10, rng=None):
    """Return "confirm" or "dismiss" for one check-in.

    flagged:       did the system flag dementia this check-in (True/False)
    gold_dementia: gold label (1 = dementia, 0 = not)
    gold_p:        gold dementia probability (needed for "biased")
    raceeth:       patient's race/ethnicity group from patients.csv, which sets the cutoff ("biased")
    condition:     "perfect", "noisy" or "biased"
    error_rate:    chance of a random wrong answer ("noisy" only)
    margin:        how far above the cutoff still counts as borderline ("biased" only)
    """
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if condition == "biased" and (gold_p is None or raceeth is None):
        raise ValueError("the biased clinician needs gold_p and raceeth")
    believes = clinician_believes_dementia(gold_dementia, gold_p, raceeth, condition, margin)
    answer = "confirm" if bool(flagged) == believes else "dismiss"
    if condition == "noisy":
        rng = rng or np.random.default_rng()
        if rng.random() < error_rate:
            answer = "dismiss" if answer == "confirm" else "confirm"
    return answer


def matched_error_rate(gold_dementia, gold_p, raceeth, margin=0.10):
    """Error rate for the noisy clinician that matches the biased clinician's total mistakes.

    The biased clinician is wrong on every borderline dementia check-in, whatever the system does,
    so its error rate is simply the share of check-ins that are borderline dementia.
    Pass whole columns (e.g. the check-ins you'll evaluate on, merged with patients.csv).
    """
    gold_dementia = np.asarray(gold_dementia, dtype=bool)
    cut = np.array([CUTOFFS[r] for r in np.asarray(raceeth)])
    borderline = gold_dementia & (np.asarray(gold_p, dtype=float) - cut < margin)
    return float(borderline.mean())
