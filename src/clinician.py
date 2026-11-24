"""Simulated clinician feedback: confirm or dismiss a dementia flag, decided from the gold label.

No clinician feedback exists in public HRS data, so this stands in for it.
By default the clinician is always right (error_rate=0). Set error_rate > 0 to make the
clinician sometimes give the wrong answer, e.g. to test what bad feedback does to the system.
"""
import numpy as np


def clinician_feedback(flagged, gold_dementia, rng=None, error_rate=0.0):
    """Return "confirm" or "dismiss" for one flag.

    flagged:       did the system flag this check-in (True/False)
    gold_dementia: gold label for this check-in (1 = dementia, 0 = not)
    Right answer: confirm a flag when gold says dementia, dismiss it when gold says not;
    for a check-in the system did NOT flag, "confirm" means "agree, no flag needed".
    """
    correct = "confirm" if bool(flagged) == bool(gold_dementia) else "dismiss"
    if error_rate > 0:
        rng = rng or np.random.default_rng()
        if rng.random() < error_rate:
            return "dismiss" if correct == "confirm" else "confirm"
    return correct
