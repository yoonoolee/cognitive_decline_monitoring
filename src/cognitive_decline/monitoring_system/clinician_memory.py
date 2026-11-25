"""Clinician memory: lessons shared across ALL patients, learned from clinician confirm/dismiss.

Where this sits: next to patient memory, below the detector. One ClinicianMemory object for the
whole run. Every time a clinician reviews a check-in, the situation and the clinician's verdict
are stored as a "case". When a new check-in arrives, the detector asks: "in past cases like this
one, how often did clinicians say dementia?"

No reasons exist (the simulated clinician only says confirm/dismiss), so lessons are learned from
PATTERNS of verdicts, not from text.

How "like this one" is decided: each situation is summarised into a few coarse buckets (how far
below baseline, trend direction, change versus 24 months ago, note type). Cases with the same
buckets are "similar". This is retrieval by exact match on structured features: simple,
deterministic and free, unlike embedding search, which would need a model to compare text.
"""
from collections import defaultdict


def _bucket(value, edges, labels, missing):
    """Put a number into a named bucket. edges are upper bounds, checked lowest first."""
    if value is None:
        return missing
    for edge, label in zip(edges, labels):
        if value < edge:
            return label
    return labels[-1]


def situation_key(card: dict) -> tuple:
    """Summarise a summary card into 4 coarse buckets. Totals are out of 35 points."""
    drop = _bucket(card["drop_vs_baseline"], [-6, -3, -1], ["large drop", "medium drop", "small drop", "no drop"], "unknown")
    trend = _bucket(card["slope_per_year"], [-3, -1], ["falling fast", "falling", "flat or rising"], "too early")
    change = _bucket(card["change_24"], [-5, -2], ["large 24-month fall", "some 24-month fall", "no 24-month fall"], "under 24 months of history")
    note = {"none": "no note", "neutral": "neutral note", "may_affect": "note that may affect scores"}[card["note_tag"]]
    return (drop, trend, change, note)


class ClinicianMemory:
    """Shared case store: at most ONE vote per patient per situation.

    Why one vote: a patient flagged for 50 months in a row would otherwise add 50 near-identical
    cases and drown out everyone else (in the first dev run, 5 of 200 patients made up 41% of all
    cases). Lessons should come from many patients, not a few long ones. If the same patient is
    reviewed again in the same situation, their vote is replaced by the newer verdict.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        # key -> {patient_id: clinician_says_dementia}. defaultdict(dict) creates an empty dict the
        # first time a key is used, so we never have to check "does this key exist yet?"
        self.cases = defaultdict(dict)
        self.loose_cases = defaultdict(dict)  # same, keyed on (drop, trend) only
        self.reviews = 0                      # every review, before de-duplication (for reporting)

    def add_case(self, card: dict, patient_id: str, clinician_says_dementia: bool) -> None:
        """Store one reviewed check-in. Called only after the clinician has answered."""
        key = situation_key(card)
        self.cases[key][patient_id] = clinician_says_dementia
        self.loose_cases[key[:2]][patient_id] = clinician_says_dementia
        self.reviews += 1

    def lookup(self, card: dict, patient_id: str) -> dict:
        """Summarise past verdicts in situations like this one, from OTHER patients only.

        Own cases are excluded so the two memories stay separate: patient memory holds this
        patient's history; clinician memory holds lessons from everyone else.
        Falls back to a looser match (drop + trend only) when too few patients match exactly.
        n_cases counts PATIENTS (one vote each), not reviews.
        """
        key = situation_key(card)
        level, pool = "exact", self.cases.get(key, {})
        others = [says for pid, says in pool.items() if pid != patient_id]
        if len(others) < self.cfg.min_similar_cases:
            level, pool = "loose", self.loose_cases.get(key[:2], {})
            others = [says for pid, says in pool.items() if pid != patient_id]
        return {
            "situation": key if level == "exact" else key[:2],
            "match_level": level,
            "n_cases": len(others),
            "n_dementia": int(sum(others)),
        }

    def size(self) -> int:
        """Number of stored votes (patient x situation pairs)."""
        return sum(len(v) for v in self.cases.values())
