"""Patient memory: everything the system remembers about ONE patient, and the summary card it shows the LLM.

Where this sits: above data_access, below the detector. One PatientMemory object per patient. It
starts empty and fills up month by month as check-ins arrive and clinician feedback comes back.

Two layers, like a paper chart with a summary page on top:
  1. Raw store: every check-in the system has seen (scores, note) plus its own decisions and any
     clinician feedback. Code reads this; the LLM never sees it whole (too long and too costly).
  2. Summary card (`card()`): a handful of numbers code computes from the raw store: baseline,
     recent average, change versus 24 months ago, trend, past disagreements. This is what the LLM
     reads. Code does the arithmetic; the LLM does the judgement (LLMs are unreliable with numbers).
"""
import numpy as np

from cognitive_decline.monitoring_system.quiz import ITEM_MAX

# Items grouped into the four things the quiz measures. Domain totals are easier for the LLM to
# reason about than 12 separate items, and a drop in memory alone means something different from
# a drop in everything at once.
DOMAINS = {
    "memory": ["iword", "dword"],                  # out of 20
    "orientation": ["mo", "dy", "yr", "dw"],       # out of 4
    "attention": ["ser7", "bwc20"],                # out of 7
    "naming": ["scis", "cact", "pres", "vp"],      # out of 4
}
DOMAIN_MAX = {d: sum(ITEM_MAX[i] for i in items) for d, items in DOMAINS.items()}

# The generator (synthetic/generate_monthly.py) uses a fixed set of notes. Notes that can plausibly
# lower a score for a month are tagged "may_affect"; the rest are "neutral". A note can explain a
# one-month dip, but never a trend: that rule lives in the detector's prompt.
MAY_AFFECT_NOTES = {
    "slept badly last night", "had a bad cold this week", "stressful week, family in town",
    "felt very tired today", "started a new medication",
}


def tag_note(note: str) -> str:
    """'none' (no note), 'may_affect' (could lower scores this month) or 'neutral'."""
    if not note:
        return "none"
    return "may_affect" if note.strip().lower() in MAY_AFFECT_NOTES else "neutral"


def domain_scores(row) -> dict:
    """Turn one check-in's 12 item scores into the 4 domain totals plus an overall total (0-35)."""
    out = {d: int(sum(row[f"score_{i}"] for i in items)) for d, items in DOMAINS.items()}
    out["total"] = sum(out.values())
    return out


class PatientMemory:
    """What the system knows about one patient so far. Fed one month at a time, in order."""

    def __init__(self, patient_id: str, background: dict, cfg):
        """
        patient_id: e.g. "P01477"
        background: allowlisted patient facts (birth_year, sex, education) from data_access
        cfg:        SystemConfig, for the window sizes
        """
        self.patient_id = patient_id
        self.background = background
        self.cfg = cfg
        self.records = []             # raw store: one dict per check-in, oldest first
        self.last_llm_card = None     # the card as it was at the last LLM call (used by the gate)
        self.months_since_llm = None  # None until the first LLM call

    # ---- Writing to memory ---------------------------------------------------------------
    def observe(self, row) -> None:
        """Add this month's check-in. Call BEFORE the system decides, since the decision uses it."""
        scores = domain_scores(row)
        self.records.append({
            "month": int(row["month"]),
            "year": int(str(row["date"])[:4]),
            "scores": scores,
            "note": row["note"],
            "note_tag": tag_note(row["note"]),
            "flag": None, "confidence": None,       # filled by record_decision
            "feedback": None, "clinician_says": None,  # filled by record_feedback, if reviewed
        })
        if self.months_since_llm is not None:
            self.months_since_llm += 1

    def record_decision(self, flag: bool, confidence: float, called_llm: bool) -> None:
        """Store what the monitoring system decided for the latest month."""
        rec = self.records[-1]
        rec["flag"], rec["confidence"] = bool(flag), float(confidence)
        if called_llm:
            self.months_since_llm = 0

    def remember_llm_card(self, card: dict) -> None:
        """Snapshot the card at an LLM call, so the gate can later ask 'has anything changed?'."""
        self.last_llm_card = card

    def record_feedback(self, feedback: str) -> bool:
        """Store the clinician's answer for the latest month. Called only AFTER the decision is saved.

        feedback: "confirm" (agrees with the system's call) or "dismiss" (disagrees)
        Returns what the clinician believes: True = dementia, False = not.
        """
        rec = self.records[-1]
        says_dementia = rec["flag"] if feedback == "confirm" else (not rec["flag"])
        rec["feedback"], rec["clinician_says"] = feedback, bool(says_dementia)
        return bool(says_dementia)

    # ---- Reading from memory -------------------------------------------------------------
    def _totals(self) -> np.ndarray:
        return np.array([r["scores"]["total"] for r in self.records], dtype=float)

    def _domain_series(self, domain: str) -> np.ndarray:
        return np.array([r["scores"][domain] for r in self.records], dtype=float)

    def card(self) -> dict:
        """The summary card for the latest month: the only view of memory the LLM gets."""
        cfg = self.cfg
        cur = self.records[-1]
        totals = self._totals()
        n = len(totals)

        # Baseline: median of the first N check-ins. Median (not mean) so one bad month early on
        # doesn't drag the baseline down. Marked provisional until N months exist.
        base_window = totals[: cfg.baseline_months]
        baseline = float(np.median(base_window))
        baseline_domains = {d: float(np.median(self._domain_series(d)[: cfg.baseline_months]))
                            for d in DOMAINS}

        # Recent average: smooths out month-to-month noise
        recent = float(totals[-cfg.recent_months:].mean())
        recent_domains = {d: float(self._domain_series(d)[-cfg.recent_months:].mean()) for d in DOMAINS}

        # Change versus 24 months ago. The gold label compares each month to 24 months earlier,
        # so this is the single most useful history number. Uses a 3-month average on both ends.
        change24, avg24 = None, None
        if n > cfg.lookback_months:
            then = totals[: n - cfg.lookback_months][-cfg.recent_months:]
            avg24 = float(then.mean())
            change24 = recent - avg24

        # Trend: slope of a straight line through the last 12 months, in points per year
        slope_per_year = None
        window = totals[-cfg.trend_months:]
        if len(window) >= 4:
            slope_per_month = np.polyfit(np.arange(len(window)), window, 1)[0]
            slope_per_year = float(slope_per_month * 12)

        # Past clinician disagreements, newest first: the patient-specific lessons
        dismissals = [
            {"months_ago": cur["month"] - r["month"], "system_flagged": r["flag"],
             "note_tag": r["note_tag"], "total": r["scores"]["total"]}
            for r in reversed(self.records[:-1]) if r["feedback"] == "dismiss"
        ][: cfg.max_dismissals_shown]

        # Most recent month the clinician reviewed, and what they believed then
        reviewed = [r for r in self.records[:-1] if r["clinician_says"] is not None]
        last_review = None
        if reviewed:
            r = reviewed[-1]
            last_review = {"months_ago": cur["month"] - r["month"], "clinician_says": r["clinician_says"]}

        prev = self.records[-2] if n >= 2 else None
        return {
            "months_observed": n,
            "age": cur["year"] - int(self.background["birth_year"]),
            "sex": self.background["sex"],
            "education": self.background["education"],
            "current": cur["scores"],
            "note": cur["note"],
            "note_tag": cur["note_tag"],
            "baseline_total": baseline,
            "baseline_domains": baseline_domains,
            "baseline_provisional": n < cfg.baseline_months,
            "recent_total": recent,
            "recent_domains": recent_domains,
            "drop_vs_baseline": recent - baseline,
            "total_24_months_ago": avg24,
            "change_24": change24,
            "slope_per_year": slope_per_year,
            "dismissals": dismissals,
            "last_review": last_review,
            "prev_flag": None if prev is None else prev["flag"],
            "prev_confidence": None if prev is None else prev["confidence"],
            # "confirm", "dismiss" or None (not reviewed). The gate uses this: a dismissed call
            # must never be reused, even if the scores haven't moved.
            "prev_feedback": None if prev is None else prev["feedback"],
        }
