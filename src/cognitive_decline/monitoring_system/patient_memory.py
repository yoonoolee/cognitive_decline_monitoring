"""Patient memory: everything the system remembers about ONE patient.

Where this sits: above data_access, below the detector. One PatientMemory object per patient. It
starts empty and fills up month by month: each check-in's scores, the system's own flag
that month, and the clinician's answer when that month was reviewed. Nothing is summarised or
calculated; the detector replays it to the LLM as the conversation so far.
"""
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


def domain_scores(row) -> dict:
    """Turn one check-in's 12 item scores into the 4 domain totals plus an overall total (0-35)."""
    out = {d: int(sum(row[f"score_{i}"] for i in items)) for d, items in DOMAINS.items()}
    out["total"] = sum(out.values())
    return out


class PatientMemory:
    """What the system knows about one patient so far. Fed one month at a time, in order."""

    def __init__(self, patient_id: str, background: dict):
        """
        patient_id: e.g. "P01477"
        background: allowlisted patient facts (birth_year, sex, education) from data_access
        """
        self.patient_id = patient_id
        self.background = background
        self.records = []  # one dict per check-in, oldest first

    def observe(self, row) -> None:
        """Add this month's check-in. Call BEFORE the system decides, since the decision uses it."""
        self.records.append({
            "year": int(str(row["date"])[:4]),
            "scores": domain_scores(row),
            "flag": None,            # filled by record_decision
            "clinician_says": None,  # filled by record_feedback, if this month was reviewed
        })

    def record_decision(self, flag: bool) -> None:
        """Store what the monitoring system decided for the latest month."""
        self.records[-1]["flag"] = bool(flag)

    def record_feedback(self, feedback: str) -> None:
        """Store the clinician's answer for the latest month. Called only AFTER the decision is saved.

        feedback: "confirm" (agrees with the system's call) or "dismiss" (disagrees). Stored as what
        the clinician believes: True = dementia, False = not.
        """
        rec = self.records[-1]
        rec["clinician_says"] = rec["flag"] if feedback == "confirm" else not rec["flag"]

    @property
    def current(self) -> dict:
        """This month's check-in."""
        return self.records[-1]

