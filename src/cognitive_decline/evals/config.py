"""Settings that exist only in the evals: the simulated clinician. Saved with each run's predictions.

The monitoring system's own settings are in monitoring_system/config.py.
"""
from dataclasses import asdict, dataclass


@dataclass
class EvalConfig:
    clinician_condition: str = "perfect"   # "perfect", "noisy" or "misses_early" (see clinician.py)
    clinician_error_rate: float = 0.10     # noisy clinician only
    # Which months the clinician reviews:
    #   "flags_plus_yearly": every flagged month (the alert a clinician reviews) plus one month a
    #                        year for every patient (the yearly checkup, flagged or not). Realistic,
    #                        and the only policy under which the system can hear about misses.
    #   "flags_only":        only months the system flagged
    #   "all":               every month (unrealistic, and leaks last month's truth every month)
    feedback_policy: str = "flags_plus_yearly"
    yearly_review_months: int = 12   # checkup at the end of every 12 months of monitoring

    def to_dict(self) -> dict:
        return asdict(self)
