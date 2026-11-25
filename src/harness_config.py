"""All tunable harness settings in one place.

Where this sits: every other harness module reads its numbers from a HarnessConfig instead of
hard-coding them. Tuning on the dev set means changing values here (or on the command line), never
editing logic. Each run saves its config next to its output, so any result can be reproduced.

`@dataclass` (a Python decorator) writes the boilerplate __init__ for us: each field below becomes
a constructor argument with the default shown.
"""
from dataclasses import asdict, dataclass, field


@dataclass
class HarnessConfig:
    # ---- Which system and which LLM -------------------------------------------------------
    system: str = "memory"            # "memory" (our system) or "baseline" (no memory, this month only)
    llm: str = "stub"                 # "stub" (free fake, for testing) or "claude" (real API calls)
    model: str = "claude-haiku-5-5"   # cheapest Claude model; only used when llm == "claude"
    max_tokens: int = 200             # the answer is a short JSON object, so keep this small
    max_workers: int = 8              # how many Claude calls run at once; lower it if rate-limited

    # ---- Simulated clinician (src/clinician.py) --------------------------------------------
    clinician_condition: str = "perfect"   # "perfect", "noisy" or "biased"
    clinician_error_rate: float = 0.10     # noisy clinician only
    # Which months the clinician reviews:
    #   "flags_only": only months the system flagged (realistic: clinicians review flags)
    #   "all":        every month (unrealistic, and leaks last month's truth every month)
    feedback_policy: str = "flags_only"

    # ---- Patient memory --------------------------------------------------------------------
    baseline_months: int = 6        # baseline = median of the first N check-ins
    recent_months: int = 3          # "recent" = average of the last N check-ins (smooths noise)
    lookback_months: int = 24       # matches the gold label, which compares to 24 months earlier
    trend_months: int = 12          # slope is fitted over the last N check-ins
    max_dismissals_shown: int = 3   # how many past clinician disagreements go into the prompt

    # ---- Clinician (shared) memory ---------------------------------------------------------
    min_similar_cases: int = 5      # below this many exact matches, fall back to a looser match

    # ---- Gate (decides when to pay for an LLM call) ----------------------------------------
    gate_enabled: bool = True
    gate_drop_points: float = 2.0     # call if recent average is this far below baseline
    gate_change24_points: float = 3.0 # call if total fell this much versus 24 months ago
    gate_refresh_months: int = 6      # call at least this often, to catch slow drift
    gate_warmup_months: int = 1       # always call for the first N months of a patient

    # Bookkeeping (not a setting): filled in by the runner
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Plain dict version, used to save the config next to each run's output."""
        return asdict(self)
