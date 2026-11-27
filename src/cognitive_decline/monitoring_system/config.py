"""All tunable settings of the monitoring system, in one place.

Where this sits: every monitoring-system module reads its numbers from a SystemConfig instead of
hard-coding them. Tuning on the dev set means changing values here (or on the command line), never
editing logic. Each eval run saves its settings next to its predictions, so any result can be
reproduced. Settings that exist only in the evals (the simulated clinician) are in evals/config.py.

`@dataclass` (a Python decorator) writes the boilerplate __init__ for us: each field below becomes
a constructor argument with the default shown.
"""
from dataclasses import asdict, dataclass


@dataclass
class SystemConfig:
    # ---- Which version and which LLM -------------------------------------------------------
    system: str = "memory"            # version: "memory" or "baseline" (no memory, this month only)
    llm: str = "stub"                 # "stub" (free fake, for testing) or "claude" (paid API calls)
    model: str = "claude-haiku-5-5"   # cheapest current Claude: $0.10 / $0.50 per million tokens
    # Thinking depth. "low": the model thinks briefly or not at all; the task is a short judgement.
    effort: str = "low"
    max_tokens: int = 1024            # room for a little thinking plus the short JSON answer
    max_workers: int = 8              # Claude calls in flight at once; lower it if rate-limited

    def to_dict(self) -> dict:
        return asdict(self)
