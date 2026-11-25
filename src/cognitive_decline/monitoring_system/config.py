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
    # "stub" (free fake, for testing) or "vllm" (the open model on a GPU server: any
    # OpenAI-compatible endpoint, e.g. vLLM on Colab or Ollama on a laptop)
    llm: str = "stub"
    # Qwen3.5-35B-A3B: open weights (Apache 2.0); 35B parameters but only 3B used per token, so it
    # runs about as fast as a small model. The FP8 version fits one 96 GB G4 GPU.
    model: str = "Qwen/Qwen3.5-35B-A3B-FP8"
    llm_url: str = ""                 # "vllm" only: the server's base URL, ending in /v1
    max_tokens: int = 200             # the answer is a short JSON object, so keep this small
    # LLM calls in flight at once. A GPU server answers many together (it batches them).
    max_workers: int = 64

    # ---- Patient memory --------------------------------------------------------------------
    baseline_months: int = 6        # baseline = median of the first N check-ins
    recent_months: int = 3          # "recent" = average of the last N check-ins (smooths noise)
    lookback_months: int = 24       # matches the gold label, which compares to 24 months earlier
    trend_months: int = 12          # slope is fitted over the last N check-ins
    max_dismissals_shown: int = 3   # how many past clinician disagreements go into the prompt

    # ---- Clinician (shared) memory ---------------------------------------------------------
    min_similar_cases: int = 5      # below this many exact matches, fall back to a looser match

    # ---- Gate (decides when to spend an LLM call) ------------------------------------------
    gate_enabled: bool = True
    gate_drop_points: float = 2.0     # call if recent average is this far below baseline
    gate_change24_points: float = 3.0 # call if total fell this much versus 24 months ago
    gate_refresh_months: int = 6      # call at least this often, to catch slow drift
    gate_warmup_months: int = 1       # always call for the first N months of a patient

    def to_dict(self) -> dict:
        return asdict(self)
