"""The gate: a cheap code check that decides whether this month needs a (paid) LLM call.

Where this sits: between patient memory and the detector, memory version only. If nothing has
changed since the last LLM call, the monitoring system reuses its last decision for free.

This pattern is called a cascade: cheap checks first, expensive judgement only when needed (like
triage before a doctor). The gate is part of the memory version, because it compares against what
memory remembers (the card at the last call). It must be tuned on dev patients only.
"""


def gate_decision(card: dict, last_llm_card: dict | None, months_since_llm: int | None, cfg):
    """Return (call_llm: bool, reason: str) for the latest month.

    card:             this month's summary card (PatientMemory.card())
    last_llm_card:    the card at the last LLM call for this patient, or None if never called
    months_since_llm: months since that call, or None
    """
    if not cfg.gate_enabled:
        return True, "gate off"
    if last_llm_card is None or card["months_observed"] <= cfg.gate_warmup_months:
        return True, "new patient"
    # The clinician rejected last month's call. Reusing it would repeat a known mistake, so the
    # LLM must look again, now with the clinician's view in the memory block.
    if card["prev_feedback"] == "dismiss":
        return True, "clinician disagreed last month"
    if months_since_llm >= cfg.gate_refresh_months:
        return True, "periodic refresh"
    if card["note_tag"] == "may_affect":
        return True, "note may affect scores"
    # Scores moved since the last look (either direction: decline or recovery)
    if abs(card["recent_total"] - last_llm_card["recent_total"]) >= cfg.gate_drop_points:
        return True, "scores moved"
    # Newly fell far below baseline
    if (card["drop_vs_baseline"] <= -cfg.gate_drop_points
            and last_llm_card["drop_vs_baseline"] > -cfg.gate_drop_points):
        return True, "fell below baseline"
    # The 24-month change newly crossed the threshold
    c_now, c_then = card["change_24"], last_llm_card["change_24"]
    if c_now is not None and c_now <= -cfg.gate_change24_points and (c_then is None or c_then > -cfg.gate_change24_points):
        return True, "24-month fall"
    return False, "no change"
