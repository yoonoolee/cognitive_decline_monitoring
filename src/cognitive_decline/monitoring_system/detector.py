"""The drift detector's prompts: turns what the system may see into text for the LLM, and reads the answer back.

Where this sits: top of the monitoring system, just below the eval runner. Both versions share the
instructions, the person line and the same "this month" block. The baseline sends one message; the
memory version sends the patient's whole conversation, one check-in and one answer per month, with
the clinician's reviews. Keeping the rest identical means any difference in results comes from
memory, nothing else.

Prompt wording lives here and only here, so changing how the LLM is asked can never break how
memory is stored or how months are looped over.
"""
import json

from cognitive_decline.monitoring_system.patient_memory import DOMAIN_MAX, DOMAINS, PatientMemory, domain_scores
from cognitive_decline.monitoring_system.quiz import TOTAL_MAX

# Shared instructions, identical in every call. The answer's JSON shape is enforced by structured
# output (llm.py: DECISION_SCHEMA); this text says what each field means.
SYSTEM_PROMPT = f"""You help monitor older adults (70+) for dementia using a short monthly cognitive check-in.

Check-in domains and maximum scores:
- memory: immediate + delayed recall of a 10-word list (0-{DOMAIN_MAX['memory']})
- orientation: today's month, day, year, weekday (0-{DOMAIN_MAX['orientation']})
- attention: serial 7s from 100 and counting backwards from 20 (0-{DOMAIN_MAX['attention']})
- naming: scissors, cactus, current president, vice president (0-{DOMAIN_MAX['naming']})
- total: 0-{TOTAL_MAX}

Decide whether this person currently shows dementia-level cognitive impairment.
Each message is one monthly check-in from the same person, one month after the one before. When a
clinician has reviewed your answer, their review opens the next message.

Answer with:
- flag: true if this person shows dementia-level impairment now, false if not
- reason: at most 20 words"""


def _age_band(age: int) -> str:
    """Five-year age band, e.g. 77 -> '75-79'. Coarser than exact age, which keeps the baseline's
    prompts more repeatable (identical prompts are answered once and cached)."""
    low = age // 5 * 5
    return f"{low}-{low + 4}"


def _person_line(age: int, background: dict) -> str:
    return f"Person: age {_age_band(age)}, {background['sex']}, education {background['education']}"


def _this_month_block(scores: dict) -> str:
    """The 'this month' text. Identical format for both versions."""
    lines = ["This month's check-in:"]
    for d in DOMAINS:
        lines.append(f"- {d}: {scores[d]}/{DOMAIN_MAX[d]}")
    lines.append(f"- total: {scores['total']}/{TOTAL_MAX}")
    return "\n".join(lines)


def _answer_text(rec: dict) -> str:
    """The system's answer for a past month, as the assistant turn of the conversation. Only the
    flag: the reason adds no evidence beyond the scores already in the chat, and a wrong reason
    replayed every month could anchor later answers. Reasons are kept in the predictions file."""
    return json.dumps({"flag": rec["flag"]})


# Prompts are chat messages: [{"role": "user" | "assistant", "content": str}, ...], ending with
# this month's user message. The first user message opens with the person line.

def build_baseline_prompt(row, background: dict):
    """No-memory baseline: one user message, this month only. Returns (messages, meta).

    meta = this month's total, used only by the free stub LLM (the real LLM ignores it).
    """
    scores = domain_scores(row)
    age = int(str(row["date"])[:4]) - int(background["birth_year"])
    text = _person_line(age, background) + "\n\n" + _this_month_block(scores)
    return [{"role": "user", "content": text}], {"total": scores["total"]}


def build_memory_prompt(memory: PatientMemory):
    """Memory version: the patient's whole conversation so far. One user message per month (its
    check-in, after the clinician's review of the month before if there was one), each past month
    followed by the system's flag. Month 0 is the same as the baseline prompt. Returns (messages, meta).

    Each month's messages are the previous month's plus two at the end, so the LLM client caches
    the conversation on Anthropic's side (llm.py) and pays full price only for the newest turns.
    """
    first = memory.records[0]
    age = first["year"] - int(memory.background["birth_year"])
    messages = []
    for i, rec in enumerate(memory.records):
        parts = [_person_line(age, memory.background)] if i == 0 else []
        said = memory.records[i - 1]["clinician_says"] if i else None
        if said is not None:
            parts.append(f"Clinician review of your last answer: {'dementia' if said else 'no dementia'}")
        parts.append(_this_month_block(rec["scores"]))
        messages.append({"role": "user", "content": "\n\n".join(parts)})
        if rec is not memory.current:
            messages.append({"role": "assistant", "content": _answer_text(rec)})
    return messages, {"total": memory.current["scores"]["total"]}


def parse_decision(text: str) -> dict:
    """Read the LLM's JSON answer. Never crashes.

    Structured output guarantees the JSON shape, so the only unusable answers are empty ones (a
    refusal, or an answer cut off at max_tokens). Those become flag=False and parse_error=True, so
    they are counted rather than silently read as "no flag".
    """
    try:
        obj = json.loads(text)
        return {"flag": bool(obj["flag"]), "reason": str(obj["reason"])[:200], "parse_error": False}
    except (ValueError, TypeError, KeyError):
        return {"flag": False, "reason": "", "parse_error": True}
