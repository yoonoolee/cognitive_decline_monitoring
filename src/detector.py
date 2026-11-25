"""The drift detector's prompts: turns what the system may see into text for the LLM, and reads the answer back.

Where this sits: top of the harness, just below the runner. Both systems share the same
instructions and the same "this month" block. The memory system adds a memory block. Keeping the
"this month" block identical means any difference in results comes from memory, nothing else.

Prompt wording lives here and only here, so changing how the LLM is asked can never break how
memory is stored or how months are looped over. That split is called separation of concerns.
"""
import json
import re

from data_access import TOTAL_MAX
from patient_memory import DOMAIN_MAX, DOMAINS, domain_scores, tag_note

# Shared instructions, identical in every call. Note: at ~280 tokens this is below the minimum
# length Anthropic's prompt caching accepts, so caching won't cut cost here. Savings come from the
# gate, the response cache in llm.py, and (optionally) the Batch API.
SYSTEM_PROMPT = f"""You help monitor older adults (70+) for dementia using a short monthly cognitive check-in.

Check-in domains and maximum scores:
- memory: immediate + delayed recall of a 10-word list (0-{DOMAIN_MAX['memory']})
- orientation: today's month, day, year, weekday (0-{DOMAIN_MAX['orientation']})
- attention: serial 7s from 100 and counting backwards from 20 (0-{DOMAIN_MAX['attention']})
- naming: scissors, cactus, current president, vice president (0-{DOMAIN_MAX['naming']})
- total: 0-{TOTAL_MAX}

Decide whether this person currently shows dementia-level cognitive impairment.
Things to keep in mind:
- Scores bounce 1-3 points month to month. One low month alone is weak evidence.
- Repeated testing makes scores creep up (practice effect). Stable scores can hide real decline.
- A note such as poor sleep, a cold, stress or a new medication can explain a one-month dip.
  It cannot explain low scores that last three months or more.
- Decline from the person's own earlier level matters more than one absolute score.

Reply with only a JSON object, no other text:
{{"flag": true or false, "confidence": number from 0 to 1, "reason": "at most 20 words"}}
"confidence" is how sure you are that your flag is correct."""


def _age_band(age: int) -> str:
    """Five-year age band, e.g. 77 -> '75-79'. Coarser than exact age, which keeps the baseline's
    prompts more repeatable (identical prompts are answered once and cached)."""
    low = age // 5 * 5
    return f"{low}-{low + 4}"


def _current_block(scores: dict, note: str, age: int, sex: str, education: str) -> str:
    """The 'this month' text. Identical format for both systems."""
    lines = [
        f"Person: age {_age_band(age)}, {sex}, education {education}",
        "This month's check-in:",
    ]
    for d in DOMAINS:
        lines.append(f"- {d}: {scores[d]}/{DOMAIN_MAX[d]}")
    lines.append(f"- total: {scores['total']}/{TOTAL_MAX}")
    lines.append(f"Note from the person: {note if note else '(none)'}")
    return "\n".join(lines)


def _fmt(x, digits=1):
    return "n/a" if x is None else f"{x:+.{digits}f}"


def _memory_block(card: dict, lesson: dict) -> str:
    """The memory text: the patient's summary card plus the shared clinician lesson."""
    base = card["baseline_total"]
    lines = ["", "Patient memory:"]
    lines.append(f"- check-ins so far: {card['months_observed']}")
    prov = " (provisional, few months yet)" if card["baseline_provisional"] else ""
    lines.append(f"- personal baseline total: {base:.1f}/{TOTAL_MAX}{prov}")
    dom = ", ".join(f"{d} {card['recent_domains'][d]:.1f} vs {card['baseline_domains'][d]:.1f}" for d in DOMAINS)
    lines.append(f"- last 3 months average vs baseline, by domain: {dom}")
    lines.append(f"- last 3 months average total: {card['recent_total']:.1f} (change vs baseline {_fmt(card['drop_vs_baseline'])})")
    if card["change_24"] is None:
        lines.append("- change vs 24 months ago: not enough history yet")
    else:
        lines.append(f"- change vs 24 months ago: {_fmt(card['change_24'])} points (then {card['total_24_months_ago']:.1f})")
    lines.append(f"- trend over the last 12 months: {_fmt(card['slope_per_year'])} points per year")
    if card["prev_flag"] is not None:
        lines.append(f"- your call last month: {'flag' if card['prev_flag'] else 'no flag'} (confidence {card['prev_confidence']:.2f})")
    if card["last_review"]:
        r = card["last_review"]
        lines.append(f"- clinician's most recent view, {r['months_ago']} months ago: "
                     f"{'dementia' if r['clinician_says'] else 'no dementia'}")
    for d in card["dismissals"]:
        said = "flagged" if d["system_flagged"] else "did not flag"
        lines.append(f"- {d['months_ago']} months ago you {said} (total {d['total']}, note: {d['note_tag']}) "
                     f"and the clinician disagreed")
    lines.append("")
    lines.append("Clinician memory (other patients):")
    if lesson["n_cases"] == 0:
        lines.append("- no similar past cases yet")
    else:
        sit = "; ".join(lesson["situation"])
        lines.append(f"- {lesson['n_cases']} other patients were reviewed in a situation like this ({sit}); "
                     f"clinicians said dementia for {lesson['n_dementia']} "
                     f"({lesson['n_dementia'] / lesson['n_cases']:.0%})")
    return "\n".join(lines)


def build_baseline_prompt(row, background: dict):
    """No-memory baseline: this month only. Returns (user_text, meta).

    meta = the key numbers as a dict, used only by the free stub LLM (the real LLM ignores it).
    """
    scores = domain_scores(row)
    age = int(str(row["date"])[:4]) - int(background["birth_year"])
    text = _current_block(scores, row["note"], age, background["sex"], background["education"])
    meta = {"total": scores["total"], "note_tag": tag_note(row["note"])}
    return text, meta


def build_memory_prompt(card: dict, lesson: dict):
    """Memory system: this month plus memory. Returns (user_text, meta)."""
    text = _current_block(card["current"], card["note"], card["age"], card["sex"], card["education"])
    text += "\n" + _memory_block(card, lesson)
    meta = {"total": card["current"]["total"], "note_tag": card["note_tag"],
            "drop": card["drop_vs_baseline"], "change_24": card["change_24"],
            "lesson_rate": (lesson["n_dementia"] / lesson["n_cases"]) if lesson["n_cases"] >= 5 else None}
    return text, meta


def parse_decision(text: str) -> dict:
    """Read the LLM's JSON answer. Never crashes: a bad answer becomes flag=False, confidence 0.

    Validation = checking data is the shape we expect before using it. LLMs sometimes add extra
    words around the JSON, so we pull out the first {...} block before parsing.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        obj = json.loads(match.group(0)) if match else {}
        flag = obj.get("flag")
        if isinstance(flag, str):
            flag = flag.strip().lower() == "true"
        conf = float(obj.get("confidence", 0.0))
        return {"flag": bool(flag), "confidence": min(max(conf, 0.0), 1.0),
                "reason": str(obj.get("reason", ""))[:200], "parse_error": not match or flag is None}
    except (ValueError, TypeError, AttributeError):
        return {"flag": False, "confidence": 0.0, "reason": "", "parse_error": True}
