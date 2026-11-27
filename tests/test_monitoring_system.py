"""Checks for the monitoring system and the eval run around it.

Run: python3 tests/test_monitoring_system.py

The most important one is the leakage test: it plants recognisable fake values in every answer
column, runs the real eval loop, records every prompt sent to the LLM, and fails if any planted
value or forbidden column name shows up in a prompt.
"""
from types import SimpleNamespace as NS

import pandas as pd

from cognitive_decline.evals import run
from cognitive_decline.evals.config import EvalConfig
from cognitive_decline.evals.data_access import FORBIDDEN, VISIBLE_CHECKIN_COLS, VISIBLE_PATIENT_COLS, load_split
from cognitive_decline.monitoring_system.config import SystemConfig
from cognitive_decline.monitoring_system.detector import build_baseline_prompt, build_memory_prompt, parse_decision
from cognitive_decline.monitoring_system.llm import DECISION_SCHEMA, CachedLLM, ClaudeLLM, StubLLM
from cognitive_decline.monitoring_system.patient_memory import PatientMemory
from cognitive_decline.monitoring_system.quiz import SCORE_COLS, score_checkin
from cognitive_decline.paths import EVALS, SYNTH

SENTINEL_P = 0.123456789         # planted in gold_p
SENTINEL_RACE = "zzsentinelrace"  # planted in raceeth
SENTINEL_SCEN = "zzsentinelscen"  # planted in scenario


def fake_row(month, total_words):
    """A check-in where only word recall varies; every other item is at its maximum (15 points)."""
    row = {"patient_id": "P99999", "month": month, "date": f"{2000 + month // 12}-01-15"}
    row.update({"score_iword": total_words // 2, "score_dword": total_words - total_words // 2,
                "score_mo": 1, "score_dy": 1, "score_yr": 1, "score_dw": 1, "score_ser7": 5,
                "score_bwc20": 2, "score_scis": 1, "score_cact": 1, "score_pres": 1, "score_vp": 1})
    return row


# ---- Leakage ----------------------------------------------------------------------------
def test_visible_columns_are_allowlisted():
    vc, vp, _, _ = load_split("dev", limit=3)
    assert list(vc.columns) == VISIBLE_CHECKIN_COLS
    assert list(vp.columns) == VISIBLE_PATIENT_COLS
    assert not (set(vc.columns) | set(vp.columns)) & FORBIDDEN


class RecordingLLM:
    """Stands in for the cached LLM inside the runner and keeps every prompt it is sent."""
    def __init__(self):
        self.stub, self.prompts, self.hits, self.misses = StubLLM(), [], 0, 0

    def complete_many(self, requests):
        out = []
        for system, messages, meta in requests:
            self.prompts.append(system + "\n" + "\n".join(m["content"] for m in messages))
            self.misses += 1
            out.append(self.stub.complete(system, messages, meta).text)
        return out

    def usage(self):
        return {}

    def close(self):
        pass


def _run_with_sentinels(system, tmp_out):
    real_load = run.load_split

    def planted_load(split, limit=None, seed=0):
        vc, vp, ac, ap = real_load(split, limit, seed)
        ac = ac.assign(gold_p=SENTINEL_P)
        ap = ap.assign(raceeth="nh_white", scenario=SENTINEL_SCEN)
        return vc, vp, ac, ap

    rec = RecordingLLM()
    run.load_split = planted_load
    run.make_llm = lambda cfg, path: rec
    try:
        cfg = SystemConfig(system=system)
        run.run(cfg, EvalConfig(feedback_policy="all"), "dev", 5, tmp_out)
    finally:
        run.load_split = real_load
    return rec.prompts


def test_no_answers_in_prompts():
    tmp = EVALS / "_leakage_test.csv"
    for system in ("memory", "baseline"):
        prompts = _run_with_sentinels(system, tmp)
        assert prompts, "no prompts were recorded"
        joined = "\n".join(prompts)
        for planted in (str(SENTINEL_P), "0.1234", SENTINEL_RACE, SENTINEL_SCEN):
            assert planted not in joined, f"{planted} leaked into a {system} prompt"
        # Column names: skip plain English words like "history", which the prompt
        # can use normally ("not enough history yet"). Planted values above cover their contents.
        for col in FORBIDDEN:
            if "_" in col or col in ("raceeth", "scenario"):
                assert col not in joined, f"column name {col} appears in a {system} prompt"
    for f in (tmp, tmp.with_suffix(".config.json")):
        f.unlink(missing_ok=True)


# ---- Scoring raw answers ----------------------------------------------------------------
def test_scoring_raw_answers_matches_generator():
    """The system grades raw answers itself; it must agree with the generator's scores."""
    df = pd.read_csv(SYNTH / "checkins_rapid.csv.gz", nrows=2000)
    for row in df.itertuples():
        got = score_checkin(row.date, row.month, row.answers)
        assert got == {c: getattr(row, c) for c in SCORE_COLS}, (row.patient_id, row.month)


# ---- Clinician review policy ------------------------------------------------------------
def test_yearly_checkup_reviews_unflagged_months():
    cfg = EvalConfig()  # default: flags_plus_yearly
    reviewed = [m for m in range(36) if run.is_reviewed(cfg, m, flagged=False)]
    assert reviewed == [11, 23, 35]                      # end of each 12 months of monitoring
    assert run.is_reviewed(cfg, 3, flagged=True)  # every flag is reviewed
    only_flags = EvalConfig(feedback_policy="flags_only")
    assert not any(run.is_reviewed(only_flags, m, flagged=False) for m in range(36))


# ---- Patient memory ---------------------------------------------------------------------
BACKGROUND = {"birth_year": 1930, "sex": "male", "education": "HS/GED"}


def test_feedback_turns_into_clinician_belief():
    mem = PatientMemory("P99999", BACKGROUND)
    mem.observe(fake_row(0, 14))
    mem.record_decision(flag=True)
    mem.record_feedback("dismiss")
    assert mem.records[-1]["clinician_says"] is False   # flagged, clinician disagreed: no dementia
    mem.observe(fake_row(1, 14))
    mem.record_decision(flag=False)
    mem.record_feedback("dismiss")
    assert mem.records[-1]["clinician_says"] is True    # not flagged, clinician disagreed: dementia


def test_memory_prompt_is_the_conversation_so_far():
    """The memory prompt replays each past month as a check-in and the system's flag, with the
    clinician's review opening the next message. Month 0 is the same as the baseline prompt."""
    mem = PatientMemory("P99999", BACKGROUND)
    mem.observe(fake_row(0, 14))
    assert build_memory_prompt(mem)[0] == build_baseline_prompt(fake_row(0, 14), BACKGROUND)[0]
    mem.record_decision(flag=True)
    mem.record_feedback("dismiss")
    mem.observe(fake_row(1, 12))
    mem.record_decision(flag=False)
    mem.observe(fake_row(2, 10))
    messages = build_memory_prompt(mem)[0]
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant", "user"]
    assert messages[0]["content"].startswith("Person: age 70-74, male, education HS/GED\n\nThis month's check-in:")
    assert messages[1]["content"] == '{"flag": true}'
    assert messages[2]["content"].startswith("Clinician review of your last answer: no dementia\n\n"
                                             "This month's check-in:\n- memory: 12/20")
    assert messages[3]["content"] == '{"flag": false}'
    assert messages[4]["content"].startswith("This month's check-in:\n- memory: 10/20")  # month 1 not reviewed
    assert "Person:" not in "".join(m["content"] for m in messages[1:])


# ---- LLM cache and parallel calls --------------------------------------------------------
def test_complete_many_keeps_order_and_dedupes():
    """Parallel calls return answers in request order; identical prompts are sent once."""
    tmp = EVALS / "_cache_test.sqlite"
    tmp.unlink(missing_ok=True)
    llm = CachedLLM(StubLLM(), tmp, max_workers=4)
    reqs = [("sys", [{"role": "user", "content": f"prompt {i % 3}"}], {"total": 10 + 10 * (i % 3)})
            for i in range(9)]
    first = llm.complete_many(reqs)
    assert llm.misses == 3 and llm.hits == 6            # 3 different prompts, sent once each
    assert [a == first[i % 3] for i, a in enumerate(first)] == [True] * 9
    llm.complete_many(reqs)                             # second time: all from cache
    assert llm.misses == 3
    llm.close()
    tmp.unlink(missing_ok=True)


def test_claude_request_and_usage():
    """The Claude call marks the conversation up to the last answer for prompt caching, asks for
    low effort and the decision JSON shape, and reads the text block (not the thinking block). The
    cache wrapper counts tokens and prices cache writes and reads. No real API call is made."""
    sent = {}

    def fake_create(**kwargs):
        sent.update(kwargs)
        return NS(usage=NS(input_tokens=60, output_tokens=40, cache_creation_input_tokens=0,
                           cache_read_input_tokens=630),
                  content=[NS(type="thinking"), NS(type="text", text='{"flag": true, "reason": "x"}')])

    claude = ClaudeLLM("claude-haiku-5-5", 1024, "low")
    claude.client = NS(messages=NS(create=fake_create))
    tmp = EVALS / "_claude_test.sqlite"
    tmp.unlink(missing_ok=True)
    llm = CachedLLM(claude, tmp)
    chat = [{"role": "user", "content": "month 0"}, {"role": "assistant", "content": "answer 0"},
            {"role": "user", "content": "month 1"}]
    answer, = llm.complete_many([("sys", chat, {})])
    llm.close()
    tmp.unlink()

    assert parse_decision(answer)["flag"] is True
    assert sent["output_config"] == {"effort": "low", "format": {"type": "json_schema", "schema": DECISION_SCHEMA}}
    assert sent["system"] == "sys"
    assert sent["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "month 0"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "answer 0",
                                           "cache_control": {"type": "ephemeral"}}]},
        {"role": "user", "content": [{"type": "text", "text": "month 1"}]}]
    usage = llm.usage()
    assert (usage["input_tokens"], usage["cache_read_tokens"], usage["output_tokens"]) == (60, 630, 40)
    assert usage["cost_usd"] == round((60 * 0.10 + 630 * 0.10 * 0.10 + 40 * 0.50) / 1e6, 6)


def test_parse_error_is_reported():
    """An empty answer (refusal or cut off) is flagged as a parse error, not silently read as 'no flag'."""
    assert parse_decision("")["parse_error"] is True
    assert parse_decision('{"flag": true, "reason": "x"}')["parse_error"] is False


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
