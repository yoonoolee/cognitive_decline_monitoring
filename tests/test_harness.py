"""Checks for the memory harness. Run: python3 tests/test_harness.py

The most important one is the leakage test: it plants recognisable fake values in every answer
column, runs the real harness loop, records every prompt sent to the LLM, and fails if any planted
value or forbidden column name shows up in a prompt.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_harness  # noqa: E402
from data_access import FORBIDDEN, VISIBLE_CHECKIN_COLS, VISIBLE_PATIENT_COLS, load_split  # noqa: E402
from gate import gate_decision  # noqa: E402
from harness_config import HarnessConfig  # noqa: E402
from llm import StubLLM  # noqa: E402
from patient_memory import PatientMemory  # noqa: E402

SENTINEL_P = 0.123456789         # planted in gold_p
SENTINEL_RACE = "zzsentinelrace"  # planted in raceeth
SENTINEL_SCEN = "zzsentinelscen"  # planted in scenario


def fake_row(month, total_words, note=""):
    """A check-in where only word recall varies; every other item is at its maximum (15 points)."""
    row = {"patient_id": "P99999", "month": month, "date": f"{2000 + month // 12}-01-15", "note": note}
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

    def complete(self, system, user, meta):
        self.prompts.append(system + "\n" + user)
        self.misses += 1
        return self.stub.complete(system, user, meta)

    def close(self):
        pass


def _run_with_sentinels(system, tmp_out):
    real_load = run_harness.load_split

    def planted_load(split, limit=None, seed=0):
        vc, vp, ac, ap = real_load(split, limit, seed)
        ac = ac.assign(gold_p=SENTINEL_P)
        ap = ap.assign(raceeth="nh_white", scenario=SENTINEL_SCEN)
        return vc, vp, ac, ap

    rec = RecordingLLM()
    run_harness.load_split = planted_load
    run_harness.make_llm = lambda cfg, path: rec
    try:
        cfg = HarnessConfig(system=system, feedback_policy="all", gate_enabled=False)
        run_harness.run(cfg, "dev", 5, tmp_out)
    finally:
        run_harness.load_split = real_load
    return rec.prompts


def test_no_answers_in_prompts():
    tmp = ROOT / "data" / "outputs" / "_leakage_test.csv"
    for system in ("memory", "baseline"):
        prompts = _run_with_sentinels(system, tmp)
        assert prompts, "no prompts were recorded"
        joined = "\n".join(prompts)
        for planted in (str(SENTINEL_P), "0.1234", SENTINEL_RACE, SENTINEL_SCEN):
            assert planted not in joined, f"{planted} leaked into a {system} prompt"
        # Column names: skip plain English words like "history" or "balanced", which the prompt
        # can use normally ("not enough history yet"). Planted values above cover their contents.
        for col in FORBIDDEN:
            if "_" in col or col in ("raceeth", "scenario"):
                assert col not in joined, f"column name {col} appears in a {system} prompt"
    for f in (tmp, tmp.with_suffix(".config.json")):
        f.unlink(missing_ok=True)


# ---- Patient memory ---------------------------------------------------------------------
def test_change_vs_24_months_ago():
    cfg = HarnessConfig()
    mem = PatientMemory("P99999", {"birth_year": 1930, "sex": "female", "education": "HS/GED"}, cfg)
    # 30 months at 16 words recalled, then 3 months at 10: total drops from 31 to 25
    for m in range(30):
        mem.observe(fake_row(m, 16))
    for m in range(30, 33):
        mem.observe(fake_row(m, 10))
    card = mem.card()
    assert card["baseline_total"] == 31
    assert card["recent_total"] == 25
    assert card["total_24_months_ago"] == 31
    assert card["change_24"] == -6
    assert card["slope_per_year"] < 0


def test_no_24_month_change_before_24_months():
    cfg = HarnessConfig()
    mem = PatientMemory("P99999", {"birth_year": 1930, "sex": "male", "education": "HS/GED"}, cfg)
    for m in range(10):
        mem.observe(fake_row(m, 14))
    assert mem.card()["change_24"] is None


def test_feedback_turns_into_clinician_belief():
    cfg = HarnessConfig()
    mem = PatientMemory("P99999", {"birth_year": 1930, "sex": "male", "education": "HS/GED"}, cfg)
    mem.observe(fake_row(0, 14))
    mem.record_decision(flag=True, confidence=0.8, called_llm=True)
    assert mem.record_feedback("dismiss") is False   # flagged, clinician disagreed: no dementia
    mem.observe(fake_row(1, 14))
    mem.record_decision(flag=False, confidence=0.8, called_llm=True)
    assert mem.record_feedback("dismiss") is True    # not flagged, clinician disagreed: dementia


# ---- Gate --------------------------------------------------------------------------------
def test_gate():
    cfg = HarnessConfig()
    mem = PatientMemory("P99999", {"birth_year": 1930, "sex": "male", "education": "HS/GED"}, cfg)
    mem.observe(fake_row(0, 16))
    assert gate_decision(mem.card(), None, None, cfg)[0]               # new patient: call
    mem.record_decision(False, 0.9, called_llm=True)
    mem.remember_llm_card(mem.card())
    mem.observe(fake_row(1, 16))
    assert not gate_decision(mem.card(), mem.last_llm_card, mem.months_since_llm, cfg)[0]  # same: reuse
    mem.observe(fake_row(2, 16, note="had a bad cold this week"))
    assert gate_decision(mem.card(), mem.last_llm_card, mem.months_since_llm, cfg)[1] == "note may affect scores"


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
