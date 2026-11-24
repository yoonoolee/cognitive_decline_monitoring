# Memory harness: design

The harness runs a drift detector (Claude) over the synthetic monthly check-ins, with and without
memory, and writes one output row per check-in for the eval.

## Flow (one month, one patient, memory system)

```
 check-in ──► [data_access]   allowlist: only scores, note, date, background pass
                   │
                   ▼
            [patient_memory]  raw store ──► summary card (baseline, last 3 months,
                   │                         24 months ago, trend, past disagreements)
                   ▼
            [clinician_memory] verdicts in similar situations, other patients only
                   │
                   ▼
            [gate]  anything changed since the last LLM call? ── no ──► reuse last decision
                   │ yes
                   ▼
            [detector + llm]  prompt ──► Claude (or stub) ──► {flag, confidence, reason}
                   │
                   ▼
            output row saved  ──►  [clinician.py] confirm/dismiss (flagged months only)
                                        │
                                        ▼
                               both memories learn
```

Baseline: data_access ──► detector (this month only) ──► output row. No memory, gate or feedback.

## Layers (bottom to top)

```
 scripts/run_harness.py   order of work, month by month across all patients
 detector.py, llm.py      prompt wording; stub / Claude client behind a SQLite cache
 gate.py                  when to pay for an LLM call
 patient_memory.py        one patient's history and summary card
 clinician_memory.py      shared lessons from confirm/dismiss patterns
 data_access.py           the leakage boundary: visible vs answer columns
 data/synthetic, splits   check-ins, patients, frozen dev/test patient lists
```

## Components

| File | Job |
|---|---|
| `scripts/make_splits.py` | Freezes 200 dev patients (stratified by scenario x history) and 7,430 test patients |
| `src/harness_config.py` | Every tunable number, saved next to each run's output |
| `src/data_access.py` | Reads data; splits columns into visible (system) and answers (clinician, metrics) |
| `src/patient_memory.py` | Raw store per patient plus the summary card the LLM reads |
| `src/clinician_memory.py` | Case store keyed by situation buckets; lookup excludes the current patient |
| `src/gate.py` | Calls the LLM only for new patients, every 6 months, notes that may affect scores, or score changes |
| `src/detector.py` | Shared instructions and prompt text; parses the JSON answer safely |
| `src/llm.py` | `StubLLM` (free, fake), `ClaudeLLM` (real), `CachedLLM` (never pays twice; keeps every prompt) |
| `scripts/run_harness.py` | The runner; writes `data/outputs/<system>_<split>_<clinician>_<llm>.csv` |
| `scripts/quick_metrics.py` | Temporary dev-only metrics until the shared eval script exists |
| `tests/test_harness.py` | Leakage test (planted values never reach a prompt), memory and gate checks |

## Output format (agreed with eval)

One row per check-in: `patient_id, month, flag, confidence, system, clinician_condition,
llm_called, gate_reason, reason`. Scenario and gold labels are not in the file on purpose; the eval
joins them from `patients.csv` and the check-in files.

## Decisions

- **Split by patient, not by month.** Dev patients are used while tuning and left out of final results.
- **Allowlist, not blocklist.** New columns are hidden from the system unless added on purpose.
- **Code computes, the LLM judges.** The summary card does the arithmetic; prompts stay short.
- **Same "this month" block for both systems.** Differences in results come from memory only.
- **Clinician reviews flagged months only** (`feedback_policy="flags_only"`). Reviewing every month
  would hand the system last month's truth each month.
- **Calendar-month order across patients.** Clinician memory grows evenly; fits one Batch API batch per month.
- **Exact-match retrieval on situation buckets** instead of embeddings: free, deterministic, explainable.
- **Baseline = median of the first 6 check-ins, fixed.** Whether it should update is an open question.
