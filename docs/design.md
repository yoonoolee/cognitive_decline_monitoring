# Design: the cognitive decline monitoring system and its evals

All code is one Python package, `cognitive_decline` (`src/cognitive_decline/`), in three parts:

- **`monitoring_system/`, the product.** Takes a patient's monthly check-in, scores it, and decides
  whether to flag dementia-level decline. Two versions:
  - **memory version**: patient memory + clinician memory + gate + LLM detector
  - **baseline version**: the same LLM and the same "this month" prompt, with no memory
  It holds only importable code, so a UI can use it without the evals or the data generator.
- **`evals/`.** Replays the synthetic check-ins through one version month by month, simulates
  the clinician's feedback, and scores the flags against the gold labels. The LLM is an open model
  (Qwen3.5-35B-A3B) served from a Colab GPU.
- **`synthetic/`.** Builds the synthetic monthly check-ins and gold labels from real HRS waves.

## The monitoring system: one month, one patient (memory version)

```
 check-in ──► [quiz]  scores the raw answers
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
            [detector + llm]  prompt ──► LLM (or stub)    ──► {flag, confidence, reason}
                   │
                   ▼
            flag saved  ──►  clinician confirm/dismiss (flagged months + yearly checkup)
                                        │
                                        ▼
                               both memories learn
```

Baseline version: quiz ──► detector (this month only) ──► flag. No memory, gate or feedback.

In the evals, `evals/data_access.py` hands the system only the allowed columns, and the clinician
is simulated by `evals/clinician.py` from the gold label.

## Layers (bottom to top)

```
 evals/run.py              eval runner: month by month across all patients
 detector.py, llm.py       prompt wording; stub / open-model client behind a SQLite cache
 gate.py                   when to spend an LLM call
 patient_memory.py         one patient's history and summary card
 clinician_memory.py       shared lessons from confirm/dismiss patterns
 quiz.py                   the quiz and its scorer
 evals/data_access.py      the leakage boundary: visible vs answer columns
 data/synthetic, splits    check-ins, patients, frozen dev/test patient lists
```

## Components

Paths are under `src/cognitive_decline/`. Runnable modules start with `python3 -m cognitive_decline.<folder>.<file>`.

| File | Job |
|---|---|
| `paths.py` | Repository data folders, in one place |
| `monitoring_system/config.py` | `SystemConfig`: every tunable number of the system, saved with each run's predictions |
| `monitoring_system/quiz.py` | Quiz items, answer keys and the scorer (`score_checkin`: raw answers → 12 item scores) |
| `monitoring_system/patient_memory.py` | Raw store per patient plus the summary card the LLM reads |
| `monitoring_system/clinician_memory.py` | Case store keyed by situation buckets; one vote per patient per situation; lookup excludes the current patient |
| `monitoring_system/gate.py` | Calls the LLM for new patients, after a clinician dismiss, every 6 months, notes that may affect scores, or score changes |
| `monitoring_system/detector.py` | Shared instructions and prompt text; parses the JSON answer safely |
| `monitoring_system/llm.py` | `StubLLM` (free, fake), `OpenAICompatLLM` (open model on vLLM or Ollama), `CachedLLM` (never asks twice; keeps every prompt; sends a month's calls in parallel; makes re-runs resume) |
| `evals/config.py` | `EvalConfig`: simulated-clinician settings, saved with each run's predictions |
| `evals/data_access.py` | Reads the data and scores the raw answers; splits columns into visible (system) and answers (clinician simulator, scoring) |
| `evals/clinician.py` | Simulated clinician: perfect, noisy or biased confirm/dismiss from the gold label |
| `evals/make_splits.py` | Freezes 200 dev patients (stratified by scenario x history) and 7,430 test patients |
| `evals/run.py` | Step 1: runs one version over a split; writes `data/evals/predictions/<system>_<split>_<clinician>_<llm>.csv` |
| `evals/score.py` | Step 2: metrics with patient-level bootstrap CIs, memory − baseline differences, metrics by months of history, detection delay; writes `data/evals/scores/<split>/` |
| `synthetic/` | `build_patient_panel` → `validate_hurd` → `select_patients` → `generate_monthly` → `check_synthetic`; `hurd.py` (Modified Hurd port) and `answers.py` (simulated answers) |
| `notebooks/colab_model_server.ipynb` | Starts the vLLM server on a Colab GPU behind a password-protected tunnel; holds no system or eval logic |
| `tests/test_monitoring_system.py` | Leakage test (planted values never reach a prompt), scoring, memory, gate and cache checks |
| `tests/test_score.py`, `tests/test_clinician.py` | Metric definitions and paired differences; simulated clinician |

## Prediction file format

One row per check-in: `patient_id, month, flag, confidence, system, clinician_condition,
llm_called, gate_reason, parse_error, reason, clinician_feedback`. Scenario and gold labels are not
in the file on purpose; `score.py` joins them from `patients.csv` and the check-in files.

## Decisions

- **Split by patient, not by month.** Dev patients are used while tuning and left out of final results.
- **Allowlist, not blocklist.** New columns are hidden from the system unless added on purpose.
- **Code computes, the LLM judges.** The summary card does the arithmetic; prompts stay short.
- **Same "this month" block for both versions.** Differences in results come from memory only.
- **Clinician reviews flagged months plus a yearly checkup** (`feedback_policy="flags_plus_yearly"`).
  Matches practice: remote monitoring is reviewed by alert, and every patient has a yearly visit
  (Medicare's Annual Wellness Visit includes a cognitive check). The checkup is the only way the
  system hears about decline it missed. Reviewing every month would hand it last month's truth.
- **System and evals local, model remote.** Only the model needs a GPU; the code, data and results
  stay in the repo on the laptop and talk to the model by URL, so the same code serves Colab (evals)
  and a laptop model (UI).
- **Calendar-month order, three phases per month** (prepare all patients, send all calls in parallel, then record and learn). Every patient in month m sees clinician memory as of month m-1, so results don't depend on row order.
- **One clinician-memory vote per patient per situation.** Stops a few long-flagged patients from dominating the shared lessons.
- **Never reuse a dismissed call.** The gate always calls the LLM the month after a clinician dismiss.
- **Thinking off.** The answer is a short JSON object; thinking makes answers ~10x longer.
- **Exact-match retrieval on situation buckets** instead of embeddings: free, deterministic, explainable.
- **Baseline = median of the first 6 check-ins, fixed.** Whether it should update is an open question.

## Known limitations (to address or name in the writeup)

- **Misses are heard about at most once a year:** between yearly checkups the memory version only gets feedback on months it flagged.
- **Scenario mix leaves out 22% of real people:** 2,108 eligible HRS people fit none of the 4 scenarios (1,506 never had dementia but came close to the cutoff). They were not generated, so false alarm rates on hard no-dementia patients are likely understated.
- **Label persistence:** the gold label equals last month's 99.6% of the time, so any clinician verdict in the prompt is a strong hint. Compare against a "copy the last clinician verdict" rule.
- **Unobservable inputs:** gold uses daily-function counts (ADL/IADL) and race-specific cutoffs, which the system never sees. This caps achievable accuracy.
- **Fixed baseline during the practice-effect rise:** early months score lower than the later plateau, so later decline looks smaller; patients who start impaired look normal versus baseline.
- **Gate confound:** memory-version errors mix memory mistakes with gate reuse. Run `--no-gate` on a dev sample to separate them.
- **Small dev set for decline scenarios:** 20 rapid, 18 recovery, 27 slow patients.
