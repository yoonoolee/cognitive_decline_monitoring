# Design: the cognitive decline monitoring system and its evals

All code is one Python package, `cognitive_decline` (`src/cognitive_decline/`), in three parts:

- **`monitoring_system/`, the product.** Takes a patient's monthly check-in, scores it, and decides
  whether to flag dementia-level decline. Two versions:
  - **memory version**: patient memory (this patient's conversation so far) + LLM detector
  - **baseline version**: the same LLM and the same "this month" prompt, with no memory
  It holds only importable code, so a UI can use it without the evals or the data generator.
- **`evals/`.** Replays the synthetic check-ins through one version month by month, simulates
  the clinician's feedback, and scores the flags against the gold labels. The LLM is Claude Haiku 5.5
  (`claude-haiku-5-5`).
- **`synthetic/`.** Builds the synthetic monthly check-ins and gold labels from real HRS waves.

## The monitoring system: one month, one patient (memory version)

```
 check-in ──► [quiz]  scores the raw answers
                   │
                   ▼
            [patient_memory]  every past month: scores, the system's flag,
                   │          the clinician's answer if reviewed
                   ▼
            [detector + llm]  chat (past months + this month) ──► Claude (or stub) ──► {flag, reason}
                   │
                   ▼
            flag saved  ──►  clinician confirm/dismiss (flagged months + yearly checkup)
                                        │
                                        ▼
                               patient memory stores it
```

Baseline version: quiz ──► detector (this month only) ──► flag. No memory or feedback.

In the evals, `evals/data_access.py` hands the system only the allowed columns, and the clinician
is simulated by `evals/clinician.py` from the gold label.

## Layers (bottom to top)

```
 evals/run.py              eval runner: month by month across all patients
 detector.py, llm.py       prompt wording; stub / Claude client behind a SQLite cache
 patient_memory.py         one patient's past months, as they happened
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
| `monitoring_system/patient_memory.py` | One patient's past months: scores, the system's flag, the clinician's answer if reviewed |
| `monitoring_system/detector.py` | Shared instructions and prompt text (memory version: a chat, one user message per month's check-in, with the clinician's review of the month before at its top, and the system's flag after each past month); reads the JSON answer, counting empty answers as parse errors |
| `monitoring_system/llm.py` | `StubLLM` (free, fake), `ClaudeLLM` (Haiku 5.5, low effort, structured JSON output, prompt caching on the instructions and on each patient's conversation), both returning a `Reply` (text + tokens); `CachedLLM` (never asks twice; keeps every prompt; sends a month's calls in parallel; makes re-runs resume; totals tokens, cost and time per call) |
| `evals/config.py` | `EvalConfig`: simulated-clinician settings, saved with each run's predictions |
| `evals/data_access.py` | Reads the data and scores the raw answers; splits columns into visible (system) and answers (clinician simulator, scoring) |
| `evals/clinician.py` | Simulated clinician: perfect, noisy or misses-early confirm/dismiss from the gold label |
| `evals/make_splits.py` | Freezes 20 dev and 80 test patients at the real-life scenario mix |
| `evals/run.py` | Step 1: runs one version over a split; writes `data/evals/predictions/<system>_<split>_<clinician>_<llm>.csv` |
| `evals/score.py` | Step 2: metrics with patient-level bootstrap CIs, memory − baseline differences, metrics year by year, detection delay; writes `data/evals/scores/<split>/` |
| `synthetic/` | `build_patient_panel` → `validate_hurd` → `select_patients` → `generate_monthly` → `check_synthetic`; `hurd.py` (Modified Hurd port) and `answers.py` (simulated answers) |
| `notebooks/eval_results.ipynb` | Metrics and charts for a set of runs (per scenario and year by year, baseline next to each clinician type), built on `evals/score.py` |
| `tests/test_monitoring_system.py` | Leakage test (planted values never reach a prompt), scoring, memory, cache and Claude-request checks |
| `tests/test_score.py`, `tests/test_clinician.py` | Metric definitions and paired differences; simulated clinician |

## Prediction file format

One row per check-in: `patient_id, month, flag, system, clinician_condition,
parse_error, reason, clinician_feedback`. Scenario and gold labels are not
in the file on purpose; `score.py` joins them from `patients.csv` and the check-in files.

## Decisions

- **Split by patient, not by month.** Dev patients are used while tuning and left out of final results.
- **Allowlist, not blocklist.** New columns are hidden from the system unless added on purpose.
- **Raw history as a chat, no summaries.** The memory version replays the patient's months as a conversation (check-in, the system's flag, the clinician's review when there was one); code computes nothing about the history. Only past flags are replayed: not the reasons (no new evidence, and a wrong one could anchor later answers; they stay in the predictions file) and not the thinking.
- **Same instructions and "this month" block for both versions.** Differences in results come from memory only.
- **Clinician reviews flagged months plus a yearly checkup** (`feedback_policy="flags_plus_yearly"`).
  Matches practice: remote monitoring is reviewed by alert, and every patient has a yearly visit
  (Medicare's Annual Wellness Visit includes a cognitive check). The checkup is the only way the
  system hears about decline it missed. Reviewing every month would hand it last month's truth.
- **Structured output, low effort.** Claude must answer in the decision JSON shape, so answers
  always parse; low effort keeps thinking (billed as output tokens) short for a short judgement.
- **All patients in step, three phases per month.** Month m is m months after each patient's first check-in, as if everyone enrolled together (prepare all prompts, send all calls in parallel, then record). Patients don't share anything, so this only speeds runs up.
- **No clinician memory.** The system learns only from each patient's own feedback, never from other patients.

## Known limitations (to address or name in the writeup)

- **Misses are heard about at most once a year:** between yearly checkups the memory version only gets feedback on months it flagged.
- **Scenario mix leaves out 22% of real people:** 2,108 eligible HRS people fit none of the 4 scenarios (1,506 never had dementia but came close to the cutoff). They were not generated, so false alarm rates on hard no-dementia patients are likely understated.
- **Label persistence:** the gold label equals last month's 99.6% of the time, so any clinician verdict in the prompt is a strong hint. Compared against a "copy the last clinician review" rule in `evals/copy_rule.py`.
- **Unobservable inputs:** gold uses daily-function counts (ADL/IADL) and race-specific cutoffs, which the system never sees. This caps achievable accuracy.
- **Long prompts for long histories:** a patient with 20 years of check-ins sends about 240 past months (~15K tokens) each month. Cheap with Haiku and prompt caching, but very long histories may be harder for the LLM to read.
- **Age is fixed at enrollment in the memory version:** the person line opens the conversation once, so its age band is the age at the first check-in; the baseline shows the current age each month.
- **Few decline patients:** test has 8 rapid, 8 recovery and 10 slow patients (the real-life mix), so per-scenario results for decline have wide confidence intervals.
