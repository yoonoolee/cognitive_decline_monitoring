# Continually Adapting Memory System for Cognitive Decline Monitoring

Avery Lee, Karishma Dhingra, Anika Bhagavatula

An LLM system for monitoring cognitive decline. Patients take monthly check-in quizzes, a scorer grades them, and an LLM drift detector flags possible dementia-level decline. Clinicians confirm or dismiss flags (plus a yearly checkup), and that feedback goes into the patient's memory:

- **Patient Memory**: every past check-in's scores, the system's flag each month, and the clinician's answer when the month was reviewed. The LLM sees it all as one ongoing chat, as it happened, with nothing summarised.

We evaluate the memory version of the monitoring system against a baseline version with no memory (the same LLM, seeing only the current check-in), using gold labels to measure accuracy, missed declines, and false alarms. Synthetic patients are built from real HRS data (collected every 2 years per person) and filled in to monthly check-ins.

## Results (test set)

80 test patients, Claude Haiku 5.5, one answer per patient per month. Metrics pool every monthly check-in in the group; numbers in parentheses are patient counts. 95% confidence intervals, memory − baseline differences and year-by-year metrics are in `notebooks/eval_results.ipynb`.

| Scenario | Run | Accuracy | Precision | Recall | False alarm rate | Dementia patients caught | Mean delay, caught only (months) | Mean delay incl. missed, at least (months) |
|---|---|---|---|---|---|---|---|---|
| All (80) | baseline | 0.521 | 0.132 | 1.000 | 0.517 | 26/26 | 0.0 | 0.0 |
|  | memory (perfect clinician) | 0.879 | 0.364 | 0.878 | 0.121 | 25/26 | 1.5 | 1.6 |
|  | memory (noisy clinician) | 0.840 | 0.294 | 0.852 | 0.161 | 26/26 | 1.0 | 1.0 |
|  | memory (misses_early clinician) | 0.865 | 0.306 | 0.666 | 0.119 | 20/26 | 0.8 | 5.0 |
| Stable (54) | baseline | 0.591 | n/a | n/a | 0.409 | n/a | n/a | n/a |
|  | memory (perfect clinician) | 0.910 | n/a | n/a | 0.090 | n/a | n/a | n/a |
|  | memory (noisy clinician) | 0.894 | n/a | n/a | 0.106 | n/a | n/a | n/a |
|  | memory (misses_early clinician) | 0.910 | n/a | n/a | 0.090 | n/a | n/a | n/a |
| Slow decline (10) | baseline | 0.368 | 0.118 | 1.000 | 0.690 | 10/10 | 0.0 | 0.0 |
|  | memory (perfect clinician) | 0.901 | 0.451 | 0.807 | 0.091 | 9/10 | 1.9 | 2.1 |
|  | memory (noisy clinician) | 0.762 | 0.209 | 0.649 | 0.227 | 10/10 | 1.7 | 1.7 |
|  | memory (misses_early clinician) | 0.848 | 0.158 | 0.184 | 0.091 | 5/10 | 1.0 | 7.2 |
| Rapid decline (8) | baseline | 0.505 | 0.325 | 1.000 | 0.649 | 8/8 | 0.0 | 0.0 |
|  | memory (perfect clinician) | 0.768 | 0.506 | 0.983 | 0.299 | 8/8 | 0.5 | 0.5 |
|  | memory (noisy clinician) | 0.712 | 0.452 | 0.987 | 0.373 | 8/8 | 0.2 | 0.2 |
|  | memory (misses_early clinician) | 0.766 | 0.504 | 0.975 | 0.299 | 8/8 | 0.5 | 0.5 |
| Recovery (8) | baseline | 0.392 | 0.287 | 1.000 | 0.804 | 8/8 | 0.0 | 0.0 |
|  | memory (perfect clinician) | 0.811 | 0.580 | 0.822 | 0.192 | 8/8 | 2.1 | 2.1 |
|  | memory (noisy clinician) | 0.791 | 0.547 | 0.822 | 0.220 | 8/8 | 0.8 | 0.8 |
|  | memory (misses_early clinician) | 0.769 | 0.524 | 0.605 | 0.178 | 7/8 | 1.1 | 6.9 |

Mean delay is the number of months from a patient's first dementia month to the first flag after it (0 = flagged in that same month). "Caught only" averages just the patients flagged after onset, so a run that never catches the hard cases looks faster than it is. "Incl. missed" also counts each never-caught patient as the months they were followed after onset with no flag; their real delay is at least that long, so this mean is a minimum.

## Running the evals

```
python3 -m cognitive_decline.evals.run --system baseline --split test --llm claude
python3 -m cognitive_decline.evals.run --system memory --split test --llm claude --clinician perfect
python3 -m cognitive_decline.evals.score data/evals/predictions/*_test_*_claude.csv
```

`--clinician` is `perfect`, `noisy` or `misses_early`. To compare each memory run with a no-model rule that copies the last clinician review: `python3 -m cognitive_decline.evals.copy_rule data/evals/predictions/memory_test_*_claude.csv`. Without `--llm claude`, a free rule-based stub stands in for Claude.

## Layout

```
data/
  raw/
    gianattasio_power/ Gianattasio-Power Dementia Classifications
    hrs_core/          HRS Core cognition section, one folder per year
    langa_weir/        Langa-Weir Classification
    rand_hrs/          RAND HRS Longitudinal File
docs/
  hrs/                 Codebooks and documentation (RAND, Langa-Weir, Gianattasio-Power)
src/cognitive_decline/
  monitoring_system/   the product: scorer, patient memory, drift detector
  evals/               run the monitoring system over dev/test (run.py) and score it (score.py)
  synthetic/           build the synthetic monthly check-ins and gold labels from HRS
notebooks/             eval_results.ipynb: metrics and charts for a set of eval runs
tests/                 leakage, memory and metric checks
```

## Setup

Install the code as a package once (from the repo root): `python3 -m pip install -e ".[notebook]"`
Then run any step as a module, e.g. `python3 -m cognitive_decline.evals.run --help`.
Eval runs with `--llm claude` call Claude Haiku 5.5. Copy `.env.example` to `.env` and put your Anthropic API key in it (`.env` is never committed).

## Data

All data comes from the Health and Retirement Study (HRS): https://hrsdata.isr.umich.edu/user/register. All datasets link on the same person ID (`hhid` + `pn`).

| Dataset | What it contains | Used for | Download |
|---|---|---|---|
| **Gianattasio-Power Dementia Classifications 2000–2020** | Patient's dementia probability and yes/no per year (ages 70+), from models trained on clinician diagnoses and patient history. | Gold labels (Modified Hurd yes/no dementia flag) | [`hrsdementia_2024_1217.zip`](https://hrsdata.isr.umich.edu/data-products/gianattasio-power-predicted-dementia-probability-scores-and-dementia-classifications); model code: [GitHub](https://github.com/powerepilab/AD_Algorithm_Development) |
| **HRS Core 1996–2022** (cognition section only) | Patient's cognition question and answers. Full question and answer list. | Quiz questions/answers for check-ins | Per year from [Public Survey Data](https://hrsdata.isr.umich.edu/data-products/public-survey-data) (`h96core.zip` … `h22core.zip`) |
| **Langa-Weir Classification 1995–2022** | Patient's cognitive status per year (normal, cognitively impaired, or dementia) based on the patient's quiz score. | Secondary labels | [`LangaWeir2022v1.zip`](https://hrsdata.isr.umich.edu/data-products/langa-weir-classification-cognitive-function-1995-2022) |
| **RAND HRS Longitudinal File 1992–2022** | Patient background (birth year, sex, race, education, age, health). Patient's raw cognition scores every 2 years. | Patient background + baseline/history | [`randhrs1992_2022v2_STATA.zip`](https://hrsdata.isr.umich.edu/data-products/rand-hrs-longitudinal-file-2022) |

## Synthetic data generation

HRS interviews happen every 2 years. We fill in monthly datapoints.

1. **Select patients:** HRS respondents aged 70+ (2000–2020) with Modified Hurd labels.
2. **Assign a scenario** from each patient's real Modified Hurd history:
   - No cognitive decline: "no" at every wave and low probability throughout
   - Slow decline: probability rises steadily over 3+ waves
   - Rapid decline: "no" to "yes" between back-to-back waves
   - Decline then recovery: "yes" then back to "no" in later waves
3. **Anchor on real waves:** each real interview keeps its real quiz answers and real dementia label.
4. **Fill the months in between:** generate monthly quiz answers that move from one real wave's answers to the next. Each scenario has its own curve shape for how the quiz scores change month to month; when the change starts, how fast it happens, and the monthly ups and downs are random per patient, so no two patients are identical, even with the same start and end points. Monthly answers also include realistic noise and a practice effect. The model's other inputs (daily-task difficulty, age, sex, education) carry over from the real waves.
5. **Monthly gold label:** run the Modified Hurd model on each month's inputs to get a dementia probability and yes/no flag. At real waves, this reproduces the real labels, which checks our code.
6. **Check realism:** sample the synthetic data every 2 years and compare it to the real HRS data.
