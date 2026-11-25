# Continually Adapting Memory System for Cognitive Decline Monitoring

Avery Lee, Karishma Dhingra, Anika Bhagavatula

An LLM system for monitoring cognitive decline. Patients take monthly check-in quizzes, a scorer grades them, and an LLM drift detector compares each result to the patient's personal baseline and flags possible decline. Clinicians confirm or dismiss each flag with a short reason, and that feedback updates the memory store: 

- **Patient Memory** (baseline, history, background) 
- **Clinician Memory** (shared judgment rules) 

We evaluate the memory version of the monitoring system against a baseline version with no memory (the same LLM, seeing only the current check-in), using gold labels to measure accuracy, missed declines, and false alarms. Synthetic patients are built from real HRS data (collected every 2 years per person) and filled in to monthly check-ins.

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
notebooks/             Colab notebook that serves the open model on a GPU
src/cognitive_decline/
  monitoring_system/   the product: scorer, patient + clinician memory, gate, drift detector
  evals/               run the monitoring system over dev/test (run.py) and score it (score.py)
  synthetic/           build the synthetic monthly check-ins and gold labels from HRS
tests/                 leakage, memory, gate and metric checks
```

## Setup

Install the code as a package once (from the repo root): `python3 -m pip install -e .`
Then run any step as a module, e.g. `python3 -m cognitive_decline.evals.run --help`.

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
   - Practice effect: added during generation (applies across the scenarios above)
3. **Anchor on real waves:** each real interview keeps its real quiz answers and real dementia label.
4. **Fill the weeks in between:** generate monthly quiz answers that move from one real wave's answers to the next. Each scenario has its own curve shape for how the quiz scores change week to week; when the change starts, how fast it happens, and the monthly ups and downs are random per patient, so no two patients are identical, even with the same start and end points. Monthly answers also include realistic noise and a practice effect. The model's other inputs (daily-task difficulty, age, sex, education) carry over from the real waves.
5. **Monthly gold label:** run the Modified Hurd model on each week's inputs to get a dementia probability and yes/no flag. At real waves, this reproduces the real labels, which checks our code.
6. **Check realism:** sample the synthetic data every 2 years and compare it to the real HRS data.
