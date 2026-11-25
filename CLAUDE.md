# CLAUDE.md

Working notes for Claude. Keep README.md clean and reader-facing; technical details go here.

## General
- Whole project is Python.
- `data/raw/` is committed so teammates get the same data. The repo is private (HRS terms forbid redistributing the data); keep it private. The RAND `.dta` (1.7 GB) is stored with Git LFS (`.gitattributes`); all other files are under 100 MB.
- Use only public HRS data (free account). No sensitive/restricted products (ADAMS, HCAP, Medicare linkage): no time for access applications.
- No clinician feedback exists in public HRS data. Simulated clinician feedback is confirm/dismiss only, decided in code from the gold label; no written reasons.
- Synthetic monthly data is generated entirely in code (no LLM): real HRS waves are fixed anchors; monthly Modified Hurd inputs are generated between them (quiz items follow the scenario's curve with per-patient random timing, noise, and practice effect; ADL/IADL move between real-wave values along the same curve; age advances monthly; sex and education are fixed); the ported Hurd formula is run on each month to get the monthly probability and yes/no gold label. Hurd's "change since previous wave" terms use the value 24 months earlier (the previous real wave at real-wave months). At real waves the port must reproduce the real `hurd_p` (validation check).
- Gold labels come from each patient's true (underlying) ability, not the observed check-in scores: noise, practice effect and bad months change the quiz answers but never the gold label.
- The monthly quiz must include every Hurd quiz input: immediate/delayed word recall, serial 7s, backwards count, date naming, scissors/cactus, president.

## Reading the data
- **RAND** (`data/raw/rand_hrs/randhrs1992_2022v2.dta`, 1.7 GB, ~22k columns): `pd.read_stata()`. Machine has 8 GB RAM, so don't load it whole; pass `columns=[...]`, or use `iterator=True` / `chunksize`.
- **Langa-Weir** (`data/raw/langa_weir/cogfinalimp_9522wide.dta`, 12 MB): `pd.read_stata()` loads fine.
- **Gianattasio-Power** (`data/raw/gianattasio_power/hrsdementia_2024_1217.sas7bdat`, 5 MB): `pd.read_sas(path, encoding="latin-1")`. Long format, one row per person-year. Columns: `HHID`, `PN`, `HRS_year` (string; cast to int), `hurd_p`/`hurd_dem`, `expert_p`/`expert_dem`, `lasso_p`/`lasso_dem` (the HRS README writes `LASSO_p`, but the file uses lowercase).
- **HRS Core** (`data/raw/hrs_core/<year>/`): `.da` is fixed-width text; the matching `.dct` gives `_column(N) type NAME %width "label"` per variable. Parse the `.dct` into colspecs, then `pd.read_fwf(..., dtype=str)`. `.dct`/`.da` extensions are uppercase for 1996–2000.

## Linking
- All datasets link on `hhid` (6-char string) + `pn` (3-char string); Gianattasio-Power and Core use uppercase `HHID`/`PN`. RAND also has numeric `hhidpn`. Verified: 100% of 1996 and 2022 Core cognition respondents are in Langa-Weir and RAND; 100% of the 18,591 Gianattasio-Power people are in Langa-Weir.

## Gold labels
- **Primary: Modified Hurd** (`hurd_dem` in Gianattasio-Power). Chosen because it's trained on ADAMS expert-panel diagnoses, uses change since the previous wave (so history matters, which is what the memory system is tested on), and has the best overall accuracy (92% vs. Langa-Weir's 81%; see Gianattasio-Power below).
- **Secondary: Langa-Weir** (`cogfunction`), for the CIND category and for patients/years outside Gianattasio-Power coverage.
- Neither is a clinician's diagnosis of that individual; both are algorithms. ADAMS (actual expert-panel diagnoses) is sensitive-access and only ~856 people, so it isn't used.

## RAND
- Background vars: `ra*` (`rasex`, `raracem`, `rahispan`, `raeduc`, `raedyrs`, `rabyear`, `radyear`).
- Per-wave vars: `r{wave}{item}`, wave 1 = 1992 … wave 16 = 2022 (every 2 years). Interview year: `r{w}iwendy`.
- Cognition items: `imrc`, `dlrc`, `tr20`, `ser7`, `bwc20`, `mo`, `dy`, `yr`, `dw`, `scis`, `cact`, `pres`, `vp`, `vocab`, `mstot`, `cog27`, `cogtot`. Doctor-diagnosis self-reports: `alzhe`, `demene`, `memrye`.
- Wave 16 splits some items by mode: `r16imrcp` (phone) / `r16imrcw` (web).

## Langa-Weir
- Per-year columns `{var}{year}`, years 1995, 1996, 1998 … 2022.
- `cogfunction{year}`: 1 = normal, 2 = CIND, 3 = dementia (secondary gold label).
- Self-respondents: label is a fixed cut on `cogtot27_imp` (immediate + delayed recall 0–20, serial 7s 0–5, backwards count 0–2): normal 12–27, CIND 7–11, dementia 0–6. Proxy respondents use a separate 9-point (1995–1998) / 11-point (2000+) scale. Cut points validated against ADAMS (Crimmins et al., 2011). Web cases: `cogtot27_imp` is 1 less than the item sum (mode adjustment).
- Verified: label matches the cutoff on that wave's score for 100% of 245,365 self-respondent interviews. History only enters via imputation of missing items (~5% of interviews), which uses prior-wave scores.
- Eval caveat: since the label is a deterministic threshold on the score, a detector that sees the 27-point score can trivially reproduce it. This is why Modified Hurd is the primary label.

## Gianattasio-Power (dementia classifications)
- 82,819 person-years, 18,591 people, 2000–2020 (biennial), median 4 waves/person. Only ages 70+ and race/ethnicity non-Hispanic white, non-Hispanic Black, or Hispanic; 2018/2020 web respondents are not scored. ~3.5% of rows have no `hurd_dem` (more in 2018–2020).
- Output per model: probability (`*_p`) and yes/no dementia (`*_dem`) using race/ethnicity-specific cutoffs (Hurd: 0.19 white / 0.25 Black / 0.27 Hispanic). No CIND category.
- Modified Hurd inputs (from the authors' SAS code, github.com/powerepilab/AD_Algorithm_Development): age group, sex, education, ADL/IADL counts, quiz items (immediate/delayed word recall, serial 7s, backwards count, date naming, scissors/cactus, president) and the change in each since the previous wave. Proxy interviews: proxy IQCODE and its change, plus prior-wave quiz scores. Race is not an input (only sets the cutoff). Langa-Weir is not an input.
- LASSO adds health, blood pressure, BMI, drinking, retirement, volunteering, social engagement, and 2-wave lags. Expert uses only the current wave.
- Accuracy vs. ADAMS (Gianattasio et al. 2020, weighted, cross-validated): Hurd 79% sensitivity / 94% specificity / 92% accuracy; LASSO 83/92/91; Expert 77/93/90. Langa-Weir (Gianattasio et al. 2019, Table 3, training): 75/83/81, and only 41% sensitivity in later ADAMS waves.
- Agreement with Langa-Weir (same person-year): Hurd says dementia for 1.6% of LW-normal, 32% of LW-CIND, 86.5% of LW-dementia.

## HRS Core (cognition section only)
- Cognition is **Section C** in 1996–2000 (`H96C_R`, `H98C_R`, `H00C_R`) and **Section D** in 2002–2022 (`H02D_R` … `H22D_R`). Other letters mean different things across eras. All other sections were deleted (RAND covers them).
- 2002+: proxy cognition is inside Section D (`*D501`+). 1996–2000 proxy cognition (Section PC) was deleted.
- Each year folder has 4 files: `.da` data, `.dct` layout, `.txt` codebook (question text + answer codes + frequencies), `.pdf` questionnaire.
- Variable prefixes change by year (e.g., 2002 `H…`, 2014 `O…`, 2022 `S…`). Codebook entries note prior-wave names ("Ref 2000: G1688").
- Word recall (2022 example): `SD104` = assigned list, stored as 1/11/21/31 (first code of list). `SD182M1–M12` immediate, `SD183M*` delayed recall.
  - Gotcha: the list-assignment code frame and the recall code frame number words differently (recall codes are alphabetical within list).
  - Codes 51+ = "Nth wrong word" (the actual wrong word isn't released). 96 = none remembered, 98 = DK, 99 = RF.
- Interviewer checkboxes (no free text): `SD108M*` problems during word list, `SD191`/`SD354–357` used aid, `SD245M*`/`SD351M*` task problems, `SD171` assisted.
- "Please specify" free text is not in the public data.
- Actual responses exist only for word recall (word codes) and serial 7s (numbers said, `SD142–146` in 2022; 998 = DK, 999 = RF). Date naming, scissors/cactus, president/VP, and backwards count are only coded right/wrong/DK/RF; verbatim answers aren't released (checked every kept codebook; no verbatim text fields). Answer keys can be built: word lists from the codebook, date from the interview date, president/VP by interview year.

## Synthetic data pipeline (run in order from the repo root)
1. `scripts/data/build_patient_panel.py` → `data/processed/patient_waves.csv` (one row per person-wave, RAND + Gianattasio-Power; ~4 min, reads RAND in chunks).
2. `scripts/data/validate_hurd.py`: checks `src/hurd.py` (Python port of Modified Hurd, self-respondent model) reproduces real `hurd_p`.
3. `scripts/data/select_patients.py` → `data/processed/selected_patients.csv`. Eligible: 3+ labeled waves, never a proxy interview. Scenario rules in priority order: recovery (yes then no) → rapid (no→yes with a +0.30 probability jump) → slow (ends yes, rises ≥0.10, mostly upward, no +0.30 jump) → stable (always no, p < 0.10). All ~7,600 eligible people are kept (history: short 3–4 waves / medium 5–7 / long 8+). Flags: `balanced` = largest subset with equal counts per scenario in each history length (2,600); `eval_subset` = 60 per scenario, 20 per history length (240), for LLM-based evals. No person in two scenarios.
4. `scripts/data/generate_monthly.py` → `data/synthetic/checkins_<scenario>.csv.gz` (one gzip CSV per scenario to stay under 100 MB) and `patients.csv` (has the `balanced`/`eval_subset` flags). ~6 min. Each patient has its own random seed. Answers come from `src/quiz.py`; every check-in is re-graded by the scorer and must match. Practice effect is literature-based (see `practice_gain` docstring: plateau 0.50 SD of the real HRS score, half of it by the 3rd test, scaled down by (1 − true dementia probability)²; Goldberg 2015, Gross 2015, Duff 2011/2025, Hassenstab 2015). Noise and bad-month numbers are still marked ASSUMPTION.
5. `scripts/data/check_synthetic.py`: gold vs real labels at real waves, every-2-years realism comparison with real HRS, example plots.
- `src/clinician.py`: simulated clinician feedback, three conditions (`condition=`): `perfect` (always matches gold), `noisy` (random wrong answer `error_rate` of the time, default 0.10), `biased` (misses early decline: gold dementia less than `margin`=0.10 above the patient's race-specific cutoff is treated as "no dementia"; everything else correct). "confirm" = agrees with the system's call, "dismiss" = disagrees. `matched_error_rate(...)` gives the noisy error rate that equals the biased clinician's mistakes (3.5% of all check-ins, 6.9% in `eval_subset`), for a fair comparison. ~38% of dementia months are borderline (slow 48%, recovery 51%, rapid 13%). Tests: `python3 tests/test_clinician.py`.

## Environment
- VS Code CLI isn't on PATH: `"/Users/averylee/Downloads/Visual Studio Code.app/Contents/Resources/app/bin/code"`.
- No PDF tools installed (no pdftotext/poppler/pypdf).

## Memory harness (design: docs/harness_design.md)
- Splits: `scripts/data/make_splits.py` → `data/splits/dev_ids.csv` (200, stratified by scenario x history) and `test_ids.csv` (7,430). Split is by patient. Tune on dev only; final results from test only. `eval_subset` in patients.csv is obsolete; don't use it.
- Leakage boundary: `src/data_access.py`. The system sees only `VISIBLE_CHECKIN_COLS` / `VISIBLE_PATIENT_COLS` (allowlist). Gold, scenario, raceeth etc. go to answer frames read only by the clinician simulator and metrics. `tests/test_harness.py` plants sentinel values in answer columns and fails if any reaches a prompt. Run it after any prompt or data change.
- Memory system per month (calendar-month order across all patients), three phases: (A) observe → card → clinician-memory lookup → gate for every patient; (B) all of the month's LLM calls in parallel (`CachedLLM.complete_many`, `--workers`); (C) save decision → clinician feedback (flagged months only, `feedback_policy`) → both memories learn. Gate always calls after a dismiss. Clinician memory keeps one vote per patient per situation.
- Known limitations are listed at the end of docs/harness_design.md.
- Baseline: same "this month" prompt block, no memory, no gate, no feedback.
- LLM: `--llm stub` (free, rule-based fake for testing) or `--llm claude` (needs `pip install anthropic` and `ANTHROPIC_API_KEY`). All calls go through a SQLite cache at `data/outputs/llm_cache.sqlite` (gitignored); identical prompts are paid once.
- Output: `data/outputs/<system>_<split>_<clinician>_<llm>[_nN].csv`, one row per check-in: patient_id, month, flag, confidence, system, clinician_condition, llm_called, gate_reason, parse_error, reason. Config saved as `.config.json` next to it.
- `scripts/harness/quick_metrics.py` is a temporary dev-only check; final metrics come from the team's eval script.
- Tests: `python3 tests/test_harness.py`.
