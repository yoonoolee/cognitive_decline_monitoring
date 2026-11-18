# CLAUDE.md

Working notes for Claude. Keep README.md clean and reader-facing; technical details go here.

## General
- Whole project is Python.
- `data/raw/` is committed so teammates get the same data. The repo is private (HRS terms forbid redistributing the data); keep it private. The RAND `.dta` (1.7 GB) is stored with Git LFS (`.gitattributes`); all other files are under 100 MB.
- Use only public HRS data (free account). No sensitive/restricted products (ADAMS, HCAP, Medicare linkage): no time for access applications.
- No clinician feedback exists in public HRS data. Clinician confirm/dismiss + reason is simulated (e.g., simulated clinician knows the Langa-Weir label).

## Reading the data
- **RAND** (`data/raw/rand_hrs/randhrs1992_2022v2.dta`, 1.7 GB, ~22k columns): `pd.read_stata()`. Machine has 8 GB RAM, so don't load it whole; pass `columns=[...]`, or use `iterator=True` / `chunksize`.
- **Langa-Weir** (`data/raw/langa_weir/cogfinalimp_9522wide.dta`, 12 MB): `pd.read_stata()` loads fine.
- **HRS Core** (`data/raw/hrs_core/<year>/`): `.da` is fixed-width text; the matching `.dct` gives `_column(N) type NAME %width "label"` per variable. Parse the `.dct` into colspecs, then `pd.read_fwf(..., dtype=str)`. `.dct`/`.da` extensions are uppercase for 1996–2000.

## Linking
- All three datasets link on `hhid` (6-char string) + `pn` (3-char string). RAND also has numeric `hhidpn`. Verified: 100% of 1996 and 2022 Core cognition respondents are in Langa-Weir and RAND.

## RAND
- Background vars: `ra*` (`rasex`, `raracem`, `rahispan`, `raeduc`, `raedyrs`, `rabyear`, `radyear`).
- Per-wave vars: `r{wave}{item}`, wave 1 = 1992 … wave 16 = 2022 (every 2 years). Interview year: `r{w}iwendy`.
- Cognition items: `imrc`, `dlrc`, `tr20`, `ser7`, `bwc20`, `mo`, `dy`, `yr`, `dw`, `scis`, `cact`, `pres`, `vp`, `vocab`, `mstot`, `cog27`, `cogtot`. Doctor-diagnosis self-reports: `alzhe`, `demene`, `memrye`.
- Wave 16 splits some items by mode: `r16imrcp` (phone) / `r16imrcw` (web).

## Langa-Weir
- Per-year columns `{var}{year}`, years 1995, 1996, 1998 … 2022.
- `cogfunction{year}`: 1 = normal, 2 = CIND, 3 = dementia. These are the gold labels (algorithmic, from test scores, not clinical diagnoses).
- Self-respondents: label is a fixed cut on `cogtot27_imp` (immediate + delayed recall 0–20, serial 7s 0–5, backwards count 0–2): normal 12–27, CIND 7–11, dementia 0–6. Proxy respondents use a separate 9-point (1995–1998) / 11-point (2000+) scale. Cut points validated against ADAMS (Crimmins et al., 2011). Web cases: `cogtot27_imp` is 1 less than the item sum (mode adjustment).
- Eval caveat: since the label is a deterministic threshold on the score, a detector that sees the 27-point score can trivially reproduce it.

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

## Environment
- VS Code CLI isn't on PATH: `"/Users/averylee/Downloads/Visual Studio Code.app/Contents/Resources/app/bin/code"`.
- No PDF tools installed (no pdftotext/poppler/pypdf).
