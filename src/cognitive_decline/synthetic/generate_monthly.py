"""Step 4: fill in monthly check-ins between each selected patient's real HRS interviews.

Reads data/processed/{patient_waves,selected_patients}.csv.
Writes data/synthetic/checkins_<scenario>.csv.gz (one row per patient per month) and data/synthetic/patients.csv.
Read all check-ins with: pd.concat(pd.read_csv(f) for f in Path('data/synthetic').glob('checkins_*.csv.gz'))

How one patient is built
  1. Real interviews are anchors. At each anchor the patient's TRUE ability on every quiz item
     equals their real HRS result.
  2. Between two anchors, true ability moves from one real value to the next along a curve set by
     the scenario (straight line for stable/slow; a steep S-curve at a random month for rapid; a
     gentler S-curve at a random month for recovery). Timing is random per patient and per gap.
  3. The OBSERVED check-in = true ability + practice effect + month-to-month noise (+ a "bad month"
     dip now and then, with a note). Answers are written to hit the observed scores, and the scorer
     re-grades them; generation fails if any check-in doesn't match.
  4. GOLD label = Modified Hurd run on TRUE ability (not the noisy observed scores), with "change"
     terms against 24 months earlier (against the previous real interview at anchor months). So at
     real interviews the gold label reproduces the real HRS label, and practice effect, noise and
     bad months never change the truth.

All numbers marked ASSUMPTION are placeholders to calibrate from the literature / HRS.
"""
import datetime as dt
import json

import numpy as np
import pandas as pd

from cognitive_decline.monitoring_system.quiz import answer_key, score_answers
from cognitive_decline.paths import ROOT
from cognitive_decline.synthetic.answers import simulate_answers
from cognitive_decline.synthetic.hurd import CHANGE_ITEMS, hurd_label, hurd_probability, level_inputs, raceeth

SEED = 290
LAG_MONTHS = 24

# Items we track. Counts: iword/dword 0-10, ser7 0-5. The rest are 0/1 (true value = probability).
COUNT_ITEMS = {"iword": 10, "dword": 10, "ser7": 5}
BINARY_ITEMS = ["mo", "dy", "yr", "dw", "bwc1", "scis", "cact", "pres", "vp"]
ADL_ITEMS = ["adl", "iadl"]

# ASSUMPTION: month-to-month noise (SD, in points) on count items
NOISE_SD = {"iword": 1.0, "dword": 1.2, "ser7": 0.6}
# Practice effect (see practice_gain below for the sources behind each choice)
PRACTICE_ITEMS = ["iword", "dword", "ser7"]  # count tasks; the 0/1 items are near ceiling
PRACTICE_PLATEAU_SD = 0.50  # long-run gain, in SDs of the real HRS score (Goldberg 2015 0.25 SD; Gross 2015 0.60 SD)
PRACTICE_TAU = 2.0 / np.log(2)  # half the plateau (0.25 SD) after 2 prior tests, i.e. by the 3rd (Goldberg 2015)
PRACTICE_STRENGTH = (0.5, 1.5)  # ASSUMPTION: per-patient multiplier, uniform; mean 1
# Real HRS SD of each score (self-respondents with a Hurd label, i.e. age 70+); filled in main()
ITEM_SD = {}
# ASSUMPTION: bad months
BAD_MONTH_RATE = 0.03
BAD_NOTES = ["slept badly last night", "had a bad cold this week", "stressful week, family in town",
             "started a new medication", "felt very tired today"]
NEUTRAL_NOTES = ["went for a walk with a friend", "feeling good", "busy week", "visited grandkids",
                 "garden is doing well"]
NEUTRAL_NOTE_RATE = 0.05
FALSE_ALARM_NOTE_RATE = 0.02  # a "bad" note on a month with no actual dip


def curve(u, scenario, rng):
    """Fraction of the way from one anchor to the next at relative time u in [0, 1]."""
    if scenario in ("stable", "slow"):
        return u
    center = rng.uniform(0.2, 0.8)
    steep = rng.uniform(12, 25) if scenario == "rapid" else rng.uniform(6, 12)
    lo, hi = 1 / (1 + np.exp(steep * center)), 1 / (1 + np.exp(-steep * (1 - center)))
    return (1 / (1 + np.exp(-steep * (u - center))) - lo) / (hi - lo)


def practice_gain(k, n_prior, dementia_p, strength):
    """Practice boost (points) on item k at a check-in with n_prior earlier check-ins.

    Shape: gains are largest over the first few tests and level off (Goldberg et al. 2015; Bartels
    et al. 2010), modeled as plateau * (1 - exp(-n_prior / tau)).
    Size: plateau = 0.50 SD of the real HRS score, between Goldberg et al. 2015 (0.25 SD for older
    unimpaired adults tested 3 times in 6-12 months) and Gross et al. 2015 (0.60 SD in WHICAP). tau
    puts the gain at 0.25 SD by the 3rd test, matching Goldberg. Our monthly lists rotate through 4
    alternate forms, which Goldberg notes reduces but does not remove practice effects.
    Impairment: practice effects are smaller with impairment and largely absent in dementia
    (Duff et al. 2011; Hassenstab et al. 2015; Duff et al. 2025). No paper gives a formula, so we
    scale by (1 - true dementia probability)^2: ~0.9 when healthy, ~0.25 at p = 0.5, ~0.1 at p = 0.7.
    The current month's true probability is used, so a patient who declines loses earlier gains.
    Not modeled: loss of gains after long breaks (Wilks et al. 2025) -- our check-ins have no gaps.
    """
    plateau = PRACTICE_PLATEAU_SD * ITEM_SD[k]
    return plateau * (1 - np.exp(-n_prior / PRACTICE_TAU)) * (1 - dementia_p) ** 2 * strength


def month_of(row):
    m = row["iwendm"] if 1 <= row["iwendm"] <= 12 else 6
    y = row["iwendy"] if row["iwendy"] > 1900 else row["year"]
    return int(y) * 12 + int(m) - 1


def true_trajectory(anchors, scenario, rng):
    """Monthly true values for every tracked item, from the first to the last anchor."""
    t = anchors["t"].to_numpy()
    grid = np.arange(t[0], t[-1] + 1)
    out = {"t": grid}
    seg = np.searchsorted(t, grid, side="right") - 1
    seg = np.clip(seg, 0, len(t) - 2)
    u = (grid - t[seg]) / np.maximum(t[seg + 1] - t[seg], 1)
    f = np.empty_like(u, dtype=float)
    for s in range(len(t) - 1):
        m = seg == s
        f[m] = curve(u[m], scenario, rng)
    for k in list(COUNT_ITEMS) + BINARY_ITEMS + ADL_ITEMS + ["age"]:
        v = anchors[k].to_numpy(dtype=float)
        out[k] = v[seg] + (v[seg + 1] - v[seg]) * (u if k == "age" else f)
    return pd.DataFrame(out)


def hurd_inputs(cur, lag, static):
    x = {k: cur[k] for k in ["adl", "iadl", "bwc1", "ser7", "scis", "cact", "pres", "iword", "dword"]}
    x["date_recall"] = cur[["mo", "dy", "yr", "dw"]].sum(axis=1)
    lag_dr = lag[["mo", "dy", "yr", "dw"]].sum(axis=1)
    for k in CHANGE_ITEMS:
        x[f"{k}_ch"] = x[k] - (lag_dr if k == "date_recall" else lag[k]).to_numpy()
    age = cur["age"].to_numpy()
    x.update(age75=((age >= 75) & (age < 80)) * 1.0, age80=((age >= 80) & (age < 85)) * 1.0,
             age85=((age >= 85) & (age < 90)) * 1.0, age90=(age >= 90) * 1.0)
    x.update(static)
    return x


def build_patient(pid, sel, waves, rng):
    w = waves.copy()
    w["t"] = w.apply(month_of, axis=1)
    lv = level_inputs(w)
    w = w.assign(adl=lv["adl"], iadl=lv["iadl"], bwc1=lv["bwc1"], iword=lv["iword"],
                 dword=lv["dword"], age=w["agey_e"])
    w["vp"] = w["vp"].where(w["vp"].isin([0, 1]), w["pres"])
    need = list(COUNT_ITEMS) + BINARY_ITEMS + ADL_ITEMS + ["age"]
    w = w[(w["proxy"] == 0) & w[need].notna().all(axis=1) & (w["year"] <= sel["last_year"])]
    w = w.sort_values("t").drop_duplicates("t")
    before = w[w["year"] < sel["first_year"]].tail(1)  # previous interview, for the first lag
    labeled = w[w["year"] >= sel["first_year"]]
    anchors = pd.concat([before, labeled])
    if len(labeled) < 2:
        return None, None  # too few complete real interviews to fill between (rare: missing quiz items)

    traj = true_trajectory(anchors, sel["scenario"], rng)
    first_t = labeled["t"].iloc[0]
    cur = traj[traj["t"] >= first_t].reset_index(drop=True)

    # Lag values: previous real interview at anchors, otherwise 24 months earlier
    idx = traj.set_index("t")
    lag_t = np.maximum(cur["t"] - LAG_MONTHS, traj["t"].iloc[0])
    anchor_ts = anchors["t"].to_numpy()
    is_anchor = cur["t"].isin(labeled["t"]).to_numpy()
    for i in np.where(is_anchor)[0]:
        lag_t.iloc[i] = anchor_ts[np.searchsorted(anchor_ts, cur["t"].iloc[i]) - 1]
    lag = idx.loc[lag_t].reset_index(drop=True)

    static = {"hsged": float(sel["raedegrm"] in (1, 2, 3)), "gths": float(sel["raedegrm"] in (4, 5, 6, 7, 8)),
              "female": float(sel["rasex"] == 2)}
    gold_p = hurd_probability(hurd_inputs(cur, lag, static))
    gold_dem = hurd_label(gold_p, [sel["raceeth"]] * len(cur))

    real_p = labeled.set_index("t")["hurd_p"]
    practice_strength = rng.uniform(*PRACTICE_STRENGTH)
    rows = []
    for i, r in cur.iterrows():
        t = int(r["t"])
        date = dt.date(t // 12, t % 12 + 1, int(rng.integers(1, 29)))
        key = answer_key(date, i)
        bad = rng.random() < BAD_MONTH_RATE
        obs = {}
        for k, hi in COUNT_ITEMS.items():
            practice = practice_gain(k, i, gold_p[i], practice_strength) if k in PRACTICE_ITEMS else 0.0
            v = r[k] + practice + rng.normal(0, NOISE_SD[k]) - (2 if bad and k != "ser7" else 0)
            obs[k] = int(np.clip(np.rint(v), 0, hi))
        for k in ["mo", "dy", "yr", "dw", "scis", "cact", "pres", "vp"]:
            obs[k] = int(rng.random() < r[k])
        if bad:
            obs[str(rng.choice(["mo", "dy", "dw"]))] = 0
        obs["bwc20"] = 2 if rng.random() < r["bwc1"] else int(rng.random() < 0.5)

        ans = simulate_answers(rng, key, obs)
        scored = score_answers(key, ans)
        assert scored == obs, (pid, i, scored, obs)

        if bad:
            note = str(rng.choice(BAD_NOTES))
        elif rng.random() < FALSE_ALARM_NOTE_RATE:
            note = str(rng.choice(BAD_NOTES))
        elif rng.random() < NEUTRAL_NOTE_RATE:
            note = str(rng.choice(NEUTRAL_NOTES))
        else:
            note = ""
        rows.append({
            "patient_id": pid, "month": i, "date": date.isoformat(), "is_real_wave": bool(is_anchor[i]),
            "note": note, "answers": json.dumps(ans), "answer_key": json.dumps(key),
            **{f"score_{k}": v for k, v in scored.items()},
            "gold_p": float(gold_p[i]), "gold_dementia": int(gold_dem[i]),
            "real_hurd_p": float(real_p.get(t, np.nan)), "bad_month": bad,
        })
    return rows, practice_strength


def main():
    waves = pd.read_csv(ROOT / "data/processed/patient_waves.csv", dtype={"hhid": str, "pn": str})
    sel = pd.read_csv(ROOT / "data/processed/selected_patients.csv", dtype={"hhid": str, "pn": str})
    bg = waves.drop_duplicates(["hhid", "pn"])[["hhid", "pn", "rasex", "raedegrm", "rahispan", "raracem", "rabyear"]]
    bg = bg.assign(raceeth=raceeth(bg))
    sel = sel.merge(bg, on=["hhid", "pn"], how="left")
    by_person = {k: g for k, g in waves.groupby(["hhid", "pn"])}
    real = waves[(waves["proxy"] == 0) & waves["hurd_p"].notna()]
    ITEM_SD.update({"iword": real["imrc"].std(), "dword": real["dlrc"].std(), "ser7": real["ser7"].std()})
    print("real HRS SDs used for practice effect:", {k: round(v, 2) for k, v in ITEM_SD.items()})

    out = ROOT / "data/synthetic"
    out.mkdir(parents=True, exist_ok=True)
    old = out / "checkins.csv"
    if old.exists():
        old.unlink()  # replaced by one compressed file per scenario

    patients, total, skipped = [], 0, []
    # One gzip CSV per scenario keeps each file under GitHub's 100 MB limit.
    for scen, group in sel.groupby("scenario", sort=True):
        path = out / f"checkins_{scen}.csv.gz"
        first = True
        for _, s in group.iterrows():
            # Seed per patient, so a patient's data doesn't depend on who else was generated
            rng = np.random.default_rng([SEED, int(s["patient_id"][1:])])
            rows, ps = build_patient(s["patient_id"], s, by_person[(s["hhid"], s["pn"])], rng)
            if rows is None:
                skipped.append(s["patient_id"])
                continue
            pd.DataFrame(rows).to_csv(path, mode="wt" if first else "at", header=first,
                                      index=False, compression="gzip")
            first = False
            total += len(rows)
            patients.append({
                "patient_id": s["patient_id"], "scenario": s["scenario"], "history": s["history"],
                "balanced": bool(s["balanced"]), "eval_subset": bool(s["eval_subset"]),
                "n_real_waves": s["n_waves"], "n_months": len(rows), "birth_year": int(s["rabyear"]),
                "sex": "female" if s["rasex"] == 2 else "male",
                "education": "less than HS" if s["raedegrm"] == 0 else "HS/GED" if s["raedegrm"] in (1, 2, 3) else "more than HS",
                "raceeth": s["raceeth"], "practice_strength": round(ps, 3),
            })
        print(f"  {scen}: {len(group)} patients -> {path.relative_to(ROOT)}")

    pd.DataFrame(patients).to_csv(out / "patients.csv", index=False)
    print(f"skipped {len(skipped)} patients with fewer than 2 complete real interviews: {skipped}")
    print(f"wrote {total:,} monthly check-ins for {len(patients)} patients "
          f"(every check-in re-scored by the scorer and matched)")

if __name__ == "__main__":
    main()
