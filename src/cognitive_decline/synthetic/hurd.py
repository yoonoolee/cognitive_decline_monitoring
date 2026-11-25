"""Modified Hurd dementia model (self-respondent version), ported from the authors' SAS code.

Source: github.com/powerepilab/AD_Algorithm_Development
  - "2. Apply new algorithms for dementia classifications_20241217.sas" (formula)
  - "Model Coefficients_2019_0311.xlsx", sheet Hurd_s (coefficients below)

p(dementia) = Phi(cut1 - x.beta), an ordered-probit model.
"Change" terms (..._ch) = current value minus the value at the previous interview.
Only the self-respondent model is ported: our simulated patients take the quiz themselves.
"""
import numpy as np
from scipy.stats import norm

CUT1 = 0.274284

COEF = {
    "age75": -0.280833, "age80": -0.570433, "age85": -0.7262, "age90": -0.892241,
    "hsged": -0.332408, "gths": -0.325079, "female": -0.041274,
    "adl": 0.04615, "iadl": -0.195394, "adl_ch": -0.061182, "iadl_ch": 0.077345,
    "date_recall": 0.313634, "bwc1": -0.320883, "ser7": 0.166702,
    "scis": -0.783477, "cact": -0.055313, "pres": 0.488335,
    "iword": 0.18467, "dword": 0.261519,
    "date_recall_ch": -0.049747, "bwc1_ch": 0.292643, "ser7_ch": -0.033331,
    "scis_ch": 0.397696, "cact_ch": 0.393001, "pres_ch": -0.123196,
    "iword_ch": -0.042642, "dword_ch": -0.085841,
}

# Quiz items whose change since the previous interview enters the model
CHANGE_ITEMS = ["adl", "iadl", "date_recall", "bwc1", "ser7", "scis", "cact", "pres", "iword", "dword"]

# Race/ethnicity-specific cutoffs on p for the yes/no label (race is not a model input)
CUTOFFS = {"nh_white": 0.19, "nh_black": 0.25, "hispanic": 0.27}


def age_dummies(age):
    age = np.asarray(age, dtype=float)
    return {
        "age75": ((age >= 75) & (age < 80)).astype(float),
        "age80": ((age >= 80) & (age < 85)).astype(float),
        "age85": ((age >= 85) & (age < 90)).astype(float),
        "age90": (age >= 90).astype(float),
    }


def raceeth(df):
    """Race/ethnicity group used for the cutoff, from RAND rahispan/raracem."""
    out = np.full(len(df), None, dtype=object)
    hisp = df["rahispan"].to_numpy() == 1
    out[(~hisp) & (df["raracem"].to_numpy() == 1)] = "nh_white"
    out[(~hisp) & (df["raracem"].to_numpy() == 2)] = "nh_black"
    out[hisp] = "hispanic"
    return out


def level_inputs(df):
    """Hurd level inputs from RAND-style columns (one row per person-wave or person-month).

    Expects: agey_e, raedegrm, rasex, adl5a, iadl5a, mo, dy, yr, dw, bwc20, ser7, scis, cact, pres, imrc, dlrc.
    """
    out = df[["hhid", "pn"]].copy()
    for k, v in age_dummies(df["agey_e"]).items():
        out[k] = v
    edu = df["raedegrm"]
    out["hsged"] = edu.isin([1, 2, 3]).astype(float).where(edu.notna())
    out["gths"] = edu.isin([4, 5, 6, 7, 8]).astype(float).where(edu.notna())
    out["female"] = (df["rasex"] == 2).astype(float).where(df["rasex"].notna())
    out["adl"] = df["adl5a"].where(df["adl5a"].between(0, 5))
    out["iadl"] = df["iadl5a"].where(df["iadl5a"].between(0, 5))
    out["date_recall"] = df[["mo", "dy", "yr", "dw"]].sum(axis=1, min_count=4)
    out["bwc1"] = (df["bwc20"] == 2).astype(float).where(df["bwc20"].between(0, 2))
    out["ser7"] = df["ser7"].where(df["ser7"].between(0, 5))
    for k in ["scis", "cact", "pres"]:
        out[k] = df[k].where(df[k].isin([0, 1]))
    out["iword"] = df["imrc"].where(df["imrc"].between(0, 10))
    out["dword"] = df["dlrc"].where(df["dlrc"].between(0, 10))
    return out


def add_wave_changes(levels):
    """Change since the last interview with a non-missing value (the authors' rule, no lookback limit).

    `levels` must be sorted by person then time and contain hhid, pn and the CHANGE_ITEMS.
    """
    out = levels.copy()
    keys = [out["hhid"], out["pn"]]
    for k in CHANGE_ITEMS:
        prev = out.groupby(keys, sort=False)[k].shift(1)
        prev = prev.groupby(keys, sort=False).ffill()
        out[f"{k}_ch"] = out[k] - prev
    return out


def hurd_probability(x):
    """x: dict-like (or DataFrame) with every key in COEF. Returns p(dementia); NaN if any input missing."""
    xb = sum(COEF[k] * np.asarray(x[k], dtype=float) for k in COEF)
    return norm.cdf(CUT1 - xb)


def hurd_label(p, raceeth):
    """Yes/no dementia using the race/ethnicity-specific cutoff (NaN where p or race is missing)."""
    p = np.asarray(p, dtype=float)
    cut = np.array([CUTOFFS.get(r, np.nan) for r in np.asarray(raceeth)], dtype=float)
    out = np.where(p > cut, 1.0, 0.0)
    return np.where(np.isnan(p) | np.isnan(cut), np.nan, out)
