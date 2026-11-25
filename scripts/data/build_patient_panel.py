"""Step 1: merge each patient's records into one long table (one row per person per HRS wave).

Reads (never modifies) data/raw/:
  - RAND HRS 1992-2022: demographics, cognition items, ADL/IADL, age, interview date
  - Gianattasio-Power: real Modified Hurd probability + yes/no dementia label

Writes: data/processed/patient_waves.csv

Only waves 1994-2020 are kept (1994/1996 are needed for the "change since last wave"
terms in 1998). Web-mode interviews in 2018/2020 are dropped (Gianattasio-Power doesn't
score them); the phone/face-to-face ("p") items are used for waves 14+.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAND = ROOT / "data/raw/rand_hrs/randhrs1992_2022v2.dta"
GP = ROOT / "data/raw/gianattasio_power/hrsdementia_2024_1217.sas7bdat"
OUT = ROOT / "data/processed/patient_waves.csv"

WAVES = {w: 1992 + 2 * (w - 1) for w in range(2, 16)}  # wave 2 = 1994 ... wave 15 = 2020

# Quiz items used by the Modified Hurd model (RAND names; waves 14+ add a "p" suffix)
ITEMS = ["mo", "dy", "yr", "dw", "bwc20", "ser7", "cact", "scis", "pres", "vp", "imrc", "dlrc"]
OTHER = ["proxy", "agey_e", "adl5a", "iadl5a", "iwendy", "iwendm", "cogmode"]
BACKGROUND = ["hhid", "pn", "rasex", "raedegrm", "rahispan", "raracem", "rabyear"]


def rand_name(w, item):
    if item == "imrc" and w == 2:
        return "r2aimr10"
    if item == "dlrc" and w == 2:
        return "r2adlr10"
    if item in ITEMS and w >= 14:
        return f"r{w}{item}p"
    return f"r{w}{item}"


def load_rand():
    available = set(pd.read_stata(RAND, iterator=True).variable_labels())
    cols = list(BACKGROUND)
    for w in WAVES:
        cols += [rand_name(w, i) for i in ITEMS + OTHER] + [f"inw{w}"]
    cols = [c for c in cols if c in available]
    # The file is 1.7 GB with ~22k columns: read in row chunks and keep only our columns
    # so memory stays low (pd.read_stata(columns=...) still loads every column first).
    chunks = []
    with pd.read_stata(RAND, chunksize=2000, convert_categoricals=False) as reader:
        for chunk in reader:
            chunks.append(chunk[cols])
    return pd.concat(chunks, ignore_index=True)


def to_long(wide):
    rows = []
    for w, year in WAVES.items():
        part = wide[BACKGROUND].copy()
        part["wave"], part["year"] = w, year
        part["in_wave"] = wide.get(f"inw{w}")
        for i in ITEMS + OTHER:
            c = rand_name(w, i)
            part[i] = wide[c] if c in wide else np.nan
        rows.append(part)
    df = pd.concat(rows, ignore_index=True)
    return df[df["in_wave"] == 1].drop(columns="in_wave")


def main():
    wide = load_rand()
    df = to_long(wide)

    # Waves 14+ split cognition by mode; 2 = web. Gianattasio-Power omits web respondents.
    df = df[~((df["wave"] >= 14) & (df["cogmode"] == 2))]

    gp = pd.read_sas(GP, encoding="latin-1")
    gp = gp.rename(columns={"HHID": "hhid", "PN": "pn"})
    gp["year"] = gp["HRS_year"].astype(int)
    gp = gp[["hhid", "pn", "year", "hurd_p", "hurd_dem"]]

    df = df.merge(gp, on=["hhid", "pn", "year"], how="left")
    df = df.sort_values(["hhid", "pn", "year"]).reset_index(drop=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    n_people = df.groupby(["hhid", "pn"]).ngroups
    print(f"wrote {OUT.relative_to(ROOT)}: {len(df):,} person-waves, {n_people:,} people, "
          f"{df['hurd_p'].notna().sum():,} with a real Hurd label")


if __name__ == "__main__":
    main()
