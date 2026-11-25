"""Step 3 check: does our Python port of Modified Hurd reproduce the real hurd_p at real HRS waves?

Reads data/processed/patient_waves.csv (from build_patient_panel.py). Prints agreement stats.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hurd import add_wave_changes, hurd_label, hurd_probability, level_inputs, raceeth  # noqa: E402


def main():
    df = pd.read_csv(ROOT / "data/processed/patient_waves.csv", dtype={"hhid": str, "pn": str})
    df = df.sort_values(["hhid", "pn", "year"]).reset_index(drop=True)

    x = add_wave_changes(level_inputs(df))
    df["our_p"] = hurd_probability(x)
    df["our_dem"] = hurd_label(df["our_p"], raceeth(df))

    real = df[(df["proxy"] == 0) & df["hurd_p"].notna()]
    both = real[real["our_p"].notna()]
    diff = (both["our_p"] - both["hurd_p"]).abs()
    print(f"self-respondent waves with a real Hurd p: {len(real):,}")
    print(f"  we could compute p for:               {len(both):,} ({len(both)/len(real):.1%})")
    print(f"  |our p - real p| < 0.001:             {(diff < 1e-3).mean():.1%}")
    print(f"  |our p - real p| < 0.01:              {(diff < 1e-2).mean():.1%}")
    print(f"  median abs diff:                      {diff.median():.5f}")
    print(f"  yes/no label agreement:               {(both['our_dem'] == both['hurd_dem']).mean():.2%}")
    print(f"  correlation:                          {np.corrcoef(both['our_p'], both['hurd_p'])[0, 1]:.4f}")


if __name__ == "__main__":
    main()
