"""Quick checks for the simulated clinician. Run: python3 tests/test_clinician.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clinician import clinician_feedback as fb, matched_error_rate  # noqa: E402

W = "nh_white"  # cutoff 0.19, so 0.19-0.29 is borderline with margin 0.10


def test_perfect():
    assert fb(True, 1) == "confirm"     # right flag
    assert fb(True, 0) == "dismiss"     # false alarm
    assert fb(False, 0) == "confirm"    # right not to flag
    assert fb(False, 1) == "dismiss"    # missed dementia


def test_noisy_rate():
    rng = np.random.default_rng(0)
    wrong = sum(fb(True, 1, condition="noisy", error_rate=0.1, rng=rng) == "dismiss" for _ in range(20000))
    assert abs(wrong / 20000 - 0.1) < 0.01


def test_biased():
    # borderline dementia (p = 0.22): clinician says no dementia
    assert fb(True, 1, 0.22, W, "biased") == "dismiss"
    assert fb(False, 1, 0.22, W, "biased") == "confirm"
    # clear dementia (p = 0.60): answered correctly
    assert fb(True, 1, 0.60, W, "biased") == "confirm"
    assert fb(False, 1, 0.60, W, "biased") == "dismiss"
    # no dementia: answered correctly
    assert fb(True, 0, 0.05, W, "biased") == "dismiss"
    assert fb(False, 0, 0.05, W, "biased") == "confirm"
    # cutoff depends on race/ethnicity: 0.30 is borderline for hispanic (0.27) but not white (0.19)
    assert fb(True, 1, 0.30, "hispanic", "biased") == "dismiss"
    assert fb(True, 1, 0.30, W, "biased") == "confirm"


def test_matched_error_rate():
    rate = matched_error_rate([1, 1, 0, 0], [0.22, 0.60, 0.05, 0.10], [W] * 4)
    assert rate == 0.25  # 1 of 4 check-ins is borderline dementia


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
