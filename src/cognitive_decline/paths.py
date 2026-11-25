"""Repository folders, in one place. Every module reads and writes data through these."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SYNTH = DATA / "synthetic"
SPLITS = DATA / "splits"
EVALS = DATA / "evals"
