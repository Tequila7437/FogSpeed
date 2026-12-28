import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def fid_of(rec, i):
    return rec.replace("03_car/", "").replace("/", "_") + f"__{i:05d}"
