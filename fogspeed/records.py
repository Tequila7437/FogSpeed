"""Reader for recorded simulator outputs. No model or camera data needed."""

import csv
import gzip
import json
import math
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Optional, Tuple

RESULTS = Path(__file__).resolve().parents[1] / "results"


@dataclass(frozen=True)
class Run:
    id: str
    suite: str
    policy: str
    street: str
    kind: str
    fog: str
    seed: str
    arm: str
    outcome: str
    path_ok: bool
    dt: float
    first_report: Optional[int]
    speed: Tuple[float, ...]
    gap: Tuple[float, ...] = ()
    end: Tuple[float, ...] = ()

    @property
    def visibility(self):
        return None if self.fog == "clear" else int(self.fog.lstrip("SLF"))

    @property
    def pair(self):
        return self.street, self.kind, self.fog, self.seed

    @property
    def empty(self):
        return self.kind == "nl" and self.street != "scene-0411"

    @property
    def collision(self):
        return self.outcome == "collision_lead"

    @property
    def lateral(self):
        return self.outcome in ("off_route", "collision_background")

    def times(self):
        # Match the simulator's repeated addition at window boundaries.
        elapsed = 0.0
        for _ in self.speed:
            yield elapsed
            elapsed += self.dt


def runs(directory=RESULTS):
    """Join row and trace by ID, checking coverage, time base and data shape."""
    directory = Path(directory)
    with (
        (directory / "runs.csv").open(encoding="utf8", newline="") as manifest,
        gzip.open(directory / "series.jsonl.gz", "rt", encoding="utf8") as traces,
    ):
        for i, (row, line) in enumerate(zip_longest(csv.DictReader(manifest), traces), 1):
            if row is None or line is None:
                raise ValueError("Manifest and series have different lengths")
            series = json.loads(line)
            n = int(row.pop("samples"))
            if row["id"] != f"{i:04d}" or series["id"] != row["id"]:
                raise ValueError(f"Missing or misaligned run at row {i}")
            v = tuple(series["v"])
            gap = tuple(series.get("gap", ()))
            end = tuple(series.get("end", ()))
            stopped = row["kind"] == "st"
            if (
                n <= 0
                or len(v) != n
                or len(gap) != (n if stopped else 0)
                or len(end) != (2 if stopped else 0)
                or row["kind"] not in ("st", "nl")
                or row["path_ok"] not in ("0", "1")
                or float(row["dt"]) != 0.1
                or not all(math.isfinite(x) and x >= 0 for x in (*v, *gap, *end))
            ):
                raise ValueError(f"Invalid trace at row {i}")
            report = row.pop("first_report")
            if report and not (stopped and 0 <= int(report) < n):
                raise ValueError(f"Invalid report index at row {i}")
            path_ok = row.pop("path_ok") == "1"
            dt = float(row.pop("dt"))
            yield Run(
                **row,
                path_ok=path_ok,
                dt=dt,
                first_report=int(report) if report else None,
                speed=v,
                gap=gap,
                end=end,
            )


def chamber(directory=RESULTS):
    with (Path(directory) / "chamber.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))
