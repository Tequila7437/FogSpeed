# Reproducing the results

[Project](../README.md) · [Metrics](RESULTS.md) · [GPU experiments](EXPERIMENTS.md)

Run the commands from the repository root. The default analysis reads the observations in [`results/`](../results/) and requires Python 3.10 or later.

On Linux, run `sha256sum -c SHA256SUMS` to verify the recorded results and experiment configurations before running the analysis.

## Closed-loop driving

```bash
python3 -m fogspeed
python3 -m fogspeed.check
python3 -m fogspeed.attribution
python3 -m fogspeed.followers
python3 -m unittest discover -s tests -v
```

| Command | Output |
|---|---|
| `fogspeed` | The safe speeds and controller targets, chamber comparisons, policy failures by visibility, intervention counts, transfer results and a paired sign test |
| `fogspeed.check` | Replay of 21,173 controller updates across 180 runs, including speed commands, braking and stop latches |
| `fogspeed.attribution` | The contributions of image and pose history at one junction, followed by planned acceleration changes on recorded clips and reconstructed streets |
| `fogspeed.followers` | The mean conflict rate behind each type of leader at 20 m visibility |

The simulator updates the vehicle at 10 Hz. To inspect the braking margin at the first report for the example in the README, run

```bash
python3 - <<'PY'
from fogspeed import braking_distance
from fogspeed.records import runs

for r in runs():
    if r.id in {"0732", "1284"}:
        k = r.first_report
        need = braking_distance(r.speed[k])
        print(r.id, r.arm, f"first report at {k*r.dt:.1f} s",
              f"gap {r.gap[k]:.2f} m", f"braking distance {need:.2f} m")
PY
```

Run `1284` uses the observer alone and run `0732` adds speed adaptation. The time of first detection can differ because the two vehicles approach the stopped car at different speeds.

## Sight-distance fits, rendering and follower simulation

Install the numerical dependencies in a Python environment of your choice. The following commands run the six fits, repeat the follower simulations and enable the numerical tests.

```bash
python3 -m pip install -r requirements/render.txt
python3 -m fogspeed.sight
python3 -m fogspeed.followers --simulate
python3 -m unittest discover -s tests -v
```

The [single-frame renderer](../fogspeed/render.py) accepts an RGB image with eight bits per channel and a depth map in metres. This example constructs a depth ramp and verifies that changing the noise seed changes the output.

```python
import numpy as np
from fogspeed.render import render

rgb = np.full((90, 160, 3), 55, dtype=np.uint8)
depth = np.broadcast_to(np.linspace(1, 60, 160), rgb.shape[:2])
conventional = render(rgb, depth, 20, calibrated=False)
calibrated = render(rgb, depth, 20, seed=11)
assert not np.array_equal(calibrated, render(rgb, depth, 20, seed=12))
```

The renderer applies JPEG compression at quality 75 before adding fluctuations. Set `jpeg=0` to disable compression. The tuple of run seed, camera and step determines the noise field.

## Figures and interactive page

```bash
python3 visuals/plots.py
python3 visuals/replay.py
```

These commands rebuild the three vector plots and the self-contained [interactive page](../docs/index.html). The page works from disk and makes no data requests.

```bash
python3 -m pip install -r requirements/visuals.txt
python3 -m playwright install chromium
python3 visuals/check_replay.py
python3 visuals/replay.py --gif
```

The browser check compares every embedded record with the CSV and time series. It exercises the selectors, playback controls and labels at widths of 320, 390, 768 and 1,200 pixels. The GIF shows all 129 states of the example pair and pauses at both reports. Installing `gifsicle` enables lossless optimization after encoding.

## Scope of the checks

The local tests exercise the equations on synthetic inputs, the controller on recorded queries, the command-line parsers on the full job list and the simulator interface with a test process. Rendering and fitting tests run when the numerical dependencies are available. To run the policies with fresh images and weights, follow the [experiment guide](EXPERIMENTS.md).
