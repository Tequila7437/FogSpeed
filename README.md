# FogSpeed

**Risk-Aware Perception in Fog: From Sight Distance to Speed Selection for Intelligent Transportation Systems**

Hongsen Cao, Pak Hung Chan, Mona Jaber and Valentina Donzella · Queen Mary University of London

By the time a camera detects a stopped car in fog, the approaching vehicle may already be too close to stop. FogSpeed uses the available sight distance to slow the automated vehicle before detection. It also recommends a speed for the drivers behind it, accounting for how far they can see and how quickly they react.

**16,784 simulated drives · 4 driving policies · 64,000 approach and platoon pairs**

<p align="center">
  <img src="assets/replay.gif" width="840" alt="Two Alpamayo 1.5 runs on the same street at 20 m visibility. The upper vehicle collides with the stopped car. The lower vehicle slows before detection and stops clear.">
</p>

At 20 m visibility, the detector in the upper run reports the car with **8.27 m** left. Braking takes **9.66 m**. In the lower run, FogSpeed has already slowed the vehicle. The vehicle needs **2.94 m** to brake and has **7.91 m** available.

## When should the drivers behind slow down?

We held the automated vehicle’s trajectory fixed and varied when the ten following drivers acted on the same advice. Waiting for the first detection report led to rear-end collisions in **6,556 of 37,000 replays (17.7%)**. Acting at fog entry reduced that count to **351 (0.9%)**.

<p align="center">
  <img src="assets/offset.svg" width="650" alt="Safe platoon stops with FogSpeed and a standard stopping rule. Acting at the first report gives 47.6% success with FogSpeed. Acting three seconds before image capture gives 52.5%, and six seconds before gives 55.9%.">
</p>

Time zero marks the image that first reveals the stopped car to the detector. The report arrives 0.7 seconds later. In **4,364 of the 6,556 replays** with a collision, the vehicles had already made contact by time zero.

A safe platoon stop requires the automated vehicle to stop safely and all ten drivers to avoid a collision. We count all **320 approaches × 200 platoons** when measuring success. The 185 approaches in which the automated vehicle stopped safely yielded the 37,000 replays used to measure rear-end collisions.

| Action time | FogSpeed | Standard |
|---|---:|---:|
| First report | 47.6% | 41.8% |
| Image capture | 48.8% | 42.6% |
| 3 s before capture | 52.5% | 45.8% |
| Fog entry | **57.3%** | **48.7%** |

The standard stopping rule allows 2.5 seconds to react and assumes braking at 3.4 m/s². With advice at fog entry, drivers traveled 35.53 m on average in the first eight seconds with FogSpeed and 42.67 m with the standard rule.

## Driving results across four policies

Calibrating simulated fog against fog chamber recordings reduced the median sight-distance error from **55.4% to 26.7%**. We tested Alpamayo 1.5, UniAD, Latent TransFuser (LTF) and DrivoR in 4,196 closed-loop simulations per policy.

Each arrow shows the change from the original policy to the same policy with FogSpeed. For each policy, we counted speed and steering failures in 90 empty-street tests and crashes in 80 approaches to a stopped car.

| Policy | Speed | Steering | Crashes |
|---|---:|---:|---:|
| Alpamayo 1.5 | 71 → 1 | 13 → 24 | 25 → 0 |
| UniAD | 63 → 0 | 37 → 36 | 0 → 0 |
| LTF | 19 → 2 | 53 → 63 | 4 → 0 |
| DrivoR | 55 → 4 | 2 → 14 | 16 → 0 |
| **Total** | **208 → 7 of 360** | **105 → 137 of 360** | **45 → 0 of 320** |

A speed failure means driving too fast for the available sight distance or stopping needlessly. The safety layer leaves steering to each policy. Steering failures increased for three of the four policies.

The matched driving tests used three cameras at 10 Hz without delay. The platoon tests used one camera at 2 Hz with a 0.7-second delay. For the platoon tests, FogSpeed also limited the planned path to the distance the vehicle would travel under immediate braking.

## Run locally

Open `docs/index.html` in a browser for offline playback. To analyze the recorded results on a CPU, run these commands from the project root with Python 3.10 or later.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements/render.txt
python3 -m fogspeed
```

Run `python3 -m fogspeed.timing_curve` to compare two speed rules at 107 action times. Run `python3 -m unittest discover -s tests` to check the analysis.

## Project files

| Directory | Contents |
|---|---|
| `fogspeed/` | Speed control, traffic simulation and analysis |
| `experiments/` | Policy interfaces, simulator clients and experiment scripts |
| `configs/` | Run settings and input manifests |
| `results/` | Recorded drives, detector outputs and platoon outcomes |
| `visuals/` | Scripts that build the figures and offline viewer |
| `assets/` and `docs/` | Figures, animation and interactive results |
| `guides/` | Reproduction steps, metric definitions and data sources |
| `requirements/` and `tests/` | Dependencies and tests |

Use `guides/REPRODUCE.md` to rebuild the figures and `guides/EXPERIMENTS.md` to run new drives. `guides/SOURCES.md` lists the datasets, model weights and licenses.

## Acknowledgments

We thank Cerema and the ROADVIEW team for the REHEARSE fog chamber recordings. We thank the teams behind the Pixel-Accurate Depth Benchmark, Seeing Through Fog, ACDC and the Zenseact Open Dataset for sharing their fog data.

We also thank the providers of nuScenes, NVIDIA PhysicalAI Autonomous Vehicles, PandaSet, the Waymo Open Dataset, KITTI-360, nuPlan and 3DRealCar for sharing their data, and XDimLab for the HUGSIM street reconstructions.
