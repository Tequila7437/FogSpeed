# FogSpeed

**Risk-aware speed selection for end-to-end driving in fog**

[Replay 80 approaches](https://tequila7437.github.io/FogSpeed/#braking) · [Explore empty streets](https://tequila7437.github.io/FogSpeed/#speed) · [Compare fog models](https://tequila7437.github.io/FogSpeed/#calibration) · [Reproduce the study](guides/REPRODUCE.md)

[![Two recorded runs on the same street. The upper vehicle collides with a stopped car. The lower vehicle slows before detection and stops with a gap.](assets/replay.gif)](https://tequila7437.github.io/FogSpeed/#0732)

On this street, the observer first reports the stopped car **8.27 m** ahead. At 7.61 m/s the vehicle needs **9.66 m** to stop, even if it brakes immediately at 3 m/s². The safety layer slows the vehicle before detection. At the first report in the paired run, the vehicle needs **2.94 m** to stop and has **7.91 m** available.

The animation maps recorded speeds and clearances onto a straight road. [Open runs 1284 and 0732](https://tequila7437.github.io/FogSpeed/#0732) to step through the approach or jump to either report.

## Reproduce the results

The main counts, command replay and input swaps run on a CPU with Python 3.10 or later. They use the numerical records in this repository.

```bash
git clone https://github.com/Tequila7437/FogSpeed.git
cd FogSpeed
python3 -m fogspeed
python3 -m fogspeed.check
python3 -m fogspeed.attribution
python3 -m unittest discover -s tests
```

Open [`docs/index.html`](docs/index.html) from a local copy for the offline version of all three interactive views.

| Task | Start here |
|---|---|
| Inspect the 4,058 simulations | [Run index](results/runs.csv) · [Metrics and data fields](guides/RESULTS.md) |
| Refit sight distance or reproduce the figures | [CPU instructions](guides/REPRODUCE.md) · [Plotting code](visuals/) |
| Run a policy or train an encoder | [Simulator and training instructions](guides/EXPERIMENTS.md) · [Job configurations](configs/) |
| Obtain data and model weights | [Sources and acknowledgments](guides/SOURCES.md) · [File checksums](configs/assets.csv) |

## Speed before detection

We tested Alpamayo 1.5, Unified Autonomous Driving (UniAD) and Latent TransFuser (LTF) on 21 reconstructed streets. The safety layer adjusts the speed input of each policy using a target derived from sight distance. An independent observer triggers braking when it detects a car ahead.

[![Failure counts for Alpamayo 1.5 on nine empty streets and ten streets with a stopped car.](assets/failures.svg)](https://tequila7437.github.io/FogSpeed/#braking)

The original policy collided with the stopped car in **25 of 80 tests**. Adding a three-camera observer at 10 Hz reduced the count to **11**. Adapting speed before detection reduced it to **0**. With a real-time observer using one camera at 2 Hz and a 0.7 s delay, the layer recorded **3 collisions in 80 tests**.

On empty streets the layer reduced speed failures from **71 to 1 in 90 runs**. Lateral failures rose from 13 to 24.

## Two ways to fail on an empty street

At the same visibility, Alpamayo 1.5 can slow to a stop or keep driving too fast. Swapping images and motion histories at one junction attributed 79% of the gap in planned acceleration between fast and slow runs to motion history.

[![Eighteen speed traces per configuration. The orange dashed line marks the 5.84 m/s evaluation threshold.](assets/speeds.svg)](https://tequila7437.github.io/FogSpeed/#speed)

Speed control and steering require separate tests. With the layer active in calibrated fog on PandaSet, consistency distillation reduced lateral failures from **20 to 2** for UniAD and from **21 to 4** for LTF in 22 runs each.

## Measuring how far a policy can see

A model can detect a vehicle farther away in simulated fog than in real fog at the same visibility. We compared both conditions in the Cerema fog chamber. Calibration reduced the median sight-distance error from **55% to 27%** across 17 tests.

[![Simulated-to-real sight-distance ratios for three lighting conditions. A ratio of one means equal sight distance.](assets/calibration.svg)](https://tequila7437.github.io/FogSpeed/#calibration)

Each line joins two measurements for the same observer. Squares represent conventional fog and circles represent calibrated fog. Arrows mark upper bounds. [Inspect all 17 measurements](results/chamber.csv).

## Paper and credits

**From Sight Distance to Risk-Aware Speed Selection in Fog: Evaluating and Adapting End-to-End Driving Policies**<br>
Hongsen Cao, Pak Hung Chan, Mona Jaber and Valentina Donzella<br>
Queen Mary University of London

Hongsen Cao received a doctoral scholarship from the China Scholarship Council (CSC). The experiments used [Queen Mary's Apocrita computing facility](https://doi.org/10.5281/zenodo.438045), supported by QMUL Research-IT.

We thank the teams behind the Pixel-Accurate Depth Benchmark, REHEARSE, Seeing Through Fog, ACDC, ZOD, nuScenes, NVIDIA PhysicalAI, PandaSet, Waymo Open Dataset, KITTI-360, HUGSIM and 3DRealCar. Their [data, software and model contributions](guides/SOURCES.md) made the study possible.

[Citation](CITATION.cff) · [References](references.bib) · [Data and software terms](NOTICE.md)
