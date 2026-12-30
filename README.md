# FogSpeed

**Risk-Aware Perception in Fog: From Sight Distance to Speed Selection for Intelligent Transportation Systems**

Hongsen Cao, Pak Hung Chan, Mona Jaber and Valentina Donzella · Queen Mary University of London

[**Explore the results**](https://tequila7437.github.io/FogSpeed/) · [Timing curve](https://tequila7437.github.io/FogSpeed/#lead) · [Driving replay](https://tequila7437.github.io/FogSpeed/#0732) · [Reproduction guide](guides/REPRODUCE.md) · [Citation](CITATION.cff)

**When should drivers slow down for a car they cannot yet see?** In fog, the first clear view may come too late for a safe stop. The drivers behind an automated vehicle can run out of room even earlier. When simulated drivers waited for the first detection report, 6,556 replays ended in a rear-end collision. In **4,364 of those replays**, vehicles had already made contact by the time the camera captured the image that triggered the report.

FogSpeed uses Sight-Distance Speed Control to select two speeds before detection. The safety layer adjusts the motion inputs and planned speed of the automated vehicle. A separate detector triggers braking. The ten drivers behind the vehicle receive a common speed recommendation that accounts for differences in how far they can see and how quickly they react.

## How early should the drivers act?

We held the automated vehicle’s trajectory fixed and changed when the ten simulated drivers adopted the same speed advice. Acting at fog entry reduced the share of replays with a rear-end collision from **17.7% to 0.9%**. In calibrated fog alone, the rate fell from **18.4% to 0.8%**.

<p align="center">
  <a href="https://tequila7437.github.io/FogSpeed/#lead"><img src="assets/offset.svg" width="660" alt="The share of safe platoon stops rises from 47.6% at the first report to 52.5% three seconds before image capture and 57.3% at fog entry. The chart compares FogSpeed with a standard stopping rule."></a>
</p>

We paired each of 320 approaches with 200 platoons. The automated vehicle stopped safely in 185 approaches, giving **37,000 replays** in which to measure rear-end collisions. The success rate includes **all 64,000 pairs**. A pair succeeds when the automated vehicle stops safely and no driver hits the vehicle ahead. A failed approach counts as 200 failures.

| When drivers act | Replays with a rear-end collision | Safe platoon stops |
|---|---:|---:|
| First report, 0.7 s after image capture | 6,556 / 37,000 (17.7%) | 30,444 / 64,000 (47.6%) |
| Image capture | 5,754 / 37,000 (15.6%) | 31,246 / 64,000 (48.8%) |
| Fog entry | **351 / 37,000 (0.9%)** | **36,649 / 64,000 (57.3%)** |

[Move the time of action](https://tequila7437.github.io/FogSpeed/#lead) · [Compare fog conditions and policies](https://tequila7437.github.io/FogSpeed/#overview) · [Inspect the paired records](guides/RESULTS.md#timing-the-advice)

## What does earlier advice cost?

At fog entry, a standard stopping rule with a 2.5 s reaction time and 3.4 m/s² braking yielded 48.7% safe platoon stops. FogSpeed reached 57.3%. In the first eight seconds, following drivers traveled **35.53 m** on average with FogSpeed and **42.67 m** with the standard rule.

At the same mean travel as FogSpeed, the best mixture of fixed limits reached 47.9%. A [two-step strategy](guides/RESULTS.md#using-the-first-report-as-a-signal-to-change-speed) matched 57.3%. FogSpeed drivers traveled 31% less at 10 m visibility and 44% farther at 40 m visibility than drivers using that mixture.

The [camera experiment](guides/RESULTS.md#visibility-from-the-first-image) used the road brightness in the first image to set the advice. Of 80 distinct initial views across five fog conditions, 36 gave estimates within 20% of the true visibility and 15 gave no estimate. With a fallback of 3.65 m/s, the advice yielded **55.2%** safe platoon stops in the main comparison.

## How does the automated vehicle stop?

[![Two recorded Alpamayo 1.5 drives on the same street. With the detector alone the vehicle collides. With the safety layer it slows before detection and stops clear of the car.](assets/replay.gif)](https://tequila7437.github.io/FogSpeed/#0732)

In the [upper run](https://tequila7437.github.io/FogSpeed/#1284) the first report arrives with **8.27 m** left. At 7.61 m/s, braking immediately at 3 m/s² takes **9.66 m**. In the [paired run](https://tequila7437.github.io/FogSpeed/#0732), the vehicle has slowed before detection. It needs **2.94 m** to brake and has **7.91 m** available. The animation uses recorded speeds and clearances.

We ran **16,784 closed-loop drives**, 4,196 for each policy. The table compares each original policy with its safety layer on the same streets, in the same fog and with the same seeds. The detector checked three cameras at 10 Hz without delay.

| Policy | Speed failures per 90 empty-street tests | Steering failures per 90 tests | Collisions per 80 approaches |
|---|---:|---:|---:|
| Alpamayo 1.5 | 71 → 1 | 13 → 24 | 25 → 0 |
| UniAD | 63 → 0 | 37 → 36 | 0 → 0 |
| Latent TransFuser (LTF) | 19 → 2 | 53 → 63 | 4 → 0 |
| DrivoR | 55 → 4 | 2 → 14 | 16 → 0 |
| **All four** | **208 → 7 of 360** | **105 → 137 of 360** | **45 → 0 of 320** |

A speed failure means driving too fast for the available sight distance or stopping needlessly. Steering failures increased for three policies. The layer leaves steering to the policy. On 11 additional PandaSet streets, the layer reduced speed failures from 251 to 29 in 440 tests. Of the 23 approaches that originally ended in collisions, 21 ended in safe stops and two in steering failures.

The traffic experiments used **one camera at 2 Hz with a 0.7 s delay**. The layer alone left nine collisions in 320 approaches. Limiting the planned path to the distance the vehicle would cover under immediate braking prevented all nine. With this limit, the share of safe platoon stops was **19.9%** with neither intervention, **28.6%** with the layer alone, **41.8%** with early advice alone and **57.3%** with both.

[Empty streets](https://tequila7437.github.io/FogSpeed/#speed) · [Braking and following traffic](https://tequila7437.github.io/FogSpeed/#traffic) · [Steering assistance](guides/RESULTS.md#steering-assistance) · [Transfer to new streets](guides/RESULTS.md#timing-on-the-transfer-streets)

## How closely does the simulation match real fog?

[Calibration against real fog](https://tequila7437.github.io/FogSpeed/#calibration) reduced the median multiplicative error in sight distance from 55.4% to 26.7%. Across 17 chamber tests, the number of simulated sight distances within 0.8 to 1.25 times the real value rose from three to eight.

We checked the detector on [1,421 real road images](guides/RESULTS.md#real-road-images) from Seeing Through Fog. In dense fog, it detected cars in 381 of 424 positive frames and raised seven false alarms in 113 negative frames. The driving and platoon experiments used simulation on nearly straight streets.

[![Detection reliability by fog density and the probability of a positive response with distance.](assets/observer.svg)](guides/RESULTS.md#real-road-images)

## Reproduce the results

The analysis uses Python 3.10 or later and the recorded numerical results in this repository. It runs on a CPU.

```bash
git clone https://github.com/Tequila7437/FogSpeed.git
cd FogSpeed
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements/render.txt
sha256sum -c SHA256SUMS
python3 -m fogspeed
```

| Goal | Command or guide |
|---|---|
| Export the main counts | `python3 -m fogspeed --json` |
| Compare the two rules across 107 action times | `python3 -m fogspeed.timing_curve` |
| Check visibility estimates and their traffic effects | `python3 -m fogspeed.visibility_images` and `python3 -m fogspeed.camera_advice` |
| Test the analysis | `python3 -m unittest discover -s tests -v` |
| Explore the results offline | Open [`docs/index.html`](docs/index.html) from the downloaded repository |
| Rebuild figures and replay simulations | [Reproduction guide](guides/REPRODUCE.md) |
| Run the policies with original data and weights | [Experiment setup](guides/EXPERIMENTS.md) · [Data and models](guides/SOURCES.md) |
| Reproduce the earlier three-policy study | [Version 1.0.0](https://github.com/Tequila7437/FogSpeed/tree/v1.0.0) or `python3 -m fogspeed --archive` |

## Acknowledgments

The China Scholarship Council supported Hongsen Cao through a doctoral scholarship. We thank QMUL Research-IT for supporting [Queen Mary’s Apocrita computing facility](https://doi.org/10.5281/zenodo.438045).

We thank the teams behind the Pixel-Accurate Depth Benchmark, REHEARSE, Seeing Through Fog, ACDC, ZOD, nuScenes, NVIDIA PhysicalAI, PandaSet, Waymo Open Dataset, KITTI-360, HUGSIM, NAVSIM, nuPlan and 3DRealCar. We also thank the developers of Alpamayo, UniAD, Latent TransFuser, DrivoR and the perception models used in the study.

[Dataset, model and software credits](guides/SOURCES.md) · [References](references.bib) · [Data and software terms](NOTICE.md) · [Cite the study](CITATION.cff)
