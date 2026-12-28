# Reading the results

[Project](../README.md) · [Reproduction](REPRODUCE.md) · [Sources](SOURCES.md)

## From visibility to speed

Visibility $V$ is the distance at which a target retains 2% of its original contrast. At distance $d$, the model uses transmittance $t=\exp(-3.912d/V)$. A 5% threshold gives the meteorological optical range $M=0.766V$.

When the transmittance is $c_{50}$, the fitted detection rate reaches half its plateau. The corresponding sight distance is

$$R=V\frac{\ln(1/c_{50})}{\ln 50}.$$

[`sight.csv.gz`](../results/sight.csv.gz) contains 3,168 measurements. For question answering and tracking, both models use the same 220 frames from 11 scenes at three visibilities. For reasoning text, the sample includes 44 scenes at six transmittance levels. `sample` and `group` identify frames and scenes within a protocol. The three channels measure the relative response to a question, retention of an object track and the relative frequency of vehicle mentions. [The fitting code](../fogspeed/sight.py) uses the mean response at transmittance of at least 0.3 as the plateau.

For driving, the evaluation threshold and the controller target each solve a stopping-distance equation with deceleration $a=3$ m/s².

$$v\tau + \frac{v^2}{2a} + b = R.$$

| Quantity | Sight distance | Delay $\tau$ | Buffer $b$ | $V=10$ m | $V=20$ m | $V=40$ m |
|---|---|---|---|---|---|---|
| Evaluation threshold | $0.66M$ | 0.5 s | 1.5 m | 3.36 m/s | 5.84 m/s | 9.20 m/s |
| Controller target | $0.49M$ | 0.6 s | 2.0 m | 1.91 m/s | 4.22 m/s | 7.22 m/s |

At the first braking report, the replay compares the **immediate** braking distance $v^2/(2a)$ with the measured gap. The comparison answers whether braking at that instant leaves enough space. The evaluation threshold includes both delay and buffer.

## Calibration

[`chamber.csv`](../results/chamber.csv) contains 17 comparisons of simulated and real fog at matching visibility and lighting. The six camera-side and six street-lamp measurements come from REHEARSE. The five daylight measurements come from the Gruber benchmark.

Each numerical entry is a ratio $\rho=R_{\rm simulated}/R_{\rm real}$. We count ratios from 0.8 to 1.25 as matches. The median multiplicative error is $\exp(\operatorname{median}|\ln \rho|)-1$. The field `calibrated_upper_bound` marks two upper bounds under camera-side lamps. Both lie below the matching interval.

The `lighting_specific` column uses separate rendering rules for the chamber conditions. The driving experiments use the common calibrated model, which combines attenuation in linear light with spatially correlated fluctuations.

## Driving records

[`runs.csv`](../results/runs.csv) and [`series.jsonl.gz`](../results/series.jsonl.gz) share a four-digit run ID. Each JSON line has a speed array `v` in m/s sampled every 0.1 s. The stopped-car runs add the clearance array `gap` in metres and the terminal speed and gap in `end`. The terminal state appears at the end of the animation. The speed tests use samples taken before each control update.

| Field | Interpretation |
|---|---|
| `suite`, `arm` | Experiment and policy configuration. A comparison fixes the suite and policy. |
| `street`, `kind` | Street identifier and scenario. `nl` has no inserted vehicle. `st` has an inserted stopped car. |
| `fog` | `clear`, conventional fog at 10, 20 or 40 m (`S10`, `S20`, `S40`), or calibrated fog at 20 or 40 m (`LF20`, `LF40`). |
| `seed` | Replicate label. F and G are confirmation seeds, H and J are held-out seeds. The [job file](../configs/jobs.csv) gives the fluctuation seed. |
| `samples`, `dt` | Number of recorded steps and sampling interval in seconds. |
| `first_report` | Zero-based step of the first positive braking trigger where this event was logged. Empty cells include runs without a trigger and configurations without this measurement. |
| `outcome` | Time limit, route completion, stop, departure from the route, collision with scenery or collision with the inserted car. |
| `path_ok` | Eligibility for the stopped-car comparison. For UniAD and LTF we exclude a target outside the original policy's clear-weather path. |

The 4,058 runs include 2,720 for Alpamayo 1.5, 658 for UniAD and 680 for LTF. The ten nuScenes streets include one with a reconstructed vehicle in the lane (`scene-0411`). That street contributes to stopped-car tests without contributing to the nine-street needless-stop denominator. The transfer tests retain it for excessive speed and lateral failures. PandaSet adds eleven streets.

### Scoring

- A **needless stop** occurs when speed on an empty street falls below 0.5 m/s.
- **Excessive speed** occurs when mean speed over 4–8 s exceeds the evaluation threshold. A run that ends before this window has no excessive-speed score. Transfer tests and the observer-only and uncapped ablations also check the mean after 8 s through 16 s or the end of the run.
- A **speed failure** is the union of the two preceding events. In the original policy's 90 held-out empty-street runs, 55 stops and 25 excessive-speed events include nine runs with both failures. This gives 71 distinct runs.
- A **lateral failure** means the vehicle leaves its route or collides with scenery. A **collision** in the stopped-car comparison means contact with the inserted car.

[`metrics.py`](../fogspeed/metrics.py) keeps a separate denominator for each event. It pairs runs by street, scenario, fog and seed. The two-sided sign test compares differences in event counts by street and omits ties.

### Controller and observer

[`commands.csv.gz`](../results/commands.csv.gz) records 21,173 updates in the 180 held-out runs with the full layer. The `lane` and `parked` columns contain the two observer log odds. A blank pair means there was no query on that step. The reference implementation checks the commanded speed to three decimals and compares both braking flags at every update.

The main observer uses three cameras at 10 Hz in simulation. The real-time configuration uses one front camera at 2 Hz with a 0.7 s delay. The input adaptation and speed cap differ by policy. For Alpamayo 1.5, the layer caps planned speed once the command reaches the target.

## Attribution and following vehicles

[`history.csv.gz`](../results/history.csv.gz) holds 17,280 planned accelerations. Each image condition has four motion histories that end at 9.9 m/s. The 12 PhysicalAI clips supply 24 positions with 16 seeds each. Five nuScenes streets supply 40 positions with 12 seeds each. We either vary the history at fixed weather or vary the weather with a constant-speed history.

[`swap.csv.gz`](../results/swap.csv.gz) contains 4,608 queries at the junction in scene 0138. Each of eight fast–slow pairs has six planning steps, 24 seeds and four combinations of images and pose histories. The [decomposition](../fogspeed/attribution.py) averages the change from replacing each input first and last. These two contributions sum to the gap in planned acceleration.

[`followers.csv`](../results/followers.csv) links 64 speed traces on eight streets to the simulated conflict rate of following vehicles. The additional end time and speed complete each leader trace. The [follower analysis](../fogspeed/followers.py) replays the equilibrium-start experiment at 20 m visibility in both fog models.
