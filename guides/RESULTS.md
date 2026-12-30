# Reading the results

[Project](../README.md) · [Reproduction](REPRODUCE.md) · [Sources](SOURCES.md)

## Main comparisons

[`python3 -m fogspeed`](REPRODUCE.md#four-policy-summary) reads the observation files. The driving comparison uses a detector with three cameras at 10 Hz and no delay. The following-traffic comparison uses one camera at 2 Hz, a delay of 0.7 s and a limit on the planned distance once the detector reports a car.

| Outcome | Original policy | Safety layer | Tests per configuration |
|---|---:|---:|---:|
| Excessive speed or needless stop on an empty street | 208 | 7 | 360 |
| Steering failure on an empty street | 105 | 137 | 360 |
| Collision with a stopped car | 45 | 0 | 320 |

The [factorial comparison](../fogspeed/coordination.py) switches the safety layer and the advice at fog entry independently. The number of safe platoon stops out of 64,000 pairs is 12,727 with neither intervention, 18,300 with the layer alone, 26,738 with advice alone and 36,649 with both. Waiting for the first report before giving advice is a separate comparison. With the layer active, waiting yields 30,444 safe platoon stops.

[Advice timing](#timing-the-advice) · [Visibility from a camera](#visibility-from-the-first-image) · [Driving inventory](#matched-driving-records) · [Transfer](#timing-on-the-transfer-streets) · [Steering](#steering-assistance)

## From visibility to speed

FogSpeed uses Sight-Distance Speed Control (SDSC) to adjust the policy's motion input and limit the speed of its plan. The same stopping-distance calculation gives [speed advice for following drivers](#speed-advice-for-the-followers) under a distribution of sight distances and reaction times.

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

## Real road images

We checked the choice between the original observer and the fine-tuned observer by leaving out one complete recording at a time. In this retrospective comparison, both fog groups have equal weight. We choose the higher mean area under the receiver operating characteristic curve (AUROC) on the remaining recordings and keep the original observer on a tie. All frames of a recording stay together, including those that span fog groups. The original observer leads in all 264 folds by 0.0031 to 0.0074. The table pools predictions for the 1,421 held-out frames. Expected calibration error (ECE) uses ten equal bins.

| Weather | Detections | False alarms | AUROC | ECE |
|---|---:|---:|---:|---:|
| Dense fog | 381/424 | 7/113 | 0.976 | 0.123 |
| Light fog | 436/538 | 2/54 | 0.959 | 0.235 |
| Clear | 136/256 | 2/36 | 0.909 | 0.438 |

In dense fog the fine-tuned observer gives 388 detections and 12 false alarms, with AUROC 0.970 and ECE 0.075. Run `python3 -m fogspeed.observer_folds` to repeat selection and scoring from the [pair counts and probability bins](../results/observer_folds.json).

Each point in [reliability.csv](../results/reliability.csv) represents a nonempty bin of predictions for the in-lane vehicle question. We normalize the scores of the two answers, yes and no. The column `probability` gives the mean probability of yes and `frequency` gives the fraction of positive frames. Weighting their absolute difference by the number of frames gives the expected calibration error. Each weather group has ten possible bins of width 0.1.

[distance.csv](../results/distance.csv) groups positive frames by the distance to the nearest annotated vehicle within 1.8 m of the camera axis. The intervals start above 3 m and include the upper endpoint. We resample recordings for uncertainty intervals. The three groups differ in the proportion of vehicles present and in their distances. The same images also informed our choice of the shared observer.

[road_mix.csv](../results/road_mix.csv) lets us compare groups with the same fraction of positive frames and the same distribution of vehicle distances. Each row gives a frame count, the sum of predicted probabilities and the number of detections for one recording, distance interval and probability bin. Recording numbers preserve the grouping across weather conditions. An upper distance of zero identifies negative frames.

We give negative frames half the weight and divide the other half equally across the four positive distance intervals up to 90 m. This excludes one clear frame beyond 90 m. [The calculation](../fogspeed/road_mix.py) pools the weighted observations in each probability bin before taking the absolute error. Calibration errors are 0.074 in dense fog, 0.113 in light fog and 0.253 in clear weather. The ordering holds when we omit any single recording. The code also reports the positive fraction minus the mean predicted probability and the detection rate across the four distance intervals.

## Matched driving records

The [drive inventory](../fogspeed/inventory.py) checks 16,784 drives in six files, with 4,196 per policy. Each policy has 2,320 drives without an inserted vehicle and 1,876 with a stopped car. The core comparison covers 3,811 drives per policy. [Steering assistance](#steering-assistance) adds 168 drives in calibrated fog with the layer, 84 in calibrated fog without it, 33 in conventional fog, and 80 repeats of the approaches to a stopped car. [Calibrated fog at 10 m visibility](../results/dense_fog.jsonl.gz) adds 20 more approaches per policy. The benchmark and visibility timing files contain subsets of these drives. Each traffic simulation replays a recorded drive with a platoon of followers.

[cohort.jsonl.gz](../results/cohort.jsonl.gz) contains one line per recorded drive. Each line identifies the driving policy, phase, street, road condition, fog, seed and configuration. The four policies face the same test cases. The field `street` identifies a reconstructed scene. Repeated inputs can produce identical trajectories.

In calibrated fog, the matched tests add brightness fluctuations to every camera view used by the policy. Earlier UniAD experiments added fluctuations to the three front views only. The two protocols give different outcomes even when they use the same seeds.

Each [paired comparison](../fogspeed/matched.py) gives equal weight to each scene. The [grouped analysis](../fogspeed/roads.py) combines scenes 0166 and 0254 because their recorded paths overlap. It also groups scenes that share a recording, leaving six groups among ten nuScenes scenes. The eleven PandaSet scenes cover different road segments in two recording sessions. The last sensitivity check resamples these two sessions as blocks.

| Phase | Runs per policy | Comparison |
|---|---:|---|
| `clear` | 21 | Ten nuScenes streets and eleven PandaSet streets in clear weather |
| `fog` | 66 | Original policy and safety layer on PandaSet in three conventional fog conditions |
| `fix` | 90 | Measured and fixed speed inputs on nine nuScenes streets in five fog conditions |
| `cross` | 340 | Original policy and layer, each in 90 empty-street runs and 80 approaches to a stopped car |
| `report` | 240 | Visibility first available at 1, 2 or 3 s |
| `delay` | 240 | Delayed reports at 10 Hz, a front camera at 2 Hz and the same camera with a braking limit |
| `bias` | 510 | Visibility input 20% below, 20% above or 40% above the value used to render the fog |
| `react` | 340 | Observer alone and motion input adjustment with the observer but no speed cap |
| `simple` | 170 | Speed cap and zero acceleration at the current speed |
| `parts` | 330 | Layer with a rapid initial slowdown, layer without an observer, and a simple controller with an observer |
| `single` | 270 | Speed cap, zero acceleration at the measured speed and their combination |
| `restoration` | 270 | Dark channel prior, restoration with simulator depth and a second tracker |
| `confirm` | 180 | Original policy and layer on the same inputs as the preceding two phases |
| `replicate` | 170 | New seeds for the layer on nuScenes |
| `conventional`, `transfer`, `panda` | 144 | Remaining 16 s tests on nuScenes and PandaSet without an inserted car |
| `ncar`, `pcar` | 210 | Approaches to an inserted car on both datasets in all five fog conditions |
| `psim` | 220 | Original policy and layer on PandaSet with a 12 s limit |

On the 11 PandaSet streets, the 12 s comparison covers 110 runs per policy and configuration. A run passes if it reaches the speed measurement window and avoids both speed and lateral failures.

| Policy | Speed failures, original → layer | Lateral failures | Passes |
|---|---:|---:|---:|
| Alpamayo 1.5 | 82 → 5 | 7 → 23 | 23 → 82 |
| UniAD | 60 → 5 | 50 → 47 | 8 → 58 |
| LTF | 24 → 4 | 79 → 94 | 19 → 12 |
| DrivoR | 85 → 15 | 5 → 34 | 23 → 61 |

The [input benchmark](../results/benchmark.jsonl.gz) contains the first three phases in a compact format. The [driving index](../results/runs.csv) below covers individual experiments, including runs reused in the matched data. These files overlap.

The array `v` contains speed in metres per second at intervals of 0.1 s. The final state supplies `final_speed`. On empty streets, `stop` indicates a speed below 0.5 m/s, and `fast` indicates a mean above the reference speed in the available part of the 4 to 8 s window. The 16 s transfer tests also check the mean after 8 s. The counts include all starts. Check `assessed` for the number reaching 4 s and `lateral` for route departures and collisions with scenery. A run can fail on both speed and steering.

The [motion input comparison](../fogspeed/input_pairs.py) pairs the same street, fog, seed and policy. Across 180 pairs, fixing speed at 10 m/s and acceleration at zero eliminates 80 needless stops. Both runs reach 4 s in 160 pairs. Among these, 75 original runs stop needlessly without exceeding the safe speed. The fixed input makes the vehicle exceed the safe speed in 62 of those 75 cases (82.7%, 95% confidence interval 77.1% to 88.3%). We resample six groups of roads and recordings.

### Traffic outcomes

The [risk table](../fogspeed/risk.py) gives the numerator and denominator for each measure. Run `python3 -m fogspeed.risk` for the four policies. The `--archive` option reproduces the earlier Alpamayo analysis, which uses a different set of empty-road traces.

For a stopped-car approach, a stop requires positive signed clearance and at least 0.5 m between vehicle outlines when speed first falls below 0.5 m/s. A collision with the stopped car disqualifies the approach. Joint success additionally requires the vehicle to retain lateral control and its immediate follower to avoid a conflict.

Each recorded approach has the same 200 simulated platoons. The field `first_free` counts joint successes. The field `all_free` requires a qualifying stop and no conflict for any of the ten followers. Both counts are zero for an unsuccessful approach. The main test brings the leader to rest after the final sample. The field `first_hold` extends the last speed instead. In the [paired decomposition](../fogspeed/pairs.py), we separate the contribution from approaches where both configurations stop successfully from that of pairs where only one succeeds. Both contributions use the full denominator.

The empty-street test at 20 m visibility uses eight nuScenes and eleven PandaSet streets in each rendering. The nuScenes selection excludes scene 0411, where a parked car partially blocks the lane, and scene 0071, where a truck near a loading dock may occupy the lane. Its denominator is 2,000 individual followers per street. The leader holds its speed after the first 12 s or the end of the run, whichever comes first. The [alternative assumptions](../fogspeed/traffic.py) remove the leader, brake after early loss of lateral control, or use all 16 s before extending the final speed. The simulated followers react to the recorded vehicle and cannot change its motion.

### Speed advice on empty streets

A visibility warning can arrive even when the lane ahead is empty. We paired the same 200 platoons with [760 empty-street traces](../results/open_road.jsonl.gz). Each policy supplies two speed configurations on 19 streets in five fog conditions. The driver population stays the same on both datasets. The test vehicle follows the recorded speed profile in both replays. The arrows compare no advice with advice for all ten followers from the start.

In calibrated fog at 20 m visibility, the test vehicle uses the speed layer. Each policy contributes 38,000 follower observations and 3,800 platoon replays. The test vehicle holds its final recorded speed after the trace ends or after 12 s. We count conflicts per follower and contact once per platoon over 120 s. Distance is the mean per follower in the first 8 s.

| Policy | Followers with a conflict | Platoons with contact | Distance (m) |
|---|---:|---:|---:|
| Alpamayo 1.5 | 3,620 → 0 | 493 → 0 | 53.29 → 35.66 |
| UniAD | 3,617 → 28 | 511 → 1 | 53.29 → 35.66 |
| LTF | 3,612 → 28 | 506 → 1 | 53.27 → 35.66 |
| DrivoR | 4,615 → 56 | 650 → 2 | 53.22 → 35.66 |
| All four | 15,464 → 112 | 2,160 → 4 | 53.27 → 35.66 |

We resample linked streets and entire platoons independently in 10,000 paired draws. The 95% intervals for the changes are −13.8 to −7.2 percentage points for conflicts, −19.6 to −9.9 points for contact, and −18.58 to −16.61 m for travel. Braking to rest after a lateral failure gives 39,538 → 1,513 conflicts and 5,793 → 54 replays with contact.

The second comparison ends at the earlier of 12 s and the last time available for both the original policy and the speed layer. Each row covers 76 drives with the layer and 15,200 replays. We count contact during this overlap. The last two columns use the subset of drives with at least 8 s of overlap.

| Fog and visibility (m) | Median overlap (s) | Replays with contact | Drives reaching 8 s | Distance in 8 s (m) |
|---|---:|---:|---:|---:|
| Conventional, 10 | 8.85 | 5,111 → 0 | 50 | 52.61 → 25.16 |
| Conventional, 20 | 11.50 | 12 → 0 | 56 | 53.25 → 35.66 |
| Conventional, 40 | 11.95 | 0 → 0 | 68 | 51.41 → 48.09 |
| Calibrated, 20 | 6.60 | 22 → 0 | 28 | 53.25 → 35.66 |
| Calibrated, 40 | 8.20 | 0 → 0 | 40 | 51.42 → 48.09 |

At 10 m visibility, omitting one road or recording group at a time gives changes of −39.0 to −31.6 percentage points in the share of replays with contact. With the test vehicle at a constant 10 m/s, the same 200 platoons have no contact in 120 s under either rule at any of the three visibilities.

Run `python3 -m fogspeed.open_road` to read all counts by policy, dataset and fog condition. Add `--simulate --policy ltf` to replay one policy. Use `--sensitivity` alone for the constant-speed control and the group comparisons.

### Following drivers

[Braking gaps](../results/braking_gaps.jsonl.gz) give three distances for each real-time approach that triggered braking. The measurements correspond to the image, the report 0.7 s later and the state 0.5 s after that. A missing last state stays empty. [The audit](../fogspeed/arrival.py) subtracts the braking distance at each speed and computes the initial deceleration from the first 0.1 s of motion after the report. The two runs in 311 of 320 pairs have the same first report time or no report in either run. The other nine pairs use UniAD. Small variations in repeated inference precede the difference in report times. One of these nine pairs includes a collision.

[positions.jsonl.gz](../results/positions.jsonl.gz) gives the number of conflicts and contacts at each of the ten positions behind the test vehicle. Each position has 200 simulated followers per trace. A braking comparison uses only approaches with a qualifying stop under both timings. The interval calculations resample the scene or [recording group](../fogspeed/position_effects.py) and divide by the number of eligible pairs in each draw.

[exposure.jsonl.gz](../results/exposure.jsonl.gz) keeps the recorded motion of the test vehicle fixed. The standard simulation delays the driver's reaction when a vehicle comes into view. The second simulation removes this delay. The third also gives each driver continuous access to the position and speed of the vehicle ahead. A fourth simulation retains the original response and omits the 100 s warm-up.

### Speed advice for the followers

[advisory.jsonl.gz](../results/advisory.jsonl.gz) covers 80 paired approaches per policy with the safety layer active at the start and after a two-second delay. The test vehicle follows the recorded motion in both cases. Only the followers' desired speeds change in each replay. A missing outcome for a follower means that the test vehicle failed the stopping or lateral criterion. In the joint outcome, that platoon contributes zero successes.

The field `none` uses the original following model. The field `first` adjusts the desired speed of the immediate follower. The fields `10`, `20` and `40` apply the human reference speed for the indicated visibility to all ten followers, leaving lower desired speeds unchanged. The matched condition uses the actual visibility. The shuffled condition averages the three fields with weights 1/4, 1/2 and 1/4. These weights follow from the frequencies of the three visibilities across the four fog conditions. A permutation can assign the original speed.

[headstart.jsonl.gz](../results/headstart.jsonl.gz) records the number of platoons with zero to ten followers in conflict or in contact with the vehicle ahead. The first element of each histogram counts platoons free of the event. Every histogram sums to 200. The `early0`, `early2` and `early5` fields preserve reaction times across the end of the warm-up. They apply matched speed advice to all followers at the start of the approach, two seconds before it or five seconds before it. The replay counts conflicts from the onset of the advice.

### Stopping distance across drivers

[budget.jsonl.gz](../results/budget.jsonl.gz) covers 80 nuScenes and 55 PandaSet approaches for each policy. The test vehicle has the safety layer and receives visibility at the start. Both datasets use 200 platoons of ten vehicles. The same drivers repeat across all roads, policies and conditions within each dataset. PandaSet uses a second set of drivers.

We set the desired speed from the probability that a driver's stopping distance exceeds the available sight distance. The calculation assumes a single stop at a constant deceleration of 3.4 m/s² after the driver's reaction time. The two rules put the probability at 0.05 for one driver and 0.005 for each of ten drivers. Both rules apply to every follower. Simulated drivers start at the speeds and positions reached after the original warm-up. The simulation measures how often a follower makes contact with the preceding vehicle.

Each qualifying approach has five entries in `profiles`. The fields `reference` and `single` use the human reference speed and the single-driver rule at the actual visibility. The fields `10`, `20` and `40` use the ten-driver rule at the indicated visibility in metres. The shuffled comparison weights these fields by 1/4, 2/4 and 1/4 on nuScenes and by 1/5, 2/5 and 2/5 on PandaSet. The slowest rule always uses `10`.

The field `no_contact` counts platoons in which no follower makes contact. The field `all_free` requires every follower to avoid a conflict. Joint rates use all approaches, so each unsuccessful stop contributes 200 failures. Per-follower rates use the qualifying stops. The reported desired speeds average the requested speeds across all approaches before the drivers respond.

[budget_pairs.jsonl.gz](../results/budget_pairs.jsonl.gz) gives the identifiers of contact-free platoons for each approach under the single-driver and ten-driver rules. The two-way bootstrap resamples road groups and entire platoons, preserving each driver's identity across both rules.

[equal_speed.jsonl.gz](../results/equal_speed.jsonl.gz) replays each approach with a fixed desired speed for each driver. We average that driver's desired speeds under the ten-driver rule across the scheduled fog conditions. The fixed comparison uses this mean at every visibility. This keeps each driver's average desired speed unchanged. The simulator determines the actual speeds, gaps and contacts.

### When drivers with shorter sight distances react more slowly

We sort all 2,000 drivers by sight distance and assign reaction times by rank. Each ordering retains the same sight distances and reaction times and has its own 100 s warm-up. At 10 m visibility, the recommended speed leaves eight drivers short of stopping distance under independent draws. It leaves 63 short when the shortest sight distance coincides with the longest reaction time. It leaves none short when the two ranks agree.

| How sight and reaction time are paired | Wait for report | Early advice | Early advice with lower limits |
|---|---:|---:|---:|
| Independent draws | 30,444 | 36,649 | 37,000 |
| Shortest sight, longest reaction | 27,421 | 32,969 | 36,148 |
| Shortest sight, shortest reaction | 31,024 | 37,000 | 37,000 |

Counts include all 64,000 pairs. With opposite ranks, early advice gains 8.7 percentage points over waiting for the report (95% interval 7.1 to 10.6). Its advantage over perfect prevention after image capture falls to 0.6 percentage points (−1.8 to 2.9).

The lower limits use the shortest sight distance in the model and the 99.5th percentile of reaction time. At visibilities of 10, 20 and 40 m the limits are 1.27, 2.43 and 4.51 m/s. With opposite ranks, nine drivers fall short at 10 m. Across 37,000 replays of qualifying stops, 4,031 replays have contact with early advice and 852 with the lower limits. Followers travel 35.53 m and 28.59 m, respectively, in the first eight seconds.

In the extra 16,000 pairs in calibrated fog with 10 m visibility, the counts with opposite ranks are 1,210, 3,726 and 4,495 in the same order as the table. On PandaSet they are 18,833, 21,011 and 22,383 of 44,000. [Recompute the driver pairings](../fogspeed/driver_dependence.py).

### Braking and the traffic behind

[Braking outcomes](../results/braking_traffic.jsonl.gz) pair the original tracker with a limit on the distance to each waypoint during braking. Both use the front camera at 2 Hz with a report delay of 0.7 s. Each of the four policies drives the same 80 approaches under each rule. Joint success counts a qualifying stop and no conflict for the immediate follower. A separate comparison keeps the 167 pairs where both rules produce a qualifying stop. In these pairs we can count conflicts gained and lost for the same following drivers.

The [four combinations](../results/coordination.jsonl.gz) pair the original policy and the layer with real-time detection on the same 320 approaches. Each trajectory uses the same 200 platoons with and without early advice. Each bit identifies a platoon with a contact, a conflict for the immediate follower or a conflict anywhere in the queue. An approach that fails the stopping test contributes zero successes. Run `python3 -m fogspeed.coordination --simulate` to repeat the replays.

[Speed advice](../results/braking_advice.jsonl.gz) repeats each approach with four settings for all ten followers. The first keeps their usual desired speeds. The next two use the single-driver and ten-driver limits. The last fixes each driver’s desired speed at the mean of the speeds requested by the ten-driver rule across the fog conditions. All settings share the same initial speeds and gaps. The [timing analysis](../fogspeed/advice_timing.py) separates conflicts before the first report, during braking and after the test vehicle's recorded motion ends.

We repeat the comparison without advice, with the ten-driver limit and with fixed speeds for [four new samples](../results/new_drivers.jsonl.gz) of 200 platoons each. The recorded approaches remain the same. Each sample has its own reaction times, sight distances and headways. The ranges across the four samples describe sensitivity to the simulated drivers.

[Distance traveled](../results/travel.jsonl.gz) pairs fixed speeds with the ten-driver rule on the 320 approaches with the waypoint limit. A qualifying stop has 200 platoon records. Each entry in `first` gives the time of the first contact anywhere in that platoon in units of 0.05 s. A value of −1 indicates no contact. The field `last` marks the final recorded state in the same units. Fields `4`, `8` and `12` give mean distance in metres per follower at those times in seconds. The comparison of distances uses qualifying stops. We also average within each visibility and apply the scheduled weights of 1/4, 1/2 and 1/4 when all three groups contain stops.

[First contacts](../results/queue.jsonl.gz) identify the first pair of vehicles to touch in each replay with a contact. Each triple contains a platoon index from 0 to 199, the following vehicle's position from 1 to 10 and a flag for a preceding speed below 0.5 m/s one step before contact. Position 1 means the first follower hits the test vehicle. Numbers 2 to 10 locate contacts between two following vehicles. Position 11 marks simultaneous first contacts and has no speed flag.

[Four additional samples](../results/queue_drivers.jsonl.gz) provide 800 platoons with 8,000 distinct simulated drivers. Their first contacts also include a time in ticks between the platoon index and the position. The [margin calculation](../fogspeed/margin.py) compares each driver's sight distance with the distance needed for reaction and braking at the proposed desired speed. Both the calculation and the simulation use the assigned reaction time and visual range. The advisory speed uses their population distributions.

The [driver counts](../fogspeed/driver_margin.py) include each driver once per speed rule and visibility. The field `first` counts drivers who strike the preceding vehicle in at least one platoon's first contact. The field `short` counts negative stopping margins. The field `overlap` counts drivers in both groups. The field `next` replaces each margin with that of the next driver, wrapping around from position 10 to position 1.

### Desired time headway

The [headway test](../fogspeed/headway.py) changes how much time each driver wants to leave behind the vehicle ahead. The change applies to the 100 s warm-up and the 120 s replay. The [records](../results/headway.jsonl.gz) cover the same 320 approaches with 200 platoons each. The first two counts use all 64,000 pairs. The last count uses the 37,000 replays of qualifying stops when drivers wait for the first report.

| Median desired headway | Successes with advice at the report | Successes with advice at the start | Contact by the report |
| --- | ---: | ---: | ---: |
| 1.95 s | 30,182 | 36,611 | 5,118 |
| 2.13 s | 30,444 | 36,649 | 4,882 |
| 2.29 s | 30,624 | 36,649 | 4,732 |
| 3.53 s | 32,023 | 36,552 | 3,406 |

The three shorter headways use lane measurements from the M4 in fog. The longest uses the median share of short gaps across lanes in clear weather. Fog and desired speed remain unchanged in all four tests. See [White and Jeffery, Table 3](https://www.trl.co.uk/uploads/trl/documents/LR958---Some-aspects-of-mototrway-traffic-behaviour-in-fog.PDF).

### Acting before the first report

The [paired timing analysis](../fogspeed/contact_timing.py) counts each platoon once at its first contact. With the 185 qualifying stops held fixed, 6,556 of 37,000 replays (17.7%) have a contact within 120 s if advice starts at the first report, 5,754 at image capture and 351 (0.9%) at the start of the approach. The paired difference between report and start is 16.8 percentage points (95% interval 14.2 to 19.7). We resample six road and recording groups and 200 whole platoons independently. With offline detection on PandaSet, 2,695 of 22,600 replays (11.9%) have contact with advice at the first report and 273 (1.2%) at the start. Early advice prevents 2,423 contacts and introduces one.

The [timing experiment](../results/alert.jsonl.gz) holds the test vehicle's trajectory fixed. All ten followers adopt the same desired-speed limit at the beginning or when the test vehicle's observer first reports the stopped car. The report includes 0.7 s of processing delay. We also replay the first platoon sample without advice and with delays of one, two or three seconds from the start.

Each of the five batches pairs 320 recorded approaches with 200 platoons. We replay the 185 qualifying stops with each platoon. The other 135 approaches contribute zero successes. With advice at the first report, 30,444 of 64,000 pairs end in a successful stop without contact. Advice at the start raises this count to 36,649. The four additional batches give 121,302 and 145,829 successes in 256,000 pairs on the same streets.

The [first-contact records](../results/contact_curve.jsonl.gz) describe the first batch. Each triple contains the platoon index starting at zero, the time relative to the first report in steps of 0.05 s, and the position of the striking vehicle. Position 1 identifies the immediate follower. Positions 2 to 10 indicate a contact between followers. Code 11 indicates simultaneous first contacts.

The [curves](../assets/alert.svg) use only the 37,000 paired replays of qualifying stops. When the followers wait, 4,364 replays have contact by image capture, 4,882 by the first report, and 6,556 by the end. When advice starts immediately, the corresponding counts are 0, 0, and 351. Of the 4,882 early contacts, 201 belong to pairs in which both schedules eventually lead to contact.

In the [staggered response test](../results/adoption.jsonl.gz), each driver waits for their sampled reaction time before changing the desired speed. We compare these delays with one common delay per platoon, the mean of the ten response times rounded to the nearest 0.05 s. The rates count a qualifying stop and no contact among ten followers.

| Response after advice | At the first report | At the start |
| --- | ---: | ---: |
| Individual delay | 28,354 / 64,000 | 36,389 / 64,000 |
| Mean delay in the platoon | 28,769 / 64,000 | 36,649 / 64,000 |

With individual delays, the gain from earlier advice averages 12.6 percentage points across ten streets. Resampling road groups and platoons gives a 95% interval of 10.6 to 15.0 points. The paired test gives an adjusted probability of 0.063 across six road and recording groups.

The [driver response test](../fogspeed/timing_response.py) follows each of the same platoons up to the first report. No platoon makes contact if the test vehicle continues at 10 m/s on an empty road. With the recorded approaches, the count depends on how quickly drivers respond when the vehicle ahead comes into view.

| Following behavior | Contact by image capture | Contact by first report |
| --- | ---: | ---: |
| Original visual ranges and reaction times | 4,364 | 4,882 |
| Immediate response on seeing the vehicle ahead | 108 | 138 |
| Continuous tracking with immediate response | 0 | 0 |
| Improved intelligent driver model with original visual ranges and reaction times | 4,176 | 4,693 |

The [image timing check](../results/capture.jsonl.gz) moves advice to the instant when the camera captured the frame that triggered braking, or 0.3 s after capture. The test vehicle still responds after 0.7 s. The number of successful stops without contact rises from 30,444 with the original report to 30,866 after 0.3 s or 31,246 at image capture. Of the 6,205 first contacts prevented by action at the start, 4,202 have occurred by image capture and 479 occur during processing.

### Timing the advice

The [offset records](../results/advice_offset.jsonl.gz) preserve the identities of the ten drivers in each of 200 platoons. The [timing curve](../fogspeed/timing_curve.py) checks both speed rules at 107 action times from 24 s before image capture to 2 s after it. A time before the start of an approach maps to fog entry. The [interactive plot](https://tequila7437.github.io/FogSpeed/#lead) displays the interval from −15 to +2 s. The camera takes the first image that leads to detection at zero. Its report arrives 0.7 s later.

| Action time | Safe platoon stops with FogSpeed | With the standard rule | Replays with contact under FogSpeed | Mean travel under FogSpeed |
|---|---:|---:|---:|---:|
| Fog entry | 36,649 | 31,142 | 351 | 35.53 m |
| 6 s before capture | 35,805 | 30,652 | 1,195 | 41.61 m |
| 3 s before capture | 33,608 | 29,299 | 3,392 | 48.21 m |
| Image capture | 31,246 | 27,241 | 5,754 | 51.83 m |
| First report | 30,444 | 26,723 | 6,556 | 52.21 m |

Success counts use all 64,000 pairs. We measure contact and mean travel in the 37,000 replays of 185 qualifying stops. Travel is the distance per following driver over the first eight seconds. The [standard rule](../fogspeed/advice_offset.py) uses the mean sight distance, 2.5 s to react and braking at 3.4 m/s². It gives 42.67 m of mean travel at fog entry. The [paired contrasts](../fogspeed/action_gain.py) distinguish an earlier action from a shorter processing delay.

The main set combines conventional fog at 10 and 20 m visibility with calibrated fog at 20 and 40 m. The calibrated set uses 10, 20 and 40 m, sharing the 20 and 40 m calibrated drives with the main set. In the calibrated set, moving advice from the first report to fog entry reduces contact from 3,269 to 139 of 17,800 replays and raises safe platoon stops from 14,531 to 17,661 of 48,000 pairs. LTF has no qualifying stops in this set. Its contact rate is undefined and all 12,000 LTF pairs count as failures.

### Visibility from the first image

The [road-brightness estimator](../fogspeed/road_profile.py) reads the central front camera. Across the 400 approaches in both sets, the [frame records](../results/visibility_images.jsonl.gz) contain 80 distinct first images. With a common linear-light transform, 36 estimates lie within 20% of the true visibility. Ten fall below the interval, 19 exceed it and 15 images give no estimate. Across all 3,747 distinct views sampled at one-second intervals, 1,316 estimates lie within the interval and 1,033 are missing.

For the [advice replay](../results/camera_advice.jsonl.gz), the first estimate is available at fog entry and applies throughout the approach. It changes only the followers’ desired speed. The automated vehicle follows the same trajectory and the simulated drivers retain their original sight distances. A missing estimate gives the 3.65 m/s advice for 20 m visibility.

| Conditions | First-image estimate | Known visibility | All pairs |
|---|---:|---:|---:|
| Main comparison | 35,349 (55.2%) | 36,649 (57.3%) | 64,000 |
| Calibrated fog | 15,391 (32.1%) | 17,661 (36.8%) | 48,000 |

In the main comparison the camera strategy gives 35.38 m mean travel. The best mixture of fixed limits at this distance gives 48.0% safe platoon stops. We selected the mixture using the observed outcomes. The [distance records](../results/camera_distance.jsonl.gz) and [matched comparison](../fogspeed/camera_distance.py) reproduce this calculation. Assigning 3.65 m/s in every approach gives [29,136 safe platoon stops](../fogspeed/camera_control.py) out of 64,000.

### Uncertainty in the timing estimates

We [resample six groups of roads and recordings and 200 whole platoons](../fogspeed/timing_intervals.py) independently 10,000 times. We retain the same draws for the two advice times and recompute each denominator. Entries are percentages with 95% bootstrap intervals.

| Outcome | Main comparison | Calibrated, 10 m | Calibrated, 10 to 40 m |
|---|---:|---:|---:|
| Contact by image capture among replays with contact | 66.6 (58.3 to 73.4) | 85.8 (80.2 to 90.6) | 84.4 (78.8 to 89.2) |
| Contact, advice at report | 17.7 (15.1 to 20.8) | 69.8 (63.5 to 75.8) | 18.4 (15.9 to 21.4) |
| Contact, advice at start | 0.9 (0.1 to 2.0) | 2.5 (0.5 to 5.0) | 0.8 (0.1 to 1.6) |
| Success, advice at report | 47.6 (44.4 to 52.6) | 8.7 (6.4 to 11.9) | 30.3 (25.5 to 36.7) |
| Upper bound on success at capture | 51.0 (47.6 to 56.6) | 11.5 (8.5 to 15.8) | 31.3 (26.4 to 37.9) |
| Success, advice at start | 57.3 (53.3 to 63.2) | 28.0 (22.7 to 36.2) | 36.8 (30.9 to 44.4) |

The first row divides 4,364 by 6,556 in the main comparison, 2,758 by 3,213 at 10 m in calibrated fog and 2,758 by 3,269 across the three calibrated conditions. It counts the first contact in each replay when drivers wait for the report. The next two rows use all replays of qualifying stops (37,000, 4,600 and 17,800). The success rates and bounds use all pairs (64,000, 16,000 and 48,000).

When we omit one road and recording group at a time, the share of contacts by image capture ranges from 64.6% to 67.9% in the main comparison. Four further samples of 200 platoons give 63.0% to 72.3%. The calibrated comparison combines the 10 m test with the 20 and 40 m calibrated conditions from the main comparison. All contacts by image capture occur at 10 m.

### Distance and conflicts in the first few seconds

The [five schedules](../fogspeed/onsets.py) change only the time at which following drivers start to apply the same limit. Each success count uses 64,000 pairs. Platoon success requires a qualifying stop and no contact anywhere in the platoon. Joint success requires a qualifying stop and no conflict for the immediate follower. Distances average over all ten followers in 37,000 replays of the 185 qualifying stops.

| Advice begins | Platoon successes | Joint successes | Travel in 4 s (m) | Travel in 8 s (m) |
|---|---:|---:|---:|---:|
| Start | 36,649 | 35,685 | 20.40 | 35.53 |
| 1 s | 36,649 | 35,685 | 22.80 | 38.46 |
| 2 s | 36,649 | 35,632 | 24.74 | 41.34 |
| 3 s | 36,599 | 34,775 | 26.02 | 44.14 |
| First report | 30,444 | 26,265 | 26.48 | 52.21 |

A one-second delay changes neither outcome for any pair. A two-second delay preserves all contact outcomes but introduces 63 immediate-follower conflicts and prevents 10. A three-second delay leaves 50 more replays with contact and prevents none.

The [paired records](../results/onsets.jsonl.gz) also cover 800 additional platoons on the same approaches, the offline observer, calibrated fog at 10 m visibility, and PandaSet. The table gives platoon success counts. Each row compares schedules on the same approaches and platoons.

| Sample | Pairs | Start | 1 s | 2 s | 3 s | First report |
|---|---:|---:|---:|---:|---:|---:|
| Additional platoons | 256,000 | 145,829 | 145,830 | 145,780 | 145,241 | 121,302 |
| Offline observer | 64,000 | 36,857 | 36,857 | 36,859 | 36,811 | 31,192 |
| Calibrated fog, 10 m | 16,000 | 4,485 | 4,485 | 4,485 | 4,462 | 1,387 |
| PandaSet | 44,000 | 22,327 | 22,327 | 22,332 | 22,304 | 19,905 |

### What if the camera could report the car instantly?

We leave the automated vehicle's motion unchanged and the followers without advice until the camera captures the image that triggers the first report. The [upper bound](../fogspeed/advice_deadline.py) credits every qualifying stop with success if the platoon has had no contact by that instant. At most 32,636 of 64,000 pairs (51.0%) qualify under this assumption. Advice at the start gives 36,649 successes (57.3%), exceeding the bound by 6.3 percentage points (95% interval from 4.7 to 8.1). The counts below cover all 120 s for advice at the start.

| Policy | All pairs | Replays of qualifying stops | Contact by image capture without earlier advice | Upper bound on successes | Successes with advice at the start |
|---|---:|---:|---:|---:|---:|
| Alpamayo 1.5 | 16,000 | 13,200 | 1,007 | 12,193 | 13,096 |
| UniAD | 16,000 | 8,800 | 1,325 | 7,475 | 8,682 |
| LTF | 16,000 | 2,400 | 0 | 2,400 | 2,388 |
| DrivoR | 16,000 | 12,600 | 2,032 | 10,568 | 12,483 |

In 365 replays a contact has already occurred 5.85 s before the triggering image, compared with 350 at 5.90 s. Advice at the start leaves 351 replays with contact. Among times on the 0.05 s grid, an intervention needs a lead of at least 5.90 s to have any chance of matching that total. If this would precede the approach, we count from the start. The lead ranges from 4.50 to 6.05 s in four more samples of 200 platoons. The test measures the time left to act for these trajectories and drivers.

All 4,364 contacts at or before capture occur in conventional fog at 10 m visibility. In a separate set of 80 approaches in calibrated fog at the same visibility, 23 stops qualify. The bound at capture is 1,842 of 16,000 pairs. Advice at the start gives 4,485 successes, a difference of 16.5 percentage points (95% interval from 13.2 to 21.0).

### Early advice from an uncertain estimate

We [change the estimate used by followers](../fogspeed/early_estimate.py) while leaving their actual visual ranges and the test vehicle's motion unchanged. At the first report of the car, every driver can receive the correct visibility. This experiment supplies the correction independently of the camera.

| Initial estimate | Successes without correction | Successes with correction | Mean distance in 8 s with correction |
|---|---:|---:|---:|
| 20% too low | 37,000 | 36,649 | 32.20 m |
| Accurate | 36,649 | 36,649 | 35.53 m |
| 20% too high | 35,187 | 36,649 | 38.31 m |
| 40% too high | 33,410 | 36,649 | 40.68 m |

With a 20% overestimate followed by correction, 36,649 pairs succeed. Waiting for the report to give accurate advice gives 30,444 successes in 64,000 pairs. Earlier advice gains 6,205 and loses none. Compared with accurate advice at the start, the corrected advice gives the same successful pairs in the primary comparison and in the separate set of 80 approaches in calibrated fog at 10 m. With offline detection, it gains two successes on nuScenes and loses 12 on PandaSet. The counts with correction are 36,859 of 64,000 and 22,315 of 44,000, respectively.

### Braking limits for following drivers

The advisory speed assumes 3.4 m/s² of braking. The main simulation draws each driver's braking limit independently. In 24,117 of 37,000 replays with advice at the first report, at least one driver requested braking above 3.4 m/s². Advice at the start reduced that count to 21,885. The corresponding counts among replays with no contact were 19,313 and 21,781. We count a command issued before the first contact, including the update that ends in contact. We exclude the velocity reset after an impact.

We [capped each driver's braking](../fogspeed/braking_capacity.py) at 3.4 m/s² after the same 100 s warm-up. The table counts replays with at least one contact among qualifying stops. Success requires a qualifying stop and no contact. Each failed approach contributes 200 unsuccessful pairs. The timings refer to advice at the first report of the stopped car or at the start of the approach.

| Test | Approaches | Replays | Contact, report | Contact, start | All pairs | Success, report | Success, start |
|---|---:|---:|---:|---:|---:|---:|---:|
| nuScenes, simulated real time | 320 | 37,000 | 7,748 | 422 | 64,000 | 29,252 | 36,578 |
| nuScenes, calibrated fog at 10 m | 80 | 4,600 | 3,424 | 128 | 16,000 | 1,176 | 4,472 |
| nuScenes, offline | 320 | 37,200 | 7,066 | 411 | 64,000 | 30,134 | 36,789 |
| PandaSet, offline | 220 | 22,600 | 3,393 | 324 | 44,000 | 19,207 | 22,276 |

In the main comparison, moving the advice to the start prevented contact in 7,326 replays and introduced none. Every road and recording group gained successes. The increase across 64,000 pairs was 11.4 percentage points (95% paired interval 9.5 to 13.7). The median across the six groups was 12.5 points. Leaving out any one group gave 10.9 to 12.5 points. The gain was 1,938 pairs for Alpamayo 1.5, 2,543 for UniAD, 54 for LTF and 2,791 for DrivoR. Above 10 m visibility, contact fell from 569 to 128 in 26,600 replays.

The calibrated 10 m test adds 20 approaches per policy. Only Alpamayo 1.5 and DrivoR made qualifying stops in that test. One DrivoR stop on PandaSet had no report. In that comparison the drivers who waited continued with their original desired speeds.

### Initial speeds and gaps

We [reset each follower's speed or net gap](../fogspeed/start_conditions.py) after the 100 s warm-up. Starting with a common speed of 10 m/s and a common gap of 18 m, advice at the start increases the success count from 28,220 to 36,599. In 64,000 pairs, 8,394 gain success and 15 lose it (13.1 percentage points, 95% interval from 11.1 to 15.5). Resetting only speed or only gaps yields gains of 11.4 and 10.9 percentage points. With a constant-speed lead vehicle, 102 of 37,000 replays have contact by the original report time after both resets. None do after the original warm-up.

### Timing in dense fog

We repeat the 80 approaches at 10 m visibility with [calibrated fog](../results/dense_fog.jsonl.gz). We retain the same initial gap of 45 m, 24 s duration, observer and braking rule. Each rendering pairs all 80 approaches with the same 200 platoons. A failed stop gives 200 failures. The 80 conventional runs are part of the main timing test. We score the calibrated runs separately.

Acting at the start instead of at the first report raises the number of qualifying stops without contact from 4,034 to 10,140 of 16,000 in conventional fog and from 1,387 to 4,485 of 16,000 in calibrated fog. The gains are 38.2 and 19.4 percentage points. In calibrated fog, Alpamayo 1.5 makes 16 qualifying stops and DrivoR makes seven. UniAD and LTF each fail laterally in all 20 approaches. DrivoR hits the stopped car once without a report.

The [first-contact analysis](../fogspeed/dense_events.py) uses the 23 qualifying stops in calibrated fog. When drivers wait for the first report, contact has occurred in 2,758 of 4,600 replays by image capture and in 2,958 by the report. With advice at the start, the first contact comes after the report in all 115 replays that have one.

We [align the capture times](../fogspeed/capture_pairs.py) on approaches that qualify in both renderings. We pair each policy, street and seed with the same 200 platoons. The common window ends at the earlier capture time in each pair. Drivers wait for the first report.

| Visibility | Initial gap | Approaches with two qualifying stops | Paired replays | By the earlier capture | By capture in each rendering | By each report |
|---|---|---|---|---|---|---|
| 10 m | 45 m | 19 of 80 | 3,800 | 1,654 → 1,607 | 1,673 → 2,275 | 1,866 → 2,439 |
| 20 m | 60 m | 22 of 80 | 4,400 | 0 → 0 | 0 → 0 | 0 → 0 |

The arrows compare conventional and calibrated fog. At 10 m visibility, 12 pairs come from Alpamayo 1.5 and seven from DrivoR. The camera captures the image that triggers the report later in calibrated fog on 18 of 19 approaches. Between the earlier capture and capture in the corresponding rendering, another 19 replays have a first contact in conventional fog and 668 in calibrated fog. A total of 675 paired replays have contact by capture in calibrated fog alone and 73 in conventional fog alone.

At 20 m visibility, 15 pairs come from Alpamayo 1.5 and seven from DrivoR. The triggering image comes later in calibrated fog in all 22 pairs. The median paired shift is 2.5 s at both visibilities. Over the full 120 s at 20 m visibility, the totals are 44 and 50. UniAD and LTF have no paired qualifying stops at either visibility.

### Speed advice in calibrated fog

The [calibrated comparison](../fogspeed/calibrated_advice.py) reuses the 10 m approaches and the original calibrated runs at 20 and 40 m. Each policy contributes 60 approaches. We pair each approach with the same 200 platoons. Of 48,000 pairs, 17,800 come from 89 qualifying stops. Contacts and mean travel per driver over eight seconds use these replays. The success rate includes unsuccessful approaches.

Matched means the ten-driver rule at the current visibility. The other limits in the first two columns are in m/s.

| Start | First report | Replays with contact | Travel (m) | Successes | Success rate |
|---|---|---:|---:|---:|---:|
| None | Matched | 3,269 | 52.04 | 14,531 | 30.3% |
| 3.65 | 3.65 | 3,406 | 35.05 | 14,394 | 30.0% |
| 3.65 | 1.96 | 116 | 34.18 | 17,684 | 36.8% |
| 3.65 | Matched | 140 | 35.64 | 17,660 | 36.8% |
| Matched | Matched | 139 | 38.81 | 17,661 | 36.8% |

The last three columns count successes with advice at the first report, with advice from the start, or with a 3.65 m/s initial limit followed by an update based on visibility.

| Policy or visibility | Approaches | Stops | Pairs | Report | Start | Update |
|---|---:|---:|---:|---:|---:|---:|
| Alpamayo 1.5 | 60 | 51 | 12,000 | 7,938 | 10,103 | 10,103 |
| UniAD | 60 | 6 | 12,000 | 1,200 | 1,200 | 1,200 |
| LTF | 60 | 0 | 12,000 | 0 | 0 | 0 |
| DrivoR | 60 | 32 | 12,000 | 5,393 | 6,358 | 6,357 |
| 10 m | 80 | 23 | 16,000 | 1,387 | 4,485 | 4,484 |
| 20 m | 80 | 24 | 16,000 | 4,744 | 4,776 | 4,776 |
| 40 m | 80 | 42 | 16,000 | 8,400 | 8,400 | 8,400 |

Early advice adds 3,130 successes with no losses, a gain of 6.5 percentage points (95% interval 5.2 to 8.4). LTF fails laterally in 58 of 60 approaches and has no qualifying stop. All 1,200 replays of the six qualifying UniAD stops avoid contact under both timings.

The 3.65 m/s limit followed by an update gives one fewer success than advice matched to visibility throughout. Matching from the start adds 3.17 m of travel per driver in eight seconds on average. Drivers travel 10.55 m less at 10 m visibility, the same distance at 20 m, and 12.50 m farther at 40 m.

The [paired records](../results/calibrated_advice.jsonl.gz) preserve the first report and contact outcomes for each approach. We resample road and recording groups together with whole platoons to compute the intervals.

### Timing on the transfer streets

The [paired records](../results/advice_transfer.jsonl.gz) use the offline observer and the same five fog conditions on both datasets. The [replay](../fogspeed/advice_transfer.py) keeps each vehicle trajectory, starting gap and group of ten followers fixed when the timing changes. The two datasets use separate driver samples. Each cell counts qualifying stops without contact in the platoon.

| Policy | nuScenes, at report | nuScenes, at start | PandaSet, at report | PandaSet, at start |
| --- | ---: | ---: | ---: | ---: |
| Alpamayo 1.5 | 8,935 | 9,930 | 7,592 | 8,489 |
| UniAD | 5,253 | 6,146 | 4,900 | 5,715 |
| LTF | 2,791 | 2,795 | 1,988 | 1,988 |
| DrivoR | 7,346 | 8,540 | 5,425 | 6,135 |
| All policies | 24,325 | 27,411 | 19,905 | 22,327 |
| Replays per policy | 10,000 | 10,000 | 11,000 | 11,000 |

On PandaSet, acting at the start raises platoon success from 45.2% to 50.7% across 44,000 pairs of approaches and platoons. The gain spans all 11 streets, with a median increase of 4.55 percentage points. Early advice prevents contact in 2,423 replays and leads to contact in one. Conventional fog at 10 m visibility accounts for 2,410 of the prevented contacts. None of the LTF approaches at that visibility ends in a qualifying stop. The 40,000 nuScenes pairs cover the same five conditions on ten streets. The 113 qualifying stops on PandaSet and 138 on nuScenes give 22,600 and 27,600 replays per timing. All other pairs count as failures.

### Fixed limits and distance traveled

The [fixed-limit comparison](../results/limits.jsonl.gz) uses the same 320 approaches as the distance test above. Setting the field `law` to `standard` selects the intelligent driver model. The value `equilibrium` selects the improved model and repeats the 100 s warm-up. Within each model, the drivers start at the same positions and speeds under all speed rules.

The keys `10`, `20` and `40` select a fixed limit calculated for that visibility in meters. The limit applies in every fog condition. Decimal keys such as `3.5` denote a fixed limit in meters per second. The key `ten` selects the limit for the actual visibility. Drivers who prefer a lower speed keep it. The key `fixed` sets each driver's desired speed to its mean under the ten-driver rule across the four scheduled fog conditions.

In the [comparison](../fogspeed/limits.py) each qualifying approach contributes 200 platoons. Each entry in `meters` gives the mean distance the ten followers travel in eight seconds. The field `strike` gives one bit per platoon for any contact over 120 s. The field `conflict` marks conflicts for the first follower. An unsuccessful approach contributes zero successes to both joint outcomes and has no travel measurement. We resample road and recording groups and entire platoons in pairs.

The [comparison at equal travel](../fogspeed/fixed_comparison.py) uses the same probability of each fixed rule across all fog conditions. The comparator chooses one of 13 common limits or the rule that fixes a desired speed for each driver. We optimize the probabilities after observing all outcomes. The best expected success at a given mean travel distance lies on the upper boundary of these 14 points and their mixtures. Each optimum requires at most two settings.

At the same mean distance of 35.53 m, mixing the 2.5 and 6.0 m/s limits with probabilities 0.623 and 0.377 gives 47.9% expected success. The visibility-based rule gives 57.3%, a difference of 9.4 percentage points (95% interval 8.0 to 10.9). Matching success instead gives 25.38 m and 35.53 m, a difference of 10.15 m (95% interval 9.09 to 11.02). We reoptimize each comparison in 10,000 resamples of six linked road and recording groups and 200 whole platoons. With the improved driver model, the differences are 9.5 percentage points and 10.10 m. For LTF, the visibility-based rule and the fixed 3.65 m/s limit agree on every qualifying stop because all occur at 20 m visibility.

The [PandaSet comparison](../fogspeed/travel_transfer.py) uses 220 approaches, 113 qualifying stops and a second sample of 200 platoons. We optimize the probabilities again on PandaSet. At 39.33 m per follower, the best fixed mixture gives 42.2% expected success across 44,000 pairs. The visibility-based rule gives 50.7%, a gain of 8.5 percentage points. At equal success the distance gain is 14.11 m. Using the original nuScenes weights for the two limits without adjustment gives 34.95 m and 44.9% expected success.

Optimizing within each recording session gives gains of 7.6 and 10.1 percentage points at equal travel. The gains for Alpamayo 1.5, UniAD, LTF and DrivoR are 13.5, 9.8, 0.4 and 7.3 points when we optimize separately for each policy. The improved driver model gives an overall gain of 8.6 percentage points at equal travel and 14.49 m at equal success.

We repeat the comparison [before the first contact](../fogspeed/travel_bounds.py). The earliest contact occurs at 5.45 s on nuScenes and 5.30 s on PandaSet under the original driver model. At the same mean distance over four seconds, the gains in 120 s platoon success are 9.5 and 8.6 percentage points, respectively.

We also credit every platoon with early contact under a fixed rule for eight seconds of travel at the higher of each driver's initial and desired speeds. With visibility-based advice, all platoons remain free of contact for the first eight seconds. Optimizing the fixed mixture again leaves gains of 9.34 and 8.45 percentage points at equal distance.

### A provisional limit until the first report

A driver can act before the current visibility estimate is available. We compare 14 limits or rules that remain fixed, the same 14 with an update at the first report, and waiting until the report. All 29 choices use the same driving records and driver samples. The update applies the ten-driver speed at the actual visibility.

| Advice for the followers | Successful pairs on nuScenes | Mean travel in 8 s | Successful pairs on PandaSet | Mean travel in 8 s |
|---|---:|---:|---:|---:|
| Wait for the report | 30,444 | 52.21 m | 19,905 | 50.67 m |
| Keep the 3.65 m/s limit | 29,136 | 35.37 m | 18,946 | 34.76 m |
| Start at 3.65 m/s and update | 36,617 | 35.66 m | 22,148 | 37.38 m |
| Match visibility from the start | 36,649 | 35.53 m | 22,327 | 39.33 m |

The denominators are 64,000 and 44,000 pairs. Travel uses only qualifying stops. Starting with a limit of 3.65 m/s and updating gives the same number of successes as accurate advice from the start for Alpamayo 1.5, UniAD and LTF. DrivoR accounts for the gaps of 32 and 179.

At 35.53 m on nuScenes, the best mixture gives probability 0.988 to 3.65 m/s with an update and 0.012 to 2.0 m/s throughout. It reaches 57.216% expected success. Early visibility-based advice gives 57.264%, a difference of 0.05 percentage points (95% interval −0.04 to 0.13). The difference at equal travel over four seconds is 0.06 percentage points. At 39.33 m on PandaSet the best mixture yields 50.15% expected success. The advantage of early visibility information is 0.59 percentage points. It is 0.27 and 1.16 points in the two sessions separately. [Replay the provisional limits](../fogspeed/provisional_limits.py).

### Using the first report as a signal to change speed

The test vehicle always uses visibility. The followers' advice can depend on the time of the report without using the current visibility. A driver who receives no report keeps the initial speed rule. We compare 14 fixed choices and 42 switches. The three possible final limits are 1.96, 3.65 and 6.55 m/s. Drivers can also wait for the report before applying one of these limits. We include each distinct choice once. Fog still affects how far the drivers can see.

| Test | Preset successes | Preset travel | Successes using visibility from the start | Travel using visibility |
|---|---:|---:|---:|---:|
| nuScenes, 64,000 pairs | 36,708 | 34.63 m | 36,649 | 35.53 m |
| PandaSet, 44,000 pairs | 22,308 | 31.78 m | 22,327 | 39.33 m |

The preset limit starts at 3.65 m/s and drops to 1.96 m/s at the first report. We chose this pair before running the comparison. The two columns of distances use the same qualifying stops on each dataset.

We also maximize expected success over mixtures of all 56 choices, using the observed outcomes and matching mean travel over eight seconds. On nuScenes, the best mixture assigns 0.085 to starting at 3.65 m/s and 0.915 to starting at each driver's average limit across the scheduled fog conditions. Both switch to 1.96 m/s. Its 57.33% expected success exceeds the score with visibility from the start by 0.07 percentage points. The 95% interval for visibility minus this mixture is −0.43 to 0.18 points. The mixture leads by 0.08 percentage points at equal travel over four seconds.

On PandaSet, the best mixture combines initial speeds of 5.0 and 5.5 m/s with the same final limit of 1.96 m/s. At 39.33 m it gives 49.01% expected success. Advice based on visibility gains 1.74 percentage points, with differences of 1.37 and 2.36 in the two recording sessions. Matching travel over four seconds gives a gain of 0.65 percentage points. [Replay all choices](../fogspeed/report_signal.py) from the [paired records](../results/report_signal.jsonl.gz).

The same mean distance hides a difference across visibility levels. The comparison below keeps the preset mixture fitted to each dataset. Distances are per follower over eight seconds of qualifying stops. The last two columns count replays with at least one contact. Counts for the preset mixture are expectations over its two rules.

| Streets | Visibility | Replays | Preset | Visibility-based | Preset contacts | Visibility-based contacts |
|---|---:|---:|---:|---:|---:|---:|
| nuScenes | 10 m | 10,400 | 36.65 m | 25.16 m | 308.5 | 260 |
| nuScenes | 20 m | 18,200 | 35.90 m | 35.66 m | 0 | 91 |
| nuScenes | 40 m | 8,400 | 33.33 m | 48.09 m | 0 | 0 |
| PandaSet | 10 m | 4,600 | 45.07 m | 24.91 m | 1,037.1 | 113 |
| PandaSet | 20 m | 7,000 | 43.75 m | 35.45 m | 0 | 105 |
| PandaSet | 40 m | 11,000 | 34.12 m | 47.83 m | 0 | 55 |

In all six groups of roads and recordings on nuScenes, drivers with visibility-based advice travel less at 10 m visibility and farther at 40 m. The differences average −11.49 m and +14.76 m. The same pattern holds in each of the two PandaSet sessions. On both datasets the difference appears within four seconds, before any contact.

### Partial participation

[Participation](../results/participation.jsonl.gz) and [first contacts by position](../results/advice_reach.jsonl.gz) cover the same 320 approaches with the waypoint limit. A batch has 200 platoons. Batch zero uses the main sample and the four other batches use new drivers. Each driver who follows the advice caps their desired speed at the ten-driver limit. All other drivers keep their original desired speeds.

[Random assignment](../fogspeed/participation.py) gives each platoon a single random order. Groups of 0, 2, 5, 8 and 10 drivers follow the advice in that order. The fields `front` and `rear` select the first or last five drivers. The [position test](../fogspeed/advice_reach.py) selects the first four, five or six. The two files agree for the first five.

The joint rates count all approaches. A failed stop contributes zero successes and has no contact records. For each qualifying stop, `immediate` encodes the conflict indicators for the first follower. The field `first` stores 200 bytes in hexadecimal. Zero means no contact over 120 s. Values from 1 to 10 locate the first follower to strike the vehicle ahead. A value of 11 marks a tie.

The [diagram](../assets/reach.svg) counts replays after qualifying stops at 10 m visibility. The [paired analysis](../visuals/reach_panel.py) counts each platoon once. It tracks every approach in which driver six strikes driver five first. When advice extends to driver six, the first contact must move farther back in every such approach for the platoon to count as a shift. A platoon counts as contact-free if it avoids contact in every such approach. Mixed outcomes and ties have a separate count.

### Shared errors in visibility

The [timing grid](../results/visibility_timing.jsonl.gz) crosses four times for the automated vehicle to receive visibility with four times for followers to adopt speed advice. Each side acts at the start or after one, two or three seconds. The four policies use the offline observer. The [paired comparison](../fogspeed/visibility_timing.py) counts 36,857 successes at the start and 37,826 when both sides wait two seconds, out of 64,000 pairs per setting. The change is 1.5 percentage points (95% confidence interval −1.4 to 4.0, paired permutation test across six road and recording groups, p = 0.625). On the 174 approaches that qualify in both cases, delaying both updates costs ten successes in 34,800 replays.

[Visibility estimates](../results/shared_visibility.jsonl.gz) link the three-camera test vehicle to ten following drivers. We keep the actual fog and the drivers' visual ranges fixed and change the visibility input to the speed calculation. For each error of −20%, +20% or +40%, we compare four settings. The test vehicle and the followers can both receive accurate visibility, either side can receive the biased value alone or both can receive the same biased value. The advice always follows the ten-driver rule.

Each comparison has 320 approaches and 200 platoons per approach. The [paired analysis](../fogspeed/shared_visibility.py) counts a qualifying stop with no contact between any follower and its predecessor and a qualifying stop with no conflict for the first follower. Subtracting the result for the test vehicle alone from the result for a shared error isolates the cost or benefit of passing that error to the followers. The second difference compares this effect with the change when only the followers receive the biased value.

The table gives the percentage of all 64,000 pairs that end in a qualifying stop with no contact. The visibility error affects the desired speed, while the actual sight distance and reaction time stay fixed.

| Visibility error | Neither | Test vehicle | Followers | Both | Both minus test vehicle, percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| −20% | 57.6 | 52.4 | 58.1 | 52.8 | +0.4 (+0.1 to +0.9) |
| +20% | 57.6 | 58.2 | 55.3 | 55.8 | −2.4 (−3.6 to −1.3) |
| +40% | 57.6 | 54.4 | 52.6 | 49.3 | −5.1 (−7.0 to −3.5) |

For the 40% overestimate, all four policies show a decline on sharing the estimate. The pooled decline is 11.8 percentage points at 10 m visibility, 4.2 at 20 m and 0.2 at 40 m. Intervals resample six groups of roads and recordings and entire platoons. These runs use the three-camera observer at 10 Hz.

### Conflicts during recorded driving

The [common observation time](../fogspeed/common_window.py) ends when the shorter of two speed records ends or at 12 s, whichever comes first. For the steering experiment, we use the interval common to all four configurations on that street. We simulate the same 200 platoons per street up to this point. No speed samples follow the end of the observed interval.

At 20 m visibility in calibrated fog, the two UniAD traces overlap for a median of 3.5 s. Neither group has a conflict during the overlap. With DrivoR, the interval lasts a median of 9.0 s and the number of conflicts falls from 1,789 to 258 among 38,000 followers. These durations differ because the policies lose lateral control at different times.

### Driver response and conflict thresholds

[following_law.jsonl.gz](../results/following_law.jsonl.gz) records three responses for each of the 76 empty-street drives and for qualifying stops in the 240 approaches per policy. The first uses the intelligent driver model. The second uses the improved intelligent driver model with the same starting gaps and speeds. The third uses the improved model throughout the warm-up and the drive. All conditions use the same ten drivers in each platoon.

The empty-street comparisons use the first 12 seconds of each run or the available part of a shorter run. On approaches to a stopped car, we retain all 80 paired tests when counting joint successes. We use pairs with two qualifying stops to measure the change in conflicts for the immediate follower. The six pairs of time and deceleration thresholds appear in [the calculation](../fogspeed/following_law.py). A contact always counts as a conflict.

The speed advice comparisons use 80 approaches on nuScenes and 55 on PandaSet. The field `no_contact` counts qualifying stops with no contact in the platoon under the improved model after its own warm-up. An approach without a qualifying stop contributes zero to all three rules.

### Speed when visibility information arrives

[Speed at receipt](../fogspeed/receipt.py) compares the speed immediately before a delayed update with the speed at the same time when the policy had visibility information from the start. The analysis uses pairs in which both vehicles stop successfully. For each pair, the outcome is the change in conflicts over the entire replay for the 200 immediate followers. We estimate a slope after removing the mean of each variable for each policy and fog setting. A bootstrap draw includes all policies on the sampled road or recording.

For a two-second delay, positive differences mean a higher speed or more conflicts with the delayed update. We use the median of paired speed differences and the mean change in the immediate follower's conflict rate.

| Policy | Pairs with two qualifying stops | Speed difference (m/s) | Conflict difference (percentage points) |
| --- | ---: | ---: | ---: |
| Alpamayo 1.5 | 64 | +1.50 | +9.00 |
| UniAD | 39 | −1.71 | −9.94 |
| LTF | 10 | +0.76 | +6.80 |
| DrivoR | 61 | −0.85 | −4.37 |

Across these 174 pairs, a 1 m/s increase in the speed difference corresponds to a 4.26 percentage point increase in the conflict rate difference (95% interval 2.06 to 5.20). Omitting any one road or recording group gives slopes from 3.16 to 4.60. The comparison includes conflicts before the update. Joint success in the chart uses all 80 approaches per policy, including those with only one qualifying stop.

### Braking after detection

The [first report](../fogspeed/braking_room.py) gives the speed and gap at which braking can start. The [longitudinal projections](../results/first_gap.jsonl.gz) show whether the stopped car is still ahead. For the real-time observer at 2 Hz, 188 of 189 first reports meet that condition in 320 approaches. At the measured speed, 163 gaps allow 0.6 s to react and 0.5 m of clearance after braking at 3 m/s². All nine collisions occur in the other 25 approaches. With the waypoint limit, 24 of 188 gaps fall short. In these 24, no vehicle hits the stopped car and 22 make a qualifying stop.

[Observer tests](../fogspeed/observer_tasks.py) compare two controls with the complete layer. The first keeps the original motion input and limits travel along the plan when the observer reports a car. The second adjusts the motion input and removes the speed cap on the plan. For each collision, we subtract the braking distance from the gap at the first report and compare the speed at that instant with the speed 0.5 s later. The tests cover 80 approaches per policy. Restoring the cap in UniAD converts all 36 collisions to qualifying stops.

### Two tasks on the same street

[The paired task test](../fogspeed/road_tasks.py) asks whether the same policy can keep moving on an empty street and stop behind a car on that street in the same fog. A pass on the empty street requires a speed sample in the measurement window and no speed or lateral failure. The second task requires a qualifying stop with no conflict for the immediate follower.

The observer comparison uses nine streets, four fog conditions and two repeats of each task. For each street and fog condition, we multiply the two pass fractions. This gives the proportion of successful pairs across all four ways to pair the repeats. Individual runs can have different fog patterns.

| Policy | Observer alone | Adjusted input without a cap | Full layer |
|---|---:|---:|---:|
| Alpamayo 1.5 | 6.0% | 32.9% | 39.0% |
| UniAD | 0.0% | 0.0% | 17.3% |
| LTF | 12.1% | 5.6% | 6.7% |
| DrivoR | 15.9% | 42.3% | 40.6% |

With DrivoR, the observer alone gives more qualifying stops than the full layer. The full layer passes the empty-street test in 56 of 72 runs, compared with 17 for the observer alone. With LTF, the observer alone gives the highest fraction of successful task pairs. The nine streets form six groups after linking scenes by road and recording. The smallest adjusted probability across the eight paired sign tests is 0.25.

### Steering assistance

The speed layer stays active in both runs. Each arrow goes from the policy's own steering to assistance from the distilled LTF. The first two columns count lateral failures without an inserted car. The last two count qualifying stops. The conventional empty-street runs use PandaSet. The 80 original approaches use nuScenes. Both calibrated comparisons use fresh fog on the same 21 scenes at 20 m and 40 m visibility.

| Policy | Lateral failures, conventional (33) | Lateral failures, calibrated (42) | Qualifying stops, original (80) | Qualifying stops, calibrated (42) |
|---|---:|---:|---:|---:|
| Alpamayo 1.5 | 10 → 2 | 25 → 9 | 68 → 67 | 33 → 30 |
| UniAD | 4 → 5 | 39 → 36 | 42 → 54 | 4 → 12 |
| LTF | 26 → 24 | 40 → 39 | 10 → 21 | 2 → 2 |
| DrivoR | 7 → 8 | 20 → 20 | 66 → 66 | 23 → 21 |

On the 33 conventional-fog drives with Alpamayo 1.5, the layer introduced nine lateral failures. Assistance clears all nine. In each of the nine drives, the vehicle travels at least as far as in the failed run and passes the speed test. Two new lateral failures occur on other drives.

Across the 320 original approaches, assistance prevents 38 lateral failures and introduces 18 new ones. Lateral failures fall from 124 to 104. Qualifying stops rise from 186 to 208, with 45 gains and 23 losses. Neither steering method results in a collision with the stopped car. Of the 19 qualifying stops that became lateral failures after adding the layer, assistance recovers all nine for Alpamayo 1.5 and three of ten for DrivoR.

[Compare the two treatments](../fogspeed/steering_comparison.py) on the 33 conventional fog drives with LTF. Each starts on the same street in the same fog with the safety layer on. The command `python3 -m fogspeed.steering_comparison` checks that all 33 control traces match before comparing the two treatments. The `native` column uses the original encoder, `encoder` uses the distilled encoder in LTF and `assist` uses the distilled LTF for steering. The 22 calibrated fog drives per policy in the encoder experiment have a different fog seed from the four-policy steering experiment.

We distinguish two uses of distillation. In the encoder experiments, UniAD and LTF each use a trained image encoder in their own planner. In the four-policy comparison, each policy keeps its published weights. A separate copy of the [distilled LTF](../configs/distillation_ltf.json) reads measured motion and the front cameras. The controller blends the two steering rates and keeps the acceleration command computed before blending. A different turn can change later views and speed commands.

[Group the paired runs](../fogspeed/steering_groups.py) by street, shared road or recording. With Alpamayo 1.5 in calibrated fog, lateral failures fall on 13 of 21 segments and rise on two. Flipping one sign for each segment gives an adjusted two-sided probability of 0.038. Keeping the six linked nuScenes groups and the eleven PandaSet segments gives 0.048. Combining PandaSet segments within each of the two sessions gives 0.031. All eight groups show a reduction. Each test retains the original segment weights and applies Holm's correction across the four policies.

The earlier encoder tests use a separate set of runs on PandaSet. In the first session, the safety layer prevents seven collisions in 21 eligible approaches with distilled LTF. In the second, it prevents six in seven. Under calibrated fog with the layer active, replacing the encoder reduces lateral failures for UniAD from 14 to 2 and from 6 to 0. The corresponding counts for LTF fall from 13 to 4 and from 8 to 0. The sessions contain 14 and 8 drives per policy.

[steering_stops.jsonl.gz](../results/steering_stops.jsonl.gz) adds steering assistance to all 80 approaches per policy in the main test. [Steering and braking](../fogspeed/steering_brake.py) traces each original collision and each stop lost to a lateral failure. It also counts new collisions, new lateral failures and changes in follower conflicts.

[steering.jsonl.gz](../results/steering.jsonl.gz) contains the paired tests of the [visual steering network](../experiments/cluster_hugsim/steering.py). Each policy has 42 pairs without an inserted car and 42 with a stopped car. Both arms use the safety layer. In `g8` the policy provides the plan for steering. In `turn` the controller blends the policy's steering rate with the rate from a frozen LTF network. [The steering rule](EXPERIMENTS.md#visual-steering-assistance) uses the policy's plan at every step. The `R68` label selects new fog patterns on the same 21 scenes.

The [paired comparison](../fogspeed/repair.py) uses 90 nuScenes pairs and 110 PandaSet pairs per policy. Run `python3 -m fogspeed.repair --paired` to recover the counts. All 13 LTF passes lost on each dataset end in lateral failure. The layer also creates four new passes on nuScenes and six on PandaSet. The distance calculation sums travel at the updated speed of each 0.1 s step.

In 206 nuScenes pairs with no lateral failure in either run, speed failures fall from 139 to 5. On PandaSet, the count falls from 179 to 23 in 232 such pairs. To test the effect of early exits, we retain all recorded stops and score incomplete speed windows as failures only with the layer. These counts favor the original policies at every missing window. Speed failures then total 182 and 81 on nuScenes and 216 and 182 on PandaSet, respectively. LTF has more speed failures with the layer under this rule.

[steering_uniform.jsonl.gz](../results/steering_uniform.jsonl.gz) gives the additional steering run for each of the original 33 conventional-fog tests per policy on PandaSet. The driving logs for the original policy and the safety layer are in the `fog` phase of the matched records. We first identify lateral failures that occurred only after the safety layer took control. For each such failure, we check whether steering assistance prevented the failure, reached the original failure distance and avoided both types of speed failure. We also count new lateral failures across all 33 pairs.

[steering_speed.jsonl.gz](../results/steering_speed.jsonl.gz) adds the same 20 m calibrated fog with no speed intervention. For each steering method, we compare the runs with and without the layer. The comparison uses all 21 scenes for stopping and the same 19 streets as the empty-road following experiment. We group paired differences by road and recording and adjust the eight tests of steering assistance across the four policies and two outcomes. The interaction is the change with steering assistance minus the change with the policy's own steering.

### Repeated executions of UniAD

We ran the 252 UniAD steering tests in calibrated fog a second time in separate processes. The [repeat records](../results/steering_repeats.jsonl.gz) cover 168 drives with the layer and 84 without it. The policy comparisons use the first execution of every drive. The [repeatability check](../fogspeed/repeatability.py) matches both runs by street, task, fog, seed and control setting.

The field `difference` stores absolute differences. The numerical check requires identical initial plans at the recorded precision. Through step 4, each position coordinate, speed, heading and acceleration must agree within 0.000001 in the recorded units. Through step 10, each coordinate, speed and heading must agree within 0.001. The first simulation step is step 0. We report differences in the initial steering rate and maximum speed discrepancy over the common recording interval separately.

Run `python3 -m fogspeed.repeatability` to count changes in the recorded termination reason, driving outcomes and follower counts. The option `--simulate` reruns the follower model for the second execution.

The checks compare **252 pairs**. In 65 pairs the initial plan or the first 11 recorded states differ beyond the numerical tolerances. The largest speed difference anywhere in a paired trace is 5.064 m/s. The termination reason changes in four pairs. The scores for driving outcomes also change in four pairs. Those four changes occur with both speed control and steering assistance active. On drives without an inserted car, lateral failures fall from 36 to 35 and needless stops rise from one to two. The pass count remains five. On approaches to a stopped car, one stop ceases to qualify and one starts to qualify. Both executions give 12 qualifying stops out of 42.

At least one follower count changes in 48 of the 202 pairs with follower measurements. Each row below covers 19 streets at 20 m visibility with 200 platoons of ten followers per street. The test vehicle holds its last speed after an early exit. The entries count followers with a conflict out of 38,000.

| Speed layer | Steering | First execution | Second execution |
|---|---|---:|---:|
| Off | Policy | 651 | 652 |
| Off | Assisted | 693 | 696 |
| On | Policy | 3,736 | 3,740 |
| On | Assisted | 3,943 | 4,082 |

Run `python3 -m fogspeed.repeatability --sensitivity` to replace all 252 UniAD drives at once and recompute the paired tests for all four policies. The adjusted probability for the change in UniAD lateral failures goes from 0.750 to 0.375. The other three adjusted probabilities stay the same. Under assisted steering, adding the layer changes UniAD's follower conflict rate by +8.55 percentage points in the first execution and +8.91 in the second. Joint success with a stopped car changes by +21.07 and +20.24 points. All eight adjusted probabilities for these two outcomes stay the same.

We also reran the 33 conventional-fog UniAD controls on PandaSet with the policy's own steering and the speed layer active. Run `python3 -m fogspeed.repeatability --conventional --simulate` to compare the [controls](../results/steering_control_check.jsonl.gz) with the archive and replay the followers. Each pair has the same initial plan. Six pairs exceed the tolerance on the early states. The largest speed difference over a common trace is 5.509 m/s. Two needless stops disappear, raising passes from 27 to 29. The lateral failure count remains four. At 20 m visibility the number of followers with a conflict changes from 2,007 to 2,006 of 22,000 when the test vehicle holds its last speed. These checks do not enter the drive inventory.

Use `python3 -m fogspeed.repeatability --additional` to compare the [remaining 113 repetitions](../results/steering_additional_check.jsonl.gz). Add `--simulate` to replay the followers. The comparisons use the original checkpoints, steering assistance, and the same street, fog, and seed for each pair. Each initial plan agrees at millimeter precision. The second execution changes at least one driving measure in 1 of 33 empty-street runs and 4 of 80 approaches. The first execution supplies the paper's comparisons. All 365 UniAD drives in the steering experiment and the 33 controls have a second execution outside the main inventory.

| Measure | Empty streets on PandaSet | Stopped car on nuScenes |
|---|---:|---:|
| Early differences beyond tolerance | 6/33 | 7/80 |
| Largest absolute speed difference (m/s) | 3.954 | 5.821 |
| Lateral failures, first → repeat | 5 → 5 | 23 → 24 |
| Pairs with different follower counts | 4 | 19 |

On empty streets, passes change from 26 to 25. In the approaches, qualifying stops change from 54 to 53 and joint success from 35.1% to 33.7%. Neither execution has a collision with the stopped car. The adjusted probabilities for lateral failure are unchanged for all four policies.

## Driving records

This section describes the [version 1.0.0](https://github.com/Tequila7437/FogSpeed/tree/v1.0.0) trace format. The [four-policy inventory](#matched-driving-records) above counts each study drive once. Some drives appear in both collections.

[`runs.csv`](../results/runs.csv) and [`series.jsonl.gz`](../results/series.jsonl.gz) share a four-digit run ID. Each JSON line has a speed array `v` in m/s sampled every 0.1 s. The stopped-car runs add the clearance array `gap` in metres and the terminal speed and gap in `end`. The terminal state appears at the end of the animation. The speed tests use samples taken before each control update.

| Field | Interpretation |
|---|---|
| `suite`, `arm` | Experiment and policy configuration. A comparison fixes the suite and policy. |
| `street`, `kind` | Street identifier and scenario. `nl` has no inserted vehicle. `st` has an inserted stopped car. |
| `fog` | `clear`, conventional fog at 10, 20 or 40 m (`S10`, `S20`, `S40`), or calibrated fog at 20 or 40 m (`LF20`, `LF40`). The additional timing test uses `LF10` at 10 m. |
| `seed` | Replicate label. F and G are confirmation seeds, H and J are held-out seeds. The [job file](../configs/jobs.csv) gives the fluctuation seed. |
| `samples`, `dt` | Number of recorded steps and sampling interval in seconds. |
| `first_report` | Zero-based step of the first positive braking trigger where this event was logged. Empty cells include runs without a trigger and configurations without this measurement. |
| `outcome` | Time limit, route completion, stop, departure from the route, collision with scenery or collision with the inserted car. |
| `path_ok` | Eligibility for the stopped-car comparison. For UniAD and LTF we exclude a target outside the original policy's clear-weather path. |

The earlier three-policy study (`python3 -m fogspeed --archive`) contains 4,058 runs. They include 2,720 for Alpamayo 1.5, 658 for UniAD and 680 for LTF. The ten nuScenes streets include one with a reconstructed vehicle in the lane (`scene-0411`). That street contributes to stopped-car tests without contributing to the nine-street needless-stop denominator. The transfer tests retain it for excessive speed and lateral failures. PandaSet adds eleven streets.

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
