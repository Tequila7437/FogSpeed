# Reproducing the results

[Project](../README.md) · [Metrics](RESULTS.md) · [GPU experiments](EXPERIMENTS.md)

Run the commands from the repository root. The default analysis reads the observations in [`results/`](../results/) and requires Python 3.10 or later.

On Linux, run `sha256sum -c SHA256SUMS` to verify the recorded results and experiment configurations before running the analysis.

## Four-policy summary

```bash
python3 -m pip install -r requirements/render.txt
python3 -m fogspeed
python3 -m fogspeed --json
```

The [summary](../fogspeed/overview.py) checks the inventory of 16,784 drives, reconstructs the paired driving results and checks the number of safe platoon stops against two analyses. It reports rear-end collisions over qualifying replays and safe platoon stops over all approach and platoon pairs. The [three-policy study](#earlier-three-policy-experiments) has its own command.

## Advice time, stopping rules and image estimates

```bash
python3 -m fogspeed.timing_curve
python3 -m fogspeed.action_gain
python3 -m fogspeed.visibility_images
python3 -m fogspeed.camera_advice
python3 -m fogspeed.camera_distance
python3 -m fogspeed.camera_control
```

| Module | What it computes |
|---|---|
| [timing_curve](../fogspeed/timing_curve.py) | [Two speed rules at 107 times](RESULTS.md#timing-the-advice), with zero at image capture and the first report at +0.7 s |
| [action_gain](../fogspeed/action_gain.py) | Paired changes from acting before capture and from shortening the reporting delay |
| [visibility_images](../fogspeed/visibility_images.py) | [Estimation error](RESULTS.md#visibility-from-the-first-image) with repeated and distinct images reported separately |
| [camera_advice](../fogspeed/camera_advice.py) | Platoon outcomes for the first image, known visibility and advice at the first report |
| [camera_distance](../fogspeed/camera_distance.py) | Fixed limits at the same mean travel as the camera strategy |
| [camera_control](../fogspeed/camera_control.py) | A common 3.65 m/s limit on every road, including roads with a valid image estimate |

These commands use the recorded observations. Add `--simulate` to `timing_curve`, `camera_advice` or `camera_distance` to recompute the corresponding platoon simulations on a CPU. For a comparison against newly rendered views, see [front-camera inputs](EXPERIMENTS.md#front-camera-inputs).

## Matched traffic tests

The commands below reproduce the comparisons across four policies and the figures for detection, traffic and transfer.

```bash
python3 -m fogspeed.benchmark
python3 -m fogspeed.cohort
python3 -m fogspeed.inventory
python3 -m fogspeed.input_pairs
python3 -m fogspeed.risk
python3 -m fogspeed.matched
python3 -m fogspeed.pairs
python3 -m fogspeed.arrival
python3 -m fogspeed.braking_room
python3 -m fogspeed.braking_traffic
python3 -m fogspeed.braking_advice
python3 -m fogspeed.coordination
python3 -m fogspeed.advice_timing
python3 -m fogspeed.new_drivers
python3 -m fogspeed.travel
python3 -m fogspeed.limits
python3 -m fogspeed.fixed_comparison
python3 -m fogspeed.travel_transfer
python3 -m fogspeed.travel_bounds
python3 -m fogspeed.early_estimate
python3 -m fogspeed.start_conditions
python3 -m fogspeed.advice_deadline
python3 -m fogspeed.provisional_limits
python3 -m fogspeed.report_signal
python3 -m fogspeed.travel_by_visibility
python3 -m fogspeed.onsets
python3 -m fogspeed.calibrated_advice
python3 -m fogspeed.driver_dependence
python3 -m fogspeed.queue
python3 -m fogspeed.margin
python3 -m fogspeed.driver_margin
python3 -m fogspeed.participation
python3 -m fogspeed.advice_reach
python3 -m fogspeed.alert
python3 -m fogspeed.contact_curve
python3 -m fogspeed.contact_timing
python3 -m fogspeed.capture
python3 -m fogspeed.alert_times
python3 -m fogspeed.timing_response
python3 -m fogspeed.adoption
python3 -m fogspeed.shared_visibility
python3 -m fogspeed.visibility_timing
python3 -m fogspeed.dense
python3 -m fogspeed.dense_events
python3 -m fogspeed.capture_pairs
python3 -m fogspeed.roads
python3 -m fogspeed.steering
python3 -m fogspeed.steering_groups
python3 -m fogspeed.repair
python3 -m fogspeed.repair --paired
python3 -m fogspeed.steering_comparison
python3 -m fogspeed.steering_speed
python3 -m fogspeed.steering_brake
python3 -m fogspeed.repeatability
python3 -m fogspeed.repeatability --conventional
python3 -m fogspeed.repeatability --additional
python3 -m fogspeed.repeatability --sensitivity
python3 -m fogspeed.road_tasks
python3 -m fogspeed.observer_tasks
python3 -m fogspeed.observer_folds
python3 -m fogspeed.receipt
python3 -m fogspeed.reliability
python3 -m fogspeed.road_mix
python3 -m fogspeed.braking_capacity
python3 -m fogspeed.timing_intervals
python3 visuals/observer.py
python3 visuals/speed_grid.py speed.pdf
python3 visuals/arrival.py
python3 visuals/queue_plot.py
python3 visuals/reach_plot.py
python3 visuals/alert_plot.py
python3 visuals/limit_plot.py
python3 visuals/warning.py --followers
python3 visuals/transfer.py --steering
```

[Benchmark](../fogspeed/benchmark.py) reports the clear-weather checks, PandaSet transfer and fixed-speed inputs. [Cohort](../fogspeed/cohort.py) checks every street, weather, seed and configuration before reporting counts. [Matched](../fogspeed/matched.py) reports paired changes and confidence intervals by street. [Pairs](../fogspeed/pairs.py) gives the two components of the change in joint success. [Reliability](../fogspeed/reliability.py) calculates calibration error for the shared observer on real road images. [Road mix](../fogspeed/road_mix.py) gives every weather group the same vehicle prevalence and distance distribution.

Run `python3 -m fogspeed.cohort --simulate` to repeat the follower simulations from recorded speeds and verify the counts. [Compare the four policies online](https://tequila7437.github.io/FogSpeed/#traffic) or open `docs/index.html` from the downloaded repository and select **Traffic risk**.

### Conflicts and contact in following traffic

Run `python3 -m fogspeed.braking_capacity --simulate` to check whether early advice still reduces contact when each driver can brake at no more than 3.4 m/s². The command repeats both timings with the original driver limits and the common limit, reusing speeds and gaps at the end of the warm-up. The [records](../results/braking_capacity.jsonl.gz) include first contact and braking times for each platoon. Failed approaches count against both timings.

Run `python3 -m fogspeed.dense --simulate` to replay ten followers with the same driver parameters for conventional and calibrated fog at 10 m visibility. Each rendering uses 80 approaches, split evenly across the four policies. The main timing test includes the conventional fog runs. The additional calibrated runs form a separate comparison. `python3 -m fogspeed.dense_events` locates the first contact in these same replays relative to image capture and the first report. It also compares the approaches on which the vehicle stopped within the required gap and received a report under both renderings.

```bash
python3 -m fogspeed.following
python3 -m fogspeed.exposure
python3 -m fogspeed.advisory
python3 -m fogspeed.headstart
python3 -m fogspeed.budget
python3 -m fogspeed.advice_transfer
python3 -m fogspeed.headway
python3 -m fogspeed.driver_draws
python3 -m fogspeed.equal_speed
python3 -m fogspeed.following_law
python3 -m fogspeed.common_window
python3 -m fogspeed.open_road
python3 -m fogspeed.open_road --sensitivity
```

[Position](RESULTS.md#following-drivers) and [speed advice](RESULTS.md#speed-advice-for-the-followers) refer to the same ten drivers in a platoon. A conflict can occur without physical contact. The joint test for the immediate follower counts conflicts. The test of advice for ten drivers counts physical contacts.

[Braking and the traffic behind](RESULTS.md#braking-and-the-traffic-behind) uses the front camera at 2 Hz. The commands `braking_traffic`, `braking_advice` and `new_drivers` compare braking rules, speed advice and driver samples. The command `advice_timing` locates the first conflict in each replay. `travel` measures how far each platoon travels and counts contacts before and after the end of the recorded approach. `queue` identifies the vehicles involved in the first contact. The `margin` and `driver_margin` commands compare pairs of vehicles and distinct simulated drivers across the four extra samples. The [visibility error test](RESULTS.md#shared-errors-in-visibility) uses the three-camera observer at 10 Hz. Add `--simulate` to `braking_advice`, `new_drivers`, `travel`, `queue`, `margin` or `shared_visibility` to repeat the corresponding simulations.

The [fixed-limit comparison](RESULTS.md#fixed-limits-and-distance-traveled) uses the same 320 recorded approaches with two driver models. Add `--simulate` to `python3 -m fogspeed.limits` to replay all speed rules. Run `python3 visuals/limit_plot.py` to reproduce the figure.

[Advice timing](RESULTS.md#acting-before-the-first-report) changes the desired speed at the start, at a fixed time or on the observer's first report. Add `--simulate` to `python3 -m fogspeed.alert` to repeat the contact and conflict tests or to `python3 -m fogspeed.contact_curve` to rebuild the first contact times. `python3 -m fogspeed.alert_times` reconstructs the trajectories and compares the first contact to the first report.

Use `python3 -m fogspeed.advice_deadline --simulate` to rebuild first contact times from vehicle positions. The comparison leaves each lead trajectory fixed. A contact already recorded at the time of a warning remains a failure even if the warning prevents every subsequent contact. The minimum lead time is a necessary condition for matching the early success count.

Run `python3 -m fogspeed.provisional_limits --simulate` for a comparison with a common initial speed limit that can change at the first report. The program considers 14 rules that stay fixed, the same 14 with an update, and waiting for the report. The same probabilities apply on all approaches. The program recomputes the best mixture in each resample.

Run `python3 -m fogspeed.report_signal --simulate` to replay 540 approaches for each of three preset limits at the first report. The 1,620 entries retain the same vehicles, platoons and reporting times. Only the rule for the followers omits current visibility. The comparison keeps all 14 fixed rules and adds 42 choices that can switch at the report. The `ten` entry gives the result of using visibility from the start.

Run `python3 -m fogspeed.onsets --simulate` to repeat the five advice schedules for all 2,220 entries. The records include repeated replays with new platoons on the same driving trajectories. Each group reports paired gains and losses against advice at the start, immediate-follower conflicts, and travel over four and eight seconds. The command without `--simulate` recomputes the summaries from the archived events and checks the paired inputs.

Run `python3 -m fogspeed.calibrated_advice --simulate` to replay the five speed rules on the 240 approaches in calibrated fog. The analysis reuses the 80 approaches at 10 m and the 160 at 20 and 40 m. It keeps the trajectories and platoons fixed and counts each unsuccessful stop as 200 failures. Without `--simulate`, the command reads the contact outcomes and distances, checks the overlapping records, and recomputes the paired intervals.

Run `python3 -m fogspeed.driver_dependence --simulate` to pair the shortest sight distances with the longest and shortest reaction times in turn. Each pairing preserves all 2,000 values of each variable and uses a fresh 100 s warm-up. The conservative comparison uses the shortest sight distance in the model and the 99.5th percentile of reaction time.

Use `python3 -m fogspeed.start_conditions --simulate` to vary the initial speeds and gaps separately. Each of the 320 approaches uses the same 200 platoons. A constant-speed control replaces the test vehicle's trajectory with motion at 10 m/s up to the original report.

Run `python3 -m fogspeed.early_estimate --simulate` to check each contact, immediate conflict and travel distance against a fresh simulation. The 940 records contain four matched sets of approaches. An update changes the desired speed at the first report and leaves the driver's position, actual speed and visual range intact. Without a report, the driver keeps the initial advice.

The [transfer test](RESULTS.md#timing-on-the-transfer-streets) uses the offline observer and the driver sample assigned to each dataset. Run `python3 -m fogspeed.advice_transfer --simulate` to replay every approach at the two advice times.

The [image timing check](../fogspeed/capture.py) uses the capture times recorded for the same 320 trajectories. Run `python3 -m fogspeed.capture --simulate` to repeat both start times and check contact and conflict outcomes for every platoon. Run `python3 -m fogspeed.timing_response` to count contacts up to the report with different reaction times, visual ranges and following models.

[Staggered responses](../fogspeed/adoption.py) let individual drivers act at different times after the same advice. Run `python3 -m fogspeed.adoption --simulate` to check the original five schedules and the four delayed schedules against the outcome of every platoon.

[Partial participation](RESULTS.md#partial-participation) varies which followers use the speed advice. Run `python3 -m fogspeed.participation --simulate` to repeat the random and front versus rear assignments. Run `python3 -m fogspeed.advice_reach --simulate` to repeat the comparisons for the first four, five and six drivers. Use `python3 visuals/reach_panel.py` to count platoons once across the repeated approaches.

Run `python3 -m fogspeed.sequence --matched all` to recompute the [timing of the first conflict](../results/conflict_times.json) from the recorded speed traces. Each matrix pairs the same approach and driver with immediate visibility information in the rows and delayed information in the columns. The last row and column count drivers who avoid a conflict.

The [driver response check](RESULTS.md#driver-response-and-conflict-thresholds) uses the recorded gaps and speeds after warm-up, then repeats the warm-up with the improved driver model. Add `--simulate` to `python3 -m fogspeed.following_law` to repeat both comparisons and the speed advice tests.

## Earlier three-policy experiments

```bash
python3 -m fogspeed --archive
python3 -m fogspeed.check
python3 -m fogspeed.attribution
python3 -m fogspeed.followers
python3 -m unittest discover -s tests -v
```

| Command | Output |
|---|---|
| `fogspeed --archive` | The safe speeds and controller targets, chamber comparisons, policy failures by visibility, intervention counts, transfer results and a paired sign test |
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
python3 visuals/offset_plot.py
python3 visuals/warning.py
python3 visuals/replay.py
```

These commands rebuild the original plots, the timing and traffic figures and the self-contained [interactive page](../docs/index.html). The page works from disk and makes no data requests.

```bash
python3 -m pip install -r requirements/visuals.txt
python3 -m playwright install chromium
python3 visuals/check_replay.py
python3 visuals/replay.py --gif
```

The browser check verifies the embedded records against the released traces. It checks all 40 combinations of fog set, policy selection and action on the overview page. It exercises the selectors, playback controls and labels at widths of 320, 390, 768 and 1,200 pixels. The GIF shows all 129 states of the example pair and pauses at both reports. Installing `gifsicle` enables lossless optimization after encoding.

## Scope of the checks

The local tests exercise the equations on synthetic inputs, the controller on recorded queries, the command-line parsers on the full job list and the simulator interface with a test process. Rendering and fitting tests run when the numerical dependencies are available. To run the policies with fresh images and weights, follow the [experiment guide](EXPERIMENTS.md).
