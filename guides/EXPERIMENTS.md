# Running the experiments

[Project](../README.md) · [Recorded results](REPRODUCE.md) · [Dataset and model access](SOURCES.md)

## Trace a drive from its ID

```bash
python3 experiments/run.py drive 0732
python3 experiments/assets.py drive 0732
```

The first command prints the simulator arguments, scenario, policy request and output paths. The second lists the external scene and car files. These commands use only the Python standard library.

The [job list](../configs/jobs.csv) links every ID to a [scenario](../configs/scenarios.json), a [driver and policy configuration](../configs/setups.json) and a fluctuation seed. The Alpamayo clients use [planner requests](../configs/requests.json) to set sampling, history, speed and observer parameters.

## Simulator and policy environments

The driving experiments run on Linux with NVIDIA GPUs. The HUGSIM experiments used Python 3.11, PyTorch 2.4.1 and CUDA 11.8. The simulator, Alpamayo and UniAD run in separate processes. Install the native dependencies in the corresponding environment using the upstream instructions at the revisions below.

| Component | Revision | Setup |
|---|---|---|
| [HUGSIM](https://github.com/hyzhou404/HUGSIM/tree/62c690d39fd90020e68a196bd8bcc1c4d4191f2e) | `62c690d` | Install the simulator, including `hugsim_env`, gsplat, simple-knn and tiny-cuda-nn. Launch `experiments/run.py` with this Python interpreter. |
| [Alpamayo 1.5](https://github.com/NVlabs/alpamayo1.5/tree/7a8f1c781a826f09be53e1e211f26e947ec18019) | `7a8f1c7` | Use the NVIDIA inference environment with bfloat16 and FlashAttention 2 support. Select its Python interpreter with `FOGSPEED_ALPAMAYO`. |
| [UniAD 2.0](https://github.com/OpenDriveLab/UniAD/tree/609ee083ea51c3521c323f1279dfc4cee0e60467) | `609ee08` | Use the upstream MMDetection3D and MMCV environment. Set `FOGSPEED_UNIAD` to its Python interpreter. The code uses the released shift convention. |
| [LTF client](https://github.com/hyzhou404/NAVSIM/tree/ca0ca7e4368646d8f7b86fb1fdaa1862c946176f) | `ca0ca7e` | Use the HUGSIM environment with `timm==1.0.11` or set `FOGSPEED_LTF` to a compatible Python interpreter. `FOGSPEED_LTF_OVERLAY` can point to a separate directory containing timm. |
| [Alpamayo recipes](https://github.com/NVlabs/alpamayo-recipes/tree/6172113260522fbf290db85e21989b0cdb5302b6) | `6172113` | Install `recipes/alpamayo1_5_sft` in a separate training environment for the two chamber observers. |
| [Alpamayo 2 Super](https://github.com/NVlabs/alpamayo2/tree/beb2977d9a7e9d66837d4a3ad5144ff59de37519) | `beb2977` | The chamber analysis also evaluates vehicle mentions from this model. |

The default simulation workspace is `work/`. Set `FOGSPEED_HOME` to an absolute path to use a different disk. The following commands create fresh upstream checkouts in the workspace. Install the components you plan to run.

```bash
export FOGSPEED_HOME="$PWD/work"
mkdir -p "$FOGSPEED_HOME/third_party"
(
  cd "$FOGSPEED_HOME/third_party"
  git clone --recursive https://github.com/hyzhou404/HUGSIM.git HUGSIM
  git -C HUGSIM checkout 62c690d39fd90020e68a196bd8bcc1c4d4191f2e
  git -C HUGSIM submodule update --init --recursive
  git clone https://github.com/OpenDriveLab/UniAD.git UniAD
  git -C UniAD checkout 609ee083ea51c3521c323f1279dfc4cee0e60467
  git clone https://github.com/hyzhou404/NAVSIM.git NAVSIM
  git -C NAVSIM checkout ca0ca7e4368646d8f7b86fb1fdaa1862c946176f
)
```

Use the [Alpamayo model card](https://huggingface.co/nvidia/Alpamayo-1.5-10B) to request checkpoint access and sign in locally with the Hugging Face client. The default checkpoint ID is `nvidia/Alpamayo-1.5-10B`. To read your own local copy, set `FOGSPEED_CHECKPOINT` to its directory.

## External inputs

The [asset manifest](../configs/assets.csv) pins the upstream files available for reproduction. The download helper uses Hugging Face Hub and checks each file against its SHA-256 digest. Obtain the permissions required by the [original providers](SOURCES.md) before downloading. The manifest covers HUGSIM scenes and the LTF and UniAD weights. Alpamayo access is separate.

```bash
python3 -m pip install huggingface_hub
python3 experiments/assets.py drive 0732 --fetch --prepare
```

The helper stores source files under `work/downloads/`. It unpacks the selected scenes under `work/data/scenes_unz/` and links the car under `work/data/3DRealCar/`. Keep the downloads in place. With local files already available, `--verify` checks their sizes and digests, and `--prepare` builds the working layout. Preparation leaves existing targets intact.

```text
work/
  third_party/{HUGSIM,NAVSIM,UniAD}/
  data/scenes_unz/{nuscenes,pandaset,waymo,kitti360}/
  data/3DRealCar/2024_07_05_16_13_43/
  weights/{ltf_seed_0_state.pth,uniad_base_e2e.pth}
  outputs/
```

For LTF, preparation uses PyTorch to extract 669 state entries from `ltf_seed_0.ckpt`. Run `python3 experiments/assets.py all` to inspect the complete list. The files total 24.87 GB before unpacking. All 63 scenario definitions disable the high-definition map.

## Run the paired example

With the simulator environment active and the Alpamayo interpreter configured, launch the two policies separately.

```bash
python3 experiments/run.py drive 1284 --execute
python3 experiments/run.py drive 0732 --execute
python3 -m fogspeed.compare 1284 0732
```

Each job creates a fresh `work/outputs/drives/ID/` directory containing its settings, logs, samples and final outcome. A second launch with the same output path stops before writing. Choose a fresh workspace for a new run.

The [comparison tool](../fogspeed/compare.py) checks the street, target, fog and timestamps before scoring the new trace. It keeps the original clear-path eligibility mask fixed. It reports the largest speed discrepancy over common samples, exact agreement of the released fields and agreement of scored events. Use `--exact` to fail on any recorded difference. Use `--all` to require all 4,058 runs.

## Train the policy encoders

The two distillation experiments use 19 training streets and three validation streets. The street IDs in both sets are disjoint from the 21 evaluation streets. The [recording jobs](../configs/recordings.csv) specify the reference speeds, perturbations and seeds.

This split applies to encoder distillation. All ten nuScenes streets in the driving tests belong to the training split used for the original UniAD model. We used these streets to develop the transfer procedure and select the LTF weights. The [held-out seeds](RESULTS.md#driving-records) give new runs on the same streets.

PandaSet adds eleven streets. After selecting the LTF encoder, we evaluated it in open loop on 15 PandaSet streets, including these eleven. All UniAD configurations use a nuScenes map cache on PandaSet, so the map prior does not describe the PandaSet streets.

```bash
python3 experiments/assets.py record ltf
python3 experiments/assets.py record uniad
python3 experiments/run.py record 1
python3 experiments/run.py train ltf
python3 experiments/run.py train uniad
```

For a full training run, prepare the inputs and collect the clear-weather records before launching the trainers.

```bash
set -e
python3 experiments/assets.py record ltf --fetch --prepare
python3 experiments/assets.py record uniad --fetch --prepare
for row in $(seq 1 308); do
  python3 experiments/run.py record "$row" --execute
done
python3 experiments/run.py train ltf --execute
python3 experiments/run.py train uniad --execute
```

The teacher sees a clear view. The student sees the same view with probability 0.25. Otherwise the trainer samples conventional or calibrated fog with equal probability and draws visibility log-uniformly from 8 to 60 m. Both trainers freeze the teacher and batch-normalization statistics.

| Student | Frames | Trainable components | Schedule | Archived training record |
|---|---:|---|---|---|
| LTF | 5,362 | ResNet-34 image encoder | Six epochs, batches of eight, initial learning rate `2e-5` | [LTF](../configs/distillation_ltf.json) |
| UniAD | 1,873 | ResNet-101 backbone and feature pyramid | Three epochs, four frames per update, initial learning rate `1e-5` | [UniAD](../configs/distillation_uniad.json) |

The trained checkpoints go to `outputs/train_ltf/ltf_dl3_ft.pth` and `outputs/train_uniad/uniad_ud_ft.pth` under the simulation workspace. The jobs marked `distilled` or `distilled_layer` in [the run index](../results/runs.csv) read those files.

## Train the two chamber observers

We compare the fine-tuned model (FT) and its dense-fog variant (FT-D) in the fog chamber. Their [500 training scenes](../experiments/configs/observer_scenes.csv) exclude the [30 clear, 30 rainy and 30 nighttime nuScenes scenes](../experiments/configs/eval_sets.json) reserved for observer evaluation.

The closed-loop safety layer uses the original NVIDIA Alpamayo 1.5 checkpoint. For driving tests, leave `FOGSPEED_CHECKPOINT` unset or point it to a local copy of the original model.

The camera preprocessing and observer scripts use `experiments/data/` independently of the simulator workspace. Place nuScenes v1.0-trainval under `experiments/data/nuscenes/`, including samples, sweeps, lidar and metadata. Use the nuScenes devkit, PyTorch, Transformers, Pillow, NumPy and SciPy for preparation. The [scene list](../experiments/configs/observer_scenes.csv) fixes the within-pool order. The [exclusion file](../experiments/configs/eval_sets.json) guards the three reserved nuScenes lists.

```bash
set -e
for pool in v2 v3a v3b v3c v3d; do
  python3 experiments/observers.py prepare "$pool" --execute
done
```

This step links four timestamps for each of three cameras, estimates sky masks and aligns relative depth with projected lidar. It checks all 6,000 colour and depth pairs. Use NVIDIA's `scripts/convert_checkpoint.py to-a1` in the recipes checkout to convert Alpamayo 1.5 for training. Set `--input` to the downloaded checkpoint and `--output` to the absolute path of `experiments/data/Alpamayo-1.5-10B-A1-format`.

Run the following commands in the Alpamayo training environment. They use low-rank adapters of rank 16 for 450 steps. The two variants differ in visibility, 40–150 m for FT and 10–150 m for FT-D.

```bash
python3 experiments/observers.py train ft --seed 42 --execute
python3 experiments/observers.py merge ft --seed 42 --execute
python3 experiments/observers.py train ftd --seed 42 --execute
python3 experiments/observers.py merge ftd --seed 42 --execute
```

The merged checkpoint for each observer is in `experiments/outputs/observers/<variant>_<seed>/inference/`. The chamber scripts accept the checkpoint through the question-answering client. For independent repetitions, the launcher also accepts seeds 43 and 44.

## Additional analyses

For junction replays, set `FOGSPEED_NODE_LABEL` to distinguish compute nodes. The `host` field defaults to `unspecified`.

The research scripts use `experiments/` as their project root. Their individual input manifests depend on the external recordings and intermediate detections. The following links identify the code paths for each measurement. The [compact results](RESULTS.md) provide the fitted observations and driving traces used by the CPU analyses.

| Measurement | Entry points |
|---|---|
| Chamber rendering and calibration | [Chamber inputs](../experiments/scripts/wS4_common.py), [daylight](../experiments/scripts/wS4_gruber_render.py), [lamp settings](../experiments/scripts/wS4_rehearse_render.py), [lighting-specific rules](../experiments/scripts/wS12_render_arms.py) |
| Observer responses | [Alpamayo questions](../experiments/scripts/wQ_vqa_probe2.py), [other models](../experiments/scripts/wQ_vlm_panel.py), [real-road observations](../experiments/scripts/wP_p22_stf_gate.py) |
| Sight distance | [Frame matching](../experiments/scripts/wP_u1_verdict.py), [joint measurements](../experiments/scripts/wP_rs_verdict.py), [reasoning text](../experiments/scripts/wP_rsc_verdict.py) |
| Tracking and braking | [Simulator driver](../experiments/cluster_hugsim/cl_fog_p01.py), [tracker](../experiments/cluster_hugsim/ctrl_pp.py), [control law](../experiments/cluster_hugsim/clients/g8_law.py) |
| Motion history | [Open-loop queries](../experiments/scripts/wP_hsp.py), [junction replay](../experiments/scripts/wP_rpy.py) |
| Following vehicles | [Traffic simulation](../experiments/scripts/wS9_sim.py), [trajectory comparison](../experiments/scripts/wS9d_run.py) |
