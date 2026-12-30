# Data, software and acknowledgments

[Project](../README.md) · [Experiments](EXPERIMENTS.md) · [Bibliography](../references.bib) · [Access terms](../NOTICE.md)

## Real fog

The vehicle observations come from two datasets recorded in the Cerema fog chamber. We use road recordings to measure fluctuations in image intensity and check how well a model detects vehicles outside the chamber.

| Source | Contribution to this study |
|---|---|
| [Pixel-Accurate Depth Benchmark](https://github.com/gruberto/PixelAccurateDepthBenchmark) · [Gruber et al.](https://doi.org/10.1109/3DV.2019.00020) | The DENSE benchmark pairs images of fixed scenes with laser depth maps. We used the daylight scenes to compare simulated and real fog. |
| [REHEARSE](https://huggingface.co/datasets/RoadviewProject/REHEARSE/tree/main/REHEARSE/CE_dataset) · [ROADVIEW](https://roadview-project.eu/2025/01/08/rehearse-dataset-reinforcing-autonomous-driving-in-challenging-conditions/) · [Poledna et al.](https://doi.org/10.1109/IV55156.2024.10588491) | We used the vehicle recordings from Cerema under camera-side and street lamps. The archive is `CE_dataset/car.tar.gz`. |
| [Seeing Through Fog](https://github.com/princeton-computational-imaging/SeeingThroughFog) · Bijelic et al. | Road images provided measurements of noise in real fog and a check of observer accuracy. |
| [Adverse Conditions Dataset with Correspondences](https://acdc.vision.ee.ethz.ch/) · Sakaridis et al. | The fog subset provided road images for measuring noise. |
| [Zenseact Open Dataset](https://zod.zenseact.com/) · Alibeigi et al. | We measured noise in real fog and evaluated dehazing on recorded images with simulated fog. |

We thank the Cerema and ROADVIEW teams for the chamber recordings and the [ROADVIEW dataset tools](https://github.com/roadview-project/dataset_creator_OSI). Their records use the [Open Simulation Interface](https://github.com/OpenSimulationInterface/open-simulation-interface).

## Driving data and reconstructions

| Source | Contribution to this study |
|---|---|
| [nuScenes](https://www.nuscenes.org/nuscenes) · Motional, Caesar et al. | Recorded images for sight-distance estimates, dehazing and open-loop tests. Five pools of 100 scenes for fine-tuning the two chamber observers. HUGSIM reconstructions for policy evaluation on ten streets and for encoder training. |
| [PhysicalAI Autonomous Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) · NVIDIA | Twelve clips for testing the effects of fog and motion history on planned acceleration. |
| [PandaSet](https://github.com/scaleapi/pandaset-devkit) · Hesai and Scale AI · [Xiao et al.](https://doi.org/10.1109/ITSC48978.2021.9565009) | Eleven [reconstructed streets](https://huggingface.co/datasets/XDimLab/HUGSIM/tree/main/scenes/pandaset) for testing how speed control and distillation transfer to new streets. [GPS metadata](https://huggingface.co/datasets/georghess/pandaset/tree/e2e123aea3b3132c67f4b395ec6120f63e190271) for the road overlap check. |
| [Waymo Open Dataset](https://waymo.com/open/) · Waymo LLC | Reconstructed scenes for encoder training and validation, and for road-cue tests with Alpamayo 1.5. See the [Waymo terms](https://waymo.com/open/terms/) and `waymo_open_dataset` in the [bibliography](../references.bib). |
| [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/) · Liao et al. | Reconstructed scenes for encoder training and validation. |
| [HUGSIM](https://github.com/hyzhou404/HUGSIM) · [XDimLab scene collection](https://huggingface.co/datasets/XDimLab/HUGSIM/tree/main/scenes) | The simulator renders new views after each vehicle motion. Its four sets of street reconstructions supply the driving environments. |
| [3DRealCar](https://github.com/LiAutoAD/3DRealCar) · Du et al. · [HUGSIM vehicles](https://huggingface.co/datasets/XDimLab/HUGSIM/tree/main/3DRealCar) | We inserted the stationary vehicle `2024_07_05_16_13_43` in the stopped-car tests. |

The [external file manifest](../configs/assets.csv) records upstream repositories, revisions, sizes and SHA-256 checksums for 43 street archives, two vehicle files and two policy checkpoints. The [job manifest](../configs/jobs.csv) associates each drive with its scene and settings. The original datasets and model weights remain with their providers.

## Driving models

| Implementation | Weights and role |
|---|---|
| [NVIDIA Alpamayo 1.5](https://github.com/NVlabs/alpamayo1.5) · [Training recipes](https://github.com/NVlabs/alpamayo-recipes) | [Alpamayo-1.5-10B](https://huggingface.co/nvidia/Alpamayo-1.5-10B) for planning, question answering and the two fine-tuned chamber observers. |
| [UniAD](https://github.com/OpenDriveLab/UniAD) · OpenDriveLab | [UniAD 2.0 with ResNet-101](https://huggingface.co/OpenDriveLab/UniAD2.0_R101_nuScenes/tree/main/ckpts) for object tracks, planning and consistency distillation. |
| [NAVSIM](https://github.com/autonomousvision/navsim) · [HUGSIM client](https://github.com/hyzhou404/NAVSIM) | [Latent TransFuser](https://huggingface.co/autonomousvision/navsim_baselines/tree/main/ltf) for planning and consistency distillation. We use the seed-zero checkpoint. |
| [DrivoR](https://github.com/valeoai/DrivoR/tree/fc6e5aa144bbcb5a046e22c18f1bd5cf3af8634a) · Valeo.ai | [Driving on Registers, NAVSIM-v1, 25 epochs](https://github.com/valeoai/DrivoR/releases/tag/model_weights). We use the model with four cameras. |

The [NAVSIM benchmark](https://github.com/autonomousvision/navsim) uses data from [nuPlan](https://www.nuscenes.org/nuplan). We thank the model authors and dataset teams for sharing the checkpoints and the input conventions we use to run LTF and DrivoR. The [checkpoint instructions](EXPERIMENTS.md#drivor) give the DrivoR file name and digest.

## Other observers and preprocessing

We thank the teams that released the following models. Each link points to the checkpoint used in this study.

| Model | Role |
|---|---|
| [Cosmos-Reason2-8B](https://huggingface.co/nvidia/Cosmos-Reason2-8B) · NVIDIA | Chamber questions |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) · Qwen | Chamber questions |
| [InternVL3-8B-hf](https://huggingface.co/OpenGVLab/InternVL3-8B-hf) · OpenGVLab | Chamber questions |
| [LLaVA 1.6 Mistral 7B](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf) · LLaVA | Chamber questions |
| [Alpamayo 2 Super](https://huggingface.co/nvidia/Alpamayo2-Super) · [NVIDIA implementation](https://github.com/NVlabs/alpamayo2) | Vehicle mentions in the model's reasoning text |
| [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) | Relative depth for training images. We align the predictions with projected lidar measurements. |
| [SegFormer B4](https://huggingface.co/nvidia/segformer-b4-finetuned-cityscapes-1024-1024) · NVIDIA | Sky masks for depth processing using a model trained on [Cityscapes](https://www.cityscapes-dataset.com/). |

The [reference list](../references.bib) also credits the dark channel prior, guided filtering, simulated fog and the Intelligent Driver Model used in the follower analysis.

## Visibility and braking

[Hautière, Tarel, Lavenant and Aubert (2006)](https://doi.org/10.1007/s00138-005-0011-1) relate the inflection point of a road brightness profile to visibility. Our [implementation](../fogspeed/road_profile.py) samples the center of the road and trims extreme values in each row.

The [standard stopping rule](../fogspeed/advice_offset.py) uses 2.5 s for reaction and 3.4 m/s² for braking. See McCann and Fontaine, *Investigation of Driver Speed Choice and Crash Characteristics During Low Visibility Events*, Virginia Transportation Research Council, VTRC 17-R4 (2016). Both sources appear in the [bibliography](../references.bib).

## Funding and computing

The China Scholarship Council (CSC) supported Hongsen Cao through a doctoral scholarship. We thank QMUL Research-IT for supporting [Queen Mary's Apocrita high-performance computing facility](https://doi.org/10.5281/zenodo.438045).
