# Guided photonics run 23931440

All four Slurm tasks completed on NVIDIA RTX A6000 GPUs using the
[five-class EMA checkpoint](../23743048/ema_0.9999_025000.pt) from
[training run 23743048](../23743048/). Each task used seed 0, `eta=1`, and 100
reverse steps with 99 guided steps. See the [run metadata](run.json) for the
checkpoint checksum and the original results archive names.

| Task | Experiment | Runtime (s) | Final sampler FoM | Device and field | Optical metrics |
| --- | --- | ---: | ---: | --- | --- |
| [0](slurm-guided-23931440_0.log) | [Direct splitter](splitter-direct/) | 1091.84 | -0.00075 | [PNG](splitter-direct/device_and_field.png) | [JSON](splitter-direct/metrics.json) |
| [1](slurm-guided-23931440_1.log) | [Crop-and-mirror splitter](splitter-crop-mirror/) | 1170.47 | -0.00548 | [PNG](splitter-crop-mirror/device_and_field.png) | [JSON](splitter-crop-mirror/metrics.json) |
| [2](slurm-guided-23931440_2.log) | [Direct crossing](crossing-direct/) | 818.27 | 0.99263 | [PNG](crossing-direct/device_and_field.png) | [JSON](crossing-direct/metrics.json) |
| [3](slurm-guided-23931440_3.log) | [D4-projected crossing](crossing-d4-projected/) | 1010.23 | 0.96976 | [PNG](crossing-d4-projected/device_and_field.png) | [JSON](crossing-d4-projected/metrics.json) |

The FoM values are rounded values from the sampler's final binarized and
island-deleted summaries. The splitter and crossing use different objective
functions. Each experiment directory contains `guidance.csv` with the stepwise
scores and gradient norms, `final.npy` and `physical_design.npy` with the device
masks, and `fields.npz` with the center-wavelength field data. It also contains
the sampled image and array, the guidance schedule, and the sampler's diagnostic
figures. The published logs redact cluster identifiers and filesystem paths.
In each `metrics.json`, `model_path` is relative to that experiment directory.
