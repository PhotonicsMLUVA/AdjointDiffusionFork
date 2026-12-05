# Guided photonics run 23931440

All four Slurm tasks completed on NVIDIA RTX A6000 GPUs using the
[five-class EMA checkpoint](../23743048/ema_0.9999_025000.pt) from
[training run 23743048](../23743048/). Each task used seed 0, `eta=1`, and 100
reverse steps with 99 guided steps. See the [run metadata](run.json) for the
checkpoint checksum and the original results archive names.

| Task | Experiment | Runtime (s) | Final sampler FoM |
| --- | --- | ---: | ---: |
| [0](slurm-guided-23931440_0.log) | Direct splitter | 1091.84 | -0.00075 |
| [1](slurm-guided-23931440_1.log) | Crop-and-mirror splitter | 1170.47 | -0.00548 |
| [2](slurm-guided-23931440_2.log) | Direct crossing | 818.27 | 0.99263 |
| [3](slurm-guided-23931440_3.log) | D4-projected crossing | 1010.23 | 0.96976 |

The FoM values are rounded values from the sampler's final binarized and
island-deleted summaries. The splitter and crossing use different objective
functions. Device masks, field plots, and transmission metrics are in the
per-task results archives on Rivanna. The published logs redact cluster
identifiers and filesystem paths.
