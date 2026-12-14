# 1x2 splitter guidance schedule sweep

This runner completes the grid in `splitter_1by2_scheduling_coverage.ipynb`.
It samples from the existing sigma2_5_8 checkpoint; it does not train a new
model or supply model weights. The checkpoint and an operational CUDA,
PyTorch, MPI and Meep environment are required for real sampling.

## Experiment definition

Defaults preserve the notebook's model settings: grayscale, class conditioning,
dropout 0.1, learned sigma, 1,000 cosine diffusion steps, 60 sampling steps,
DPS guidance with normalized gradients, eta 1, and a 64 by 64 design.
There is one design per process so `final.npy` has an unambiguous evaluation.

| Class ID | Training sigma |
| --- | --- |
| 0 | 2 |
| 1 | 5 |
| 2 | 8 |

These class labels describe the training distribution, not a target splitting
ratio. The mapping follows the existing notebooks and sigma-prefixed training
filenames. Use a checkpoint trained with that same class mapping and architecture.

| Schedule | Guidance in sampling order | Guidance updates at 60 steps |
| --- | --- | --- |
| `constant` | eta at every entry | 59 |
| `middle-cut` | zero for normalized progress in [0.25, 0.75), eta elsewhere | 29 |
| `alternating` | eta, zero, eta, zero, ... | 30 |

Index 0 means the initial, noisiest sampling step. The final timestep is not a
guidance update. The existing sampler still performs its final binarization
and island-cleanup evaluations at timestep 0. Update counts are **not** counts
of physical Meep solves. The three default arrays are checked against the
`.npy` schedules already tracked in the repository.

Every schedule uses the same seeds (default 0, 1, 2) within every class. Adjust
the grid with `--seeds`, `--class-ids`, `--schedules`, `--steps`, `--eta`,
`--cut-start`, `--cut-end`, `--alternating-period` and `--inter-rate`.
Matching seeds control the initial random stream; they do not guarantee
bitwise reproducibility across CUDA, Meep or dependency versions.

## Launch and resume

From the repository root, first inspect the plan:

```bash
python schedule_sweep.py \
  --model-path ../models/sigma2_5_8/ema_0.9999_025000.pt \
  --dry-run
```

This prints the grid, schedule arrays, source hashes and an example command.
It does not create output directories, run inference or require model weights
to be present. A missing checkpoint appears as a null hash in the plan.

Then run in the existing environment on a Linux GPU server:

```bash
conda activate adjoint_diffusion
python schedule_sweep.py \
  --model-path ../models/sigma2_5_8/ema_0.9999_025000.pt \
  --output-dir log_sample/sim-guided/schedule-sweep
```

The launcher checks the checkpoint, imports the simulation dependencies and
tests each selected GPU before launching jobs. It runs one sampler process per
GPU. `--threads-per-job` controls CPU thread counts (default 1), and `--timeout`
sets a per-job time limit in seconds (default 0 means unlimited). Do not launch
the runner with `mpirun`; each sampler is a separate single-rank process.

The inherited `CUDA_VISIBLE_DEVICES` allocation is respected. With an allocation
of `2,7`, `--gpus 7` selects physical GPU 7; inside its child process it is
addressed as `cuda:0`. Without an inherited mask, `--gpus 0 1` uses GPUs 0 and 1.
W&B runs offline. Each attempt also gets its own working directory so the
legacy sampler's relative figures and scratch files cannot collide.

Use the identical command plus `--resume` after an interruption. Completed jobs
are skipped only if their process exited successfully and their evaluation CSV
and final design remain readable and valid. Failed or corrupt jobs run again
in a new attempt directory. Previous attempts are retained. A manifest mismatch
(including changed checkpoint contents or tracked source hashes) requires a
new output directory; results from different experiments are not combined.

Use only trusted `--sim-config` pickle files. For a custom 1x2 geometry,
`--nx` and `--ny` must match the Config's `Nx` and `Ny`, and be multiples of 8.
The default Config is 64 by 64. Geometry and physical validation remain the
responsibility of the simulation configuration.

## Outputs and analysis

| File | Contents |
| --- | --- |
| `manifest.json` | Grid, fixed settings, checkpoint/config paths and hashes, source hashes |
| `schedules/*.npy` | Exact arrays passed to the sampler |
| `jobs/<job>/status.json` | State, attempt, command, GPU, timestamps, runtime, exit code and errors |
| `jobs/<job>/attempts/<number>/process.log` | Sampler stdout and stderr |
| `jobs/<job>/attempts/<number>/final.npy` | Final evaluated design |
| `jobs/<job>/attempts/<number>/results/` | Existing simulator CSV, fields and configuration artifacts |
| `results.csv` | One row per planned job, including failed and pending jobs |
| `summary.csv` | Per-schedule/per-class counts and metric mean, sample SD and SEM |
| `paired_comparisons.csv` | Schedule-minus-constant differences using shared completed seeds |

The added `larger_output_share` is `max(ratio_1, 1 - ratio_1)`, matching the
notebook's measure of imbalance. Higher FoM is greater total transmission;
values of larger output share closer to 0.5 indicate a more even split. These
are different objectives, so inspect both. Metrics use the simulator's final
binarized, island-cleaned design.

Only verified completed jobs contribute numerical results. Each metric has its
own finite observation count; zero-transmission designs may have an undefined
ratio. Sample SD and SEM are blank for fewer than two valid observations.
Paired comparisons use each shared seed once and exclude unmatched failures.
These are descriptive statistics, not significance tests or evidence from a
completed physical experiment. Inspect failed/pending counts before drawing
conclusions; missing runs can bias the comparisons.

Rebuild CSVs without a GPU or the checkpoint:

```bash
python schedule_sweep.py \
  --output-dir log_sample/sim-guided/schedule-sweep \
  --collect-only
```

Exit status is 0 for a completed sweep, 1 for failed jobs, 2 for configuration
or preflight errors, and 130 for a keyboard interruption. For `--collect-only`,
0 means collection succeeded, not that every experiment finished.

## Validation and compute limits

```bash
python -m unittest discover -s tests -v
```

Tests compare schedule arrays with the repository's notebook outputs and run
a deliberately synthetic subprocess fixture to verify GPU assignment, process
isolation, status handling, timeouts, resume checks and summary arithmetic.
They require only Python and NumPy. The fixture's results are test data and are
not model predictions or photonics measurements.

A real smoke run must still be performed with the actual checkpoint and CUDA/
Meep installation before a full sweep. Neither model training nor photonics
sampling was executed in the development environment used for this change.
The existing `01-train.sh` remains the training entry point; training data and
GPU resources are separate prerequisites.
