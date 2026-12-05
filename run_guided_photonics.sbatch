#!/bin/bash -l
#SBATCH --job-name=guided-photonics
#SBATCH --partition=gpu-a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-3%1
#SBATCH --output=slurm-guided-%A_%a.log

set -eo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the guided-photonics directory}"

modes=(splitter-direct splitter-crop-mirror crossing-direct crossing-d4-projected)
mode="${modes[${SLURM_ARRAY_TASK_ID:?Submit as a job array}]}"
checkpoint="$(realpath -e -- "${1:?Pass the trained five-class EMA checkpoint}")"
output="$PWD/log_sample/guided_photonics/$SLURM_ARRAY_JOB_ID/$mode"
package="$PWD/guided-$SLURM_ARRAY_JOB_ID-$mode"

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate adjoint_diffusion
set -u
runtime="$CONDA_PREFIX/lib/libstdc++.so.6"
if [[ ! -r "$runtime" ]]; then
    printf 'Conda C++ runtime is missing: %s\n' "$runtime" >&2
    exit 1
fi
run_python() {
    LD_PRELOAD="$runtime${LD_PRELOAD:+:$LD_PRELOAD}" python "$@"
}

export WANDB_MODE=offline
export MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
nvidia-smi
run_python -c 'import torch; from mpi4py import MPI; import meep.adjoint; torch.empty(1, device="cuda"); print("Guided sampling imports and CUDA allocation OK.")'
run_python -u guided_sampling_experiments.py "$mode" --model-path "$checkpoint" --log-dir "$output" \
    --timestep-respacing "${GUIDED_STEPS:-100}" --seed "${GUIDED_SEED:-0}"
run_python -c 'from pathlib import Path; from shutil import make_archive; import sys; p = Path(sys.argv[1]); print(make_archive(sys.argv[2], "zip", p.parent, p.name))' "$output" "$package"
