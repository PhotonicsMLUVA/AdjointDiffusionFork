#!/bin/bash -l
#SBATCH --job-name=adjoint-symmetry
#SBATCH --partition=gpu-a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.log

set -euo pipefail

module load miniforge

run_python() {
    conda run --no-capture-output -n adjoint_diffusion bash -c '
        set -e
        runtime="$CONDA_PREFIX/lib/libstdc++.so.6"
        if [[ ! -r "$runtime" ]]; then
            printf "Conda C++ runtime is missing: %s\n" "$runtime" >&2
            exit 1
        fi
        printf "Using Conda C++ runtime: %s\n" "$runtime"
        export LD_PRELOAD="$runtime${LD_PRELOAD:+:$LD_PRELOAD}"
        exec python "$@"
    ' adjoint-python "$@"
}

if [[ "${1:-}" == "--check" ]]; then
    run_python -c 'import torch; from mpi4py import MPI; import meep.adjoint; print("Training imports OK.")'
    exit 0
fi

cd -- "${SLURM_SUBMIT_DIR:?Submit from the unpacked training directory}"
data_dir="$PWD/datasets_symmetry/64/sigma5"
run_dir="$PWD/runs/${SLURM_JOB_ID:?Submit this script with sbatch}"

for label in asymmetric mirror_x mirror_y D2 D4; do
    if [[ ! -s "$data_dir/$label/5999.png" ]]; then
        printf "Training data is missing or incomplete for %s\n" "$label" >&2
        exit 1
    fi
done

nvidia-smi
run_python -c 'import torch; from mpi4py import MPI; import meep.adjoint; torch.empty(1, device="cuda"); print("Training imports and CUDA allocation OK.")'
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
unset DIFFUSION_TRAINING_TEST

resume_args=()
if [[ -n "${1:-}" ]]; then
    checkpoint="$(realpath -e -- "$1")"
    checkpoint_dir="$(dirname -- "$checkpoint")"
    checkpoint_name="$(basename -- "$checkpoint")"
    if [[ ! "$checkpoint_name" =~ ^model([0-9]{6})\.pt$ ]]; then
        printf "Resume from a modelNNNNNN.pt checkpoint.\n" >&2
        exit 1
    fi
    step="${BASH_REMATCH[1]}"
    run_python -c \
        'from pathlib import Path; import sys, zipfile; missing = [p for p in map(Path, sys.argv[1:]) if not zipfile.is_zipfile(p)]; sys.exit("Missing or incomplete checkpoints: " + ", ".join(map(str, missing)) if missing else 0)' \
        "$checkpoint" "$checkpoint_dir/ema_0.9999_$step.pt" "$checkpoint_dir/opt$step.pt"
    resume_args=(--resume_checkpoint "$checkpoint")
fi

mkdir -p "$run_dir"
echo "Training logs and checkpoints: $run_dir"
run_python -u image_train.py \
    --data_dir "$data_dir" --log_dir "$run_dir" \
    --gpu_id 0 --image_size 64 --dropout 0.1 --class_cond True --class_scheme symmetry \
    --gray_imgs True --learn_sigma True --diffusion_steps 1000 --noise_schedule cosine \
    --lr 1e-4 --batch_size 128 --microbatch 16 --lr_anneal_steps 25000 \
    --save_interval 2000 "${resume_args[@]}"

ema="$run_dir/ema_0.9999_025000.pt"
test -s "$ema"
printf "Training completed. EMA checkpoint at %s\n" "$ema"
