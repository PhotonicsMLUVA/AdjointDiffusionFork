#!/bin/bash -l
#SBATCH --job-name=adjoint-symmetry-sample
#SBATCH --partition=gpu-a6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-symmetry-samples-%j.log

set -eo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the training directory}"
checkpoint="$(realpath -e -- "${1:-runs/23743048/ema_0.9999_025000.pt}")"
scripts="$(realpath -e -- "${2:-.}")"
output="$(dirname -- "$checkpoint")/samples/${SLURM_JOB_ID:?Submit with sbatch}"
package="$PWD/symmetry-samples-$SLURM_JOB_ID"
count=32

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi
run_python -c 'import torch; from mpi4py import MPI; torch.empty(1, device="cuda"); print("Sampling imports and CUDA allocation OK.")'

labels=(asymmetric mirror_x mirror_y D2 D4)
for id in "${!labels[@]}"; do
    label="${labels[$id]}"
    run_python -u "$scripts/image_sample.py" \
        --model_path "$checkpoint" --log_dir "$output/$label" \
        --gpu_id 0 --image_size 64 --dropout 0.1 --class_cond True --class_scheme symmetry \
        --gray_imgs True --learn_sigma True --diffusion_steps 1000 --noise_schedule cosine \
        --sim_guided False --timestep_respacing 100 --batch_size 8 --num_samples "$count" \
        --manual_class_id "$id" --save_img True --seed "$((20261203 + id))"
done

run_python -u "$scripts/evaluate_symmetry.py" "$output" --samples-per-class "$count"
run_python -c 'from pathlib import Path; from shutil import make_archive; import sys; folder = Path(sys.argv[1]); print(make_archive(sys.argv[2], "zip", folder.parent, folder.name))' "$output" "$package"
