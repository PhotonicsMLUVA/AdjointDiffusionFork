## Setting up on cs compute servers. 
I use the NoMachine as a jumping off point / for editing and hosting jupyter notebook servers.

https://www.cs.virginia.edu/computing/doku.php?id=nx_lab

The bottom of this page shows how to make a jupyter notebook server:

https://www.cs.virginia.edu/computing/doku.php?id=software_modules

Once im logged in I do:
```bash
module load miniforge
```

And then activate the environment:
```bash
conda activate adjoint_diffusion
```

For training and sampling, I first ssh into one of the gpu servers from the NoMachine server and run the above two commands again. The training and sampling code will fail to run if you try to run it on the NoMachine server or a server without GPUs obviously.

As far as i can tell, anything you do on one server is immediately synced with all the other servers, so i make edits in the NoMachine server and then run the scripts on the gpu server.

This goes for the notebooks also. The jupyter notebook servers should be run from the gpu server.

## To set up environment
basically whats in the original readme, but with some caveats. The original readme is in original_items directory on this repo for reference.

```bash
conda create -n adjoint_diffusion -c conda-forge pymeep pymeep-extras python=3.9 
conda activate adjoint_diffusion
```

```bash
pip install torch torchvision
```

```bash
pip install -r requirements.txt
```

I got an error when installing the requirements for mpi4py, so i removed it from the requirements and ran the pip install on that package alone and that worked:

```bash
pip install mpi4py
```

## Training
I basically did what the original readme says. In 01-train.sh, LOG_DIR is the place where all the model checkpoints will be saved.

To train the no conditional model, I ran dataset_generation.py once, set `DATA_DIR = datasets/` and then set `--class_cond = False`, `GPU_ID = 0`.

For the conditional model, I ran dataset_generation.py three times and changed the `k` value in the script (sigma in the paper) to match the ones they used 2, 5, and 8 and then ran rename_dataset.sh to give the files the right naming for training. Then i ran with all the same settings as the no conditional model except for `--class_cond=True` this time.

For the conditional model with 3 different sigma values, i ran for 24000 iterations which took ~10 hours IIRC.

After I reached the desired number of iterations I just `CTRL-C` and delete all the checkpoint files which arent the latest ones since they cumulatively take up a large majority of the 100GB that you're allowed to have on these servers.

## Sampling
In the original code, the two simulations showcased in the paper are basically hardcoded as the only two available options. Thats how `01-sample.sh` works there's a `--sim-type` parameter which can only be one of two things.

I removed this and rewrote `image_sample.py` as a function which can be called by another script, and the simulation gets passed as a parameter. Thats what `image_sample_new.py` is. `1x2_example.ipynb` uses the function i made in `image_sample_new`.

`image_sample_new.py` works exactly the same as `image_sample.py` just as a function call with the function that sets up and runs the simulation as a parameter. All of the parameters passed with `args` are the same as they are in `image_sample.py` and `01-sample.sh`.


## Reproduce the 64×64 sigma-conditioned model

Run from the repository root on a Linux machine with the environment above.
Install Jupyter with `pip install notebook` if you plan to run the notebooks.
Use `export WANDB_MODE=offline` to keep sampling logs local.

Generate the original three dataset classes in a fresh dataset directory and train with the settings in `01-train.sh`.

```bash
for k in 2 5 8; do
    python dataset_generation.py --k "$k" --label-sigma
done
python image_train.py --data_dir datasets/64 --log_dir log/sigma2_5_8 \
    --gpu_id 0 --dropout 0.1 --class_cond True --gray_imgs True \
    --learn_sigma True --diffusion_steps 1000 --noise_schedule cosine \
    --lr 1e-4 --batch_size 128 --microbatch 64
```

The filename prefixes assign class IDs 0, 1, and 2 for k=2, 5, and 8. For the
notebooks, use the matching EMA checkpoint at
`../models/sigma2_5_8/ema_0.9999_025000.pt` or set `model_path` in each
notebook to your EMA checkpoint. Training saves an EMA checkpoint every 1,000
steps and continues until stopped. The original README also links to the
[upstream pretrained models](https://zenodo.org/records/15399997).

Launch `jupyter notebook` from the repository root and run all cells in
`no_adjoint_example.ipynb` and `splitter_1by2_example.ipynb`. The first notebook
uses a zero-gradient callback and 100 reverse steps per class. The second uses
the Meep 1×2 splitter and 25 reverse steps per class, then evaluates the saved
designs and plots the fields. Each notebook uses 1,000 base diffusion steps.

## Train and sample with symmetry conditioning

```bash
python dataset_generation.py --symmetry --seed 0
python image_train.py --data_dir datasets_symmetry/64/sigma5 --log_dir log/symmetry_k5 \
    --gpu_id 0 --dropout 0.1 --class_cond True --class_scheme symmetry --gray_imgs True \
    --learn_sigma True --diffusion_steps 1000 --noise_schedule cosine \
    --lr 1e-4 --batch_size 128 --microbatch 64
python image_sample.py --model_path log/symmetry_k5/ema_0.9999_025000.pt \
    --log_dir log_sample/symmetry_k5/D4 --gpu_id 0 --dropout 0.1 \
    --class_cond True --class_scheme symmetry --gray_imgs True --learn_sigma True \
    --diffusion_steps 1000 --noise_schedule cosine --timestep_respacing 100 \
    --manual_class_id 4 --batch_size 1 --num_samples 1 --save_img True
```

The generator uses k=5 for every image and writes 6,000 binary PNGs per class
by default. Use `--count` to change the number per class and `--output-root` to
generate another dataset. The final thresholded image must match its class
exactly. Designs are indexed as `[x, y]`, as in the Meep splitter.

| ID | Folder | Exact symmetry |
| --- | --- | --- |
| 0 | `asymmetric` | Identity only |
| 1 | `mirror_x` | Reflection across the x-axis (reverse y) |
| 2 | `mirror_y` | Reflection across the y-axis (reverse x) |
| 3 | `D2` | Both axis reflections and 180° rotation |
| 4 | `D4` | Both axis reflections, both diagonal reflections, and all quarter rotations |

The symmetry model learns from one class label per image. Its samples can be
checked for exact symmetry with `guided_diffusion.symmetry.classify_symmetry`
after binarization.

### Trained five-class model

The [Rivanna training run](runs/23743048/) contains the step-25,000 EMA
checkpoint, training metrics, Slurm output, and configuration. Install Git LFS
and run `git lfs pull` to download the weights. The model was trained from
scratch on 30,000 masks at `k=5` with symmetry as its class condition.

On Rivanna, submit `sample_symmetry.sbatch` from the repository directory with
your Slurm allocation and checkpoint path. The job generates 32 unguided
samples per class with 100 reverse steps and fixed class-specific seeds.
`evaluate_symmetry.py` thresholds saved grayscale pixels at 128, reports exact
class matches and pixel mismatch rates, and saves a contact sheet. It reports
constant masks separately because they satisfy every symmetry trivially.

The [local CPU sampling results](runs/23743048/samples/) include the original
grayscale PNGs, binarized contact sheets, and exact class counts. The mismatch
column reports the worst pixel disagreement over the requested symmetry
transforms, averaged over the samples in each class.

### Guided splitter and crossing experiments

Use `run_guided_photonics.sbatch` with the trained symmetry EMA checkpoint. The
four Slurm array tasks use the same seed, normalized DPS gradients, `eta=1`, and
100 reverse steps. `--image_size 64` keeps the trained U-Net architecture while
the sampler's `nx` and `ny` specify the generated grid.

| Task | Model condition | Sampler grid | Simulated design |
| --- | --- | --- | --- |
| 0 | `mirror_x` | 128×64 | Use the full splitter mask |
| 1 | `mirror_x` | 128×64 | Crop the first 32 columns and mirror inside the splitter |
| 2 | `D4` | 64×64 | Use the full square crossing mask |
| 3 | `D4` | 64×64 | Average D4 orbits during guidance and binarize the physical mask |

The splitters use the notebook's five wavelengths from 1510 to 1590 nm. Guidance
excites input 1 and the final splitter measurements also test input 2. The
crossing uses four identical waveguides and maximizes west-to-east through power
minus north and south crosstalk and reflection over the same band. A square grid
supports the quarter-turns in D4. The mirrored splitter uses the transpose of the
crop and mirror operations for its gradient. The D4 averaging operator is its
own adjoint.

Each task writes its outputs to `runs/<slurm-array-job-id>/<experiment>/`.
The directory contains `guidance.csv`, `final.npy`, `physical_design.npy`,
`metrics.json`, `fields.npz`, and `device_and_field.png`. The launcher also creates
a results ZIP for each task. `metrics.json` reports symmetry
mismatch separately for the raw sampler output and the realized binary device.

The four completed Rivanna tasks for array 23931440 are documented in the
[guided run archive](runs/23931440/). They used the step-25,000 symmetry EMA from
[training run 23743048](runs/23743048/).
