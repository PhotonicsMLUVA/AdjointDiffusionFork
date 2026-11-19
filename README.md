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

To train the no conditional model, I ran generate_datasets.py once, set `DATA_DIR = datasets/` and then set `--class_cond = False`, `GPU_ID = 0`. 

For the conditional model, I ran generate_datasets.py three times and changed the `k` value in the script (sigma in the paper) to match the ones they used 2, 5, and 8 and then ran rename_datasets.sh to give the files the right naming for training. Then i ran with all the same settings as the no conditional model except for `--class_cond=True` this time.

For the conditional model with 3 different sigma values, i ran for 24000 iterations which took ~10 hours IIRC.

After I reached the desired number of iterations I just `CTRL-C` and delete all the checkpoint files which arent the latest ones since they cumulatively take up a large majority of the 100GB that you're allowed to have on these servers.

## Sampling
In the original code, the two simulations showcased in the paper are basically hardcoded as the only two available options. Thats how `01-sample.sh` works there's a `--sim-type` parameter which can only be one of two things.

I removed this and rewrote `image_sample.py` as a function which can be called by another script, and the simulation gets passed as a parameter. Thats what `image_sample_new.py` is. `1x2_example.ipynb` uses the function i made in `image_sample_new`.

`image_sample_new.py` works exactly the same as `image_sample.py` just as a function call with the function that sets up and runs the simulation as a parameter. All of the parameters passed with `args` are the same as they are in `image_sample.py` and `01-sample.sh`.


