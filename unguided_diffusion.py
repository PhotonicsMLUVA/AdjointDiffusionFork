"""
Unguided sampling from a trained AdjointDiffusion checkpoint, at any image size.

No Meep simulation and no wandb: this only runs the diffusion model, so it takes
seconds and is meant to check what the trained prior produces on its own, e.g.
whether a model trained on 64x64 images keeps the same feature size on a 128x128 canvas.

Put this file in the repo root (next to image_sample.py) and run, for example:

    python3 sample_unguided.py --model_path log/ema_0.9999_023000.pt --image_size 128
    python3 sample_unguided.py --model_path log/ema_0.9999_023000.pt --image_size 64   # baseline to compare

The architecture flags must describe the network you TRAINED. The defaults below match
01-train.sh (64x64, channel_mult 1,2,3,4, attention at 16,8 px, learn_sigma, cosine schedule).
Attention placement is rescaled automatically so the same layers get attention at any --image_size.

Note: importing guided_diffusion pulls in meep and wandb at import time, so run this
inside the same conda environment as the rest of the repo.
"""

import argparse
import os

import numpy as np
import torch as th
from PIL import Image
from scipy.ndimage import label

from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)


def create_argparser():
    defaults = model_and_diffusion_defaults()
    defaults.update(
        # --- architecture / diffusion as trained (01-train.sh) ---
        gray_imgs=True,
        class_cond=True,                  # True for the sigma-conditioned model (has label_emb.weight)
        class_id=0,                       # class to sample: 0 = sigma 2, 1 = sigma 5, 2 = sigma 8 (ignored if class_cond False)
        learn_sigma=True,
        diffusion_steps=1000,
        noise_schedule="cosine",
        channel_mult="1,2,3,4",           # the 64x64 architecture; keep this for any --image_size
        # --- sampling ---
        image_size=128,                   # canvas size to SAMPLE at
        timestep_respacing="100",
        model_path="",
        out_dir="samples_unguided",
        num_samples=4,
        batch_size=4,
        seed=0,
        # --- trajectory: x_t and the Tweedie estimate x0_hat at every step ---
        save_trajectory=True,
        traj_every=1,                     # keep every k-th step (the first and last are always kept)
        traj_panels=10,                   # columns in the summary figure
        traj_gif=True,
        traj_frames=True,                 # also save every kept step as its own PNG
        traj_frame_scale=4,               # upscaling of those PNGs (1 = one image pixel per design pixel)
        # --- training geometry, used to rescale attention placement ---
        train_image_size=64,
        train_attention_resolutions="16,8",
    )
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


def run_lengths(binary, value):
    """Lengths of consecutive runs of `value` along every row and every column."""
    lengths = []
    for arr in (binary, binary.T):
        for line in arr:
            run = 0
            for v in line:
                if v == value:
                    run += 1
                elif run:
                    lengths.append(run)
                    run = 0
            if run:
                lengths.append(run)
    return np.array(lengths)


def describe(binary):
    """Simple statistics to compare feature size between canvas sizes."""
    _, n_islands = label(binary)        # 4-connected islands of high-index material
    solid = run_lengths(binary, 1)
    gaps = run_lengths(binary, 0)
    return {
        "fill": binary.mean(),
        "islands": n_islands,
        "islands_per_64x64": n_islands * (64 * 64) / binary.size,
        "mean_solid_run_px": solid.mean() if solid.size else 0.0,
        "mean_gap_run_px": gaps.mean() if gaps.size else 0.0,
    }


def save_trajectory(xt, x0, ts, out_prefix, n_panels=10, gif=True, frames=True, frame_scale=4):
    """xt, x0: (n_steps, H, W) arrays in model units [-1, 1]; ts: original timesteps (high -> low).
    Writes <prefix>_traj.npz, a two-row summary figure and optionally a side-by-side GIF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    np.savez_compressed(out_prefix + "_traj.npz", xt=xt, x0hat=x0, t=ts)
    to_img = lambda a: np.clip(a * 0.5 + 0.5, 0, 1)          # [-1, 1] -> [0, 1]; noisy x_t is clipped for display

    if frames:
        # One PNG per kept step and image: <prefix>_steps/step{k}_t{t}_xt.png and ..._x0hat.png
        # k = position in the sampling order (000 = first, noisiest step); t = original diffusion timestep.
        # Same orientation as the figure: x to the right, y up.
        frame_dir = out_prefix + "_steps"
        os.makedirs(frame_dir, exist_ok=True)
        nd = len(str(len(ts) - 1))
        for k, (a, b, t) in enumerate(zip(xt, x0, ts)):
            for name, arr in (("xt", a), ("x0hat", b)):
                img = Image.fromarray((to_img(arr).T[::-1] * 255).astype(np.uint8))
                if frame_scale > 1:
                    img = img.resize((img.width * frame_scale, img.height * frame_scale), Image.NEAREST)
                img.save(os.path.join(frame_dir, f"step{k:0{nd}d}_t{int(t):04d}_{name}.png"))

    idx = np.unique(np.linspace(0, len(ts) - 1, min(n_panels, len(ts))).round().astype(int))
    fig, axs = plt.subplots(2, len(idx), figsize=(1.6 * len(idx), 3.6), squeeze=False)
    for j, k in enumerate(idx):
        axs[0, j].imshow(to_img(xt[k]).T, cmap="gray", origin="lower", vmin=0, vmax=1, interpolation="nearest")
        axs[1, j].imshow(to_img(x0[k]).T, cmap="gray", origin="lower", vmin=0, vmax=1, interpolation="nearest")
        axs[0, j].set_title(f"t = {ts[k]}", fontsize=9)
        for a in axs[:, j]:
            a.set_xticks([]); a.set_yticks([])
    axs[0, 0].set_ylabel("x_t", fontsize=10)
    axs[1, 0].set_ylabel("x̂₀ (Tweedie)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_prefix + "_traj.png", dpi=150)
    plt.close(fig)

    if gif:
        scale = 4                                                    # upscale for viewing
        gap = np.ones((xt.shape[2], 2))                              # white separator, image height = Ny
        frames = []
        for a, b in zip(xt, x0):                                     # left: x_t, right: x0_hat (same orientation as the figure)
            frame = np.concatenate([to_img(a).T[::-1], gap, to_img(b).T[::-1]], axis=1)
            img = Image.fromarray((frame * 255).astype(np.uint8))
            frames.append(img.resize((img.width * scale, img.height * scale), Image.NEAREST))
        frames[0].save(out_prefix + "_traj.gif", save_all=True, append_images=frames[1:],
                       duration=60, loop=0)


def main():
    args = create_argparser().parse_args()
    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = th.device("cuda" if th.cuda.is_available() else "cpu")

    # Keep attention at the same downsample factors as in training:
    # factor = train_image_size // res  ->  res_at_new_size = image_size // factor
    factors = [args.train_image_size // int(r) for r in args.train_attention_resolutions.split(",")]
    args.attention_resolutions = ",".join(str(args.image_size // f) for f in factors)
    print(f"image_size {args.image_size}, channel_mult {args.channel_mult}, "
          f"attention_resolutions {args.attention_resolutions} (downsample factors {factors})")

    model, diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(th.load(args.model_path, map_location="cpu"))
    model.to(device).eval()

    os.makedirs(args.out_dir, exist_ok=True)
    stats = []
    n_done = 0
    while n_done < args.num_samples:
        n = min(args.batch_size, args.num_samples - n_done)
        shape = (n, 1, args.image_size, args.image_size)
        x = th.randn(*shape, device=device)                     # x_T
        model_kwargs = {"y": th.full((n,), args.class_id, device=device, dtype=th.long)} if args.class_cond else {}

        # Plain ancestral sampling: the same update as p_sample without any guidance.
        T = diffusion.num_timesteps
        tmap = getattr(diffusion, "timestep_map", list(range(T)))   # respaced index -> original timestep
        traj_xt, traj_x0, traj_t = [], [], []
        for i in reversed(range(T)):
            t = th.full((n,), i, device=device, dtype=th.long)
            with th.no_grad():
                out = diffusion.p_mean_variance(model, x, t, clip_denoised=True, model_kwargs=model_kwargs)
            if args.save_trajectory and (i % args.traj_every == 0 or i == T - 1):
                traj_xt.append(x[:, 0].cpu().numpy())                 # noisy image x_t entering this step
                traj_x0.append(out["pred_xstart"][:, 0].cpu().numpy())  # Tweedie estimate of x_0 from x_t
                traj_t.append(int(tmap[i]))
            if i > 0:
                x = out["mean"] + th.exp(0.5 * out["log_variance"]) * th.randn_like(x)
            else:
                x = out["mean"]

        eps = (x.clamp(-1, 1) * 0.5 + 0.5).squeeze(1).cpu().numpy()   # design values in [0, 1]
        for k in range(n):
            idx = n_done + k
            raw = eps[k]
            binary = (raw > 0.5).astype(np.uint8)
            tag = f"{args.image_size}px_{idx:03d}" + (f"_class{args.class_id}" if args.class_cond else "")
            np.save(os.path.join(args.out_dir, f"sample_{tag}.npy"), raw)
            if args.save_trajectory:
                save_trajectory(np.stack(traj_xt)[:, k], np.stack(traj_x0)[:, k], np.array(traj_t),
                                os.path.join(args.out_dir, f"sample_{tag}"),
                                n_panels=args.traj_panels, gif=args.traj_gif,
                                frames=args.traj_frames, frame_scale=args.traj_frame_scale)
            Image.fromarray((raw * 255).astype(np.uint8)).save(
                os.path.join(args.out_dir, f"sample_{tag}_raw.png"))
            Image.fromarray(binary * 255).save(
                os.path.join(args.out_dir, f"sample_{tag}_binary.png"))
            s = describe(binary)
            stats.append(s)
            print(f"[{tag}] fill {s['fill']:.2f} | islands {s['islands']} "
                  f"({s['islands_per_64x64']:.1f} per 64x64 area) | "
                  f"mean solid run {s['mean_solid_run_px']:.1f} px | mean gap run {s['mean_gap_run_px']:.1f} px")
        n_done += n

    keys = ["fill", "islands_per_64x64", "mean_solid_run_px", "mean_gap_run_px"]
    print("\naverage over samples:")
    for key in keys:
        print(f"  {key}: {np.mean([s[key] for s in stats]):.2f}")
    print(f"\nsaved to {args.out_dir}/  (white = high-index material, black = low-index)")


if __name__ == "__main__":
    main()
