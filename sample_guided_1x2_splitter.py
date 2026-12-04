"""
Guided sampling with the 1x2 splitter simulation, recording every quantity in the guided update so it
can be looked at step by step. Same update as the guided p_sample (DPS):

    x0_hat      = Tweedie estimate from x_t                  (U-Net, with autograd)
    g_design    = dFoM/d(design) at x0_hat                   (Meep adjoint, design = x0_hat*0.5+0.5)
    g_xt        = VJP of g_design through x0_hat(x_t)        (one backward pass through the U-Net)
    guidance    = eta * g_xt / max|g_xt|                     (normalized gradient)
    x_prev_ung  = mu(x_t) + sigma z                          (ordinary ancestral step: the renoised image)
    x_prev      = x_prev_ung + guidance                      (what is fed back into the model)

To show how the FoM changed the design, each guided step also denoises both x_prev_ung and x_prev at
the next timestep (two extra U-Net forwards, no extra simulation):

    dx0_hat     = x0_hat(x_prev) - x0_hat(x_prev_ung)        (change of the denoised estimate due to the FoM)

Saved per sample (in out_dir/sample_<tag>_*):
    _trace.npz   all arrays above, the FoM at every step and the timesteps, plus |field|^2 at the steps
                 where it was computed (field, field_steps)
    _trace.png   summary figure: one row per quantity, n_panels steps, plus FoM vs step. The last row is
                 |field|^2 of x0_hat at the design wavelength (get_fields: one extra forward simulation per
                 frame step, i.e. --gif_frames simulations per sample)
    _trace.gif   all quantities side by side, labelled (t on x_t, FoM on the field, max |value| on the
                 gradient panels)
    _<name>.gif  the same, one GIF per quantity (xt, x0hat, g_design, guidance, dx0hat, x_prev, field)
                 GIF frames and figure columns are spread over the guided steps, denser at the start
                 (--gif_frames, --frame_density), since that is where the FoM changes most
    _steps/      one PNG per step and quantity: step###_t####_<name>.png

Run from the repo root, next to image_sample.py, e.g.

    python3 sample_guided_trace.py --model_path log/ema_0.9999_025000.pt --sim_module splitter_1by2 \\
        --nx 64 --ny 64 --class_id 1 --eta 1.0 --timestep_respacing 100

The sim module must provide make_sampler_sim(cfg) and a Config (or SplitterConfig) dataclass with Nx, Ny.
Pass --sim_cfg path/to/sim_cfg.pkl to reuse the exact configuration of an earlier run.
"""

import argparse
import importlib
import os
import pickle
from time import time

import numpy as np
import torch as th
from PIL import Image

from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)


QUANTITIES = [  # (key, label, kind): kind "img" = design-valued in [-1, 1], "div" = signed, own symmetric scale
    ("xt", "x_t (input)", "img"),
    ("x0hat", "x̂₀ (Tweedie)", "img"),
    ("g_design", "dFoM/d(design)", "div"),
    ("guidance", "η·ĝ on x_t", "div"),
    ("dx0hat", "Δx̂₀ from FoM", "div"),
    ("x_prev", "x_t−1 (fed back)", "img"),
]


def create_argparser():
    defaults = model_and_diffusion_defaults()
    defaults.update(
        # --- architecture / diffusion as trained ---
        gray_imgs=True,
        class_cond=True,
        learn_sigma=True,
        diffusion_steps=1000,
        noise_schedule="cosine",
        channel_mult="1,2,3,4",
        image_size=64,                    # size the network was built with (keeps attention placement)
        train_image_size=64,
        train_attention_resolutions="16,8",
        timestep_respacing="100",
        model_path="",
        # --- sampling ---
        nx=64,                            # design pixels along x (sim Nx)
        ny=64,                            # design pixels along y (sim Ny)
        class_id=0,
        num_samples=1,
        seed=0,
        out_dir="samples_guided_trace",
        # --- guidance (same meaning as in the guided p_sample) ---
        sim_module="splitter_1by2",
        sim_cfg="",                       # optional pickled Config to use instead of Config(Nx=nx, Ny=ny)
        eta=1.0,
        eta_file="",                      # optional .npy schedule, one value per sampling step (noisiest first)
        inter_rate=1,                     # guide every inter_rate-th step
        stoptime=0.0,                     # no guidance once t <= stoptime * num_timesteps
        # --- output ---
        traj_panels=10,                   # columns in the summary figure
        traj_gif=True,
        traj_frames=True,                 # one PNG per step and quantity
        traj_frame_scale=4,
        gif_frames=40,                    # frames in the GIFs (= steps with a field simulation)
        frame_density=2.5,                # 1 = evenly spaced; larger = more frames early, where the FoM rises
        gif_ms=150,                       # duration of one GIF frame (ms)
        save_fields=True,                 # |field|^2 of x0_hat via get_fields, at the GIF frame steps
    )
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


# ----------------------------------------------------------------------------- simulation

def load_sim(args):
    mod = importlib.import_module(args.sim_module)
    if args.sim_cfg:
        with open(args.sim_cfg, "rb") as fh:
            cfg = pickle.load(fh)
    else:
        Cfg = getattr(mod, "Config", None) or getattr(mod, "SplitterConfig")
        cfg = Cfg(Nx=args.nx, Ny=args.ny)
    if (cfg.Nx, cfg.Ny) != (args.nx, args.ny):
        raise ValueError(f"sim config is {cfg.Nx}x{cfg.Ny} but --nx/--ny is {args.nx}x{args.ny}")
    return mod.make_sampler_sim(cfg), cfg, mod


def eta_schedule(args, T):
    if not args.eta_file:
        return np.full(T, args.eta)
    sched = np.load(args.eta_file).astype(float).ravel()
    if len(sched) != T:
        sched = np.interp(np.linspace(0, 1, T), np.linspace(0, 1, len(sched)), sched)
    return sched


# ----------------------------------------------------------------------------- frame selection

def select_frames(candidates, count, density=2.5):
    """Pick about `count` steps from `candidates` (sorted sampling steps), denser at the start:
    position = (n-1) * u**density with u evenly spaced in [0, 1]. density 1 = evenly spaced,
    larger = more frames in the first steps. The first and last candidates are always included."""
    cand = np.asarray(sorted(candidates))
    if len(cand) <= count:
        return cand
    u = np.linspace(0, 1, count)
    pos = np.round((len(cand) - 1) * u ** density).astype(int)
    for j in range(1, count):                       # early positions collide: push them apart so that
        pos[j] = max(pos[j], pos[j - 1] + 1)        # exactly `count` distinct steps are kept
    pos[-1] = len(cand) - 1
    for j in range(count - 2, -1, -1):
        pos[j] = min(pos[j], pos[j + 1] - 1)
    return cand[pos]


# ----------------------------------------------------------------------------- saving

GRAD_KEYS = ("g_design", "guidance", "dx0hat")


def _rgb(arr, kind, vmax=None):
    """(nx, ny) array -> uint8 RGB image, x to the right and y up."""
    import matplotlib.cm as cm
    a = arr.T[::-1]
    if kind == "field":                                  # |field|^2 on a shared scale (vmax)
        return (cm.jet(np.clip(a / vmax, 0, 1))[..., :3] * 255).astype(np.uint8)
    if kind == "img":
        g = np.clip(a * 0.5 + 0.5, 0, 1)
        return (np.stack([g] * 3, -1) * 255).astype(np.uint8)
    m = np.abs(a).max()
    v = 0.5 + 0.5 * a / m if m > 0 else np.full_like(a, 0.5)
    return (cm.RdBu_r(v)[..., :3] * 255).astype(np.uint8)


def _font(size):
    from PIL import ImageFont
    try:
        import matplotlib.font_manager as fm
        return ImageFont.truetype(fm.findfont("DejaVu Sans"), size)    # has the x̂, η, Δ, ² glyphs
    except Exception:
        return ImageFont.load_default()


def _with_header(tile, lines, font, line_h):
    """Put a white header with centered text lines above an RGB tile."""
    from PIL import ImageDraw
    w = tile.shape[1]
    head = Image.new("RGB", (w, line_h * len(lines) + 6), "white")
    draw = ImageDraw.Draw(head)
    for j, text in enumerate(lines):
        tw = draw.textlength(text, font=font)
        draw.text(((w - tw) / 2, 3 + j * line_h), text, font=font, fill="black")
    return np.concatenate([np.asarray(head), tile], axis=0)


def _fmt_fom(v):
    return "FoM n/a" if v is None or not np.isfinite(v) else f"FoM = {v:.4f}"


def save_trace(tr, out_prefix, frame_steps, panel_steps, gif=True, frames=True, frame_scale=4, gif_ms=150):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    np.savez_compressed(out_prefix + "_trace.npz", frame_steps=np.asarray(frame_steps), **tr)
    ts, fom, guided = tr["t"], tr["fom"], tr["guided"]
    n = len(ts)
    field_at = {}                                              # step -> |field|^2
    if "field" in tr:
        field_at = {int(k): f for k, f in zip(tr["field_steps"], tr["field"])}
        fvmax = max(f.max() for f in field_at.values())        # one color scale for the whole run
    has_field = bool(field_at)

    # ---- one PNG per step and quantity (every step; the field where it was computed)
    if frames:
        d = out_prefix + "_steps"
        os.makedirs(d, exist_ok=True)
        nd = len(str(n - 1))
        for k in range(n):
            for key, _, kind in QUANTITIES:
                img = Image.fromarray(_rgb(tr[key][k], kind))
                if frame_scale > 1:
                    img = img.resize((img.width * frame_scale, img.height * frame_scale), Image.NEAREST)
                img.save(os.path.join(d, f"step{k:0{nd}d}_t{int(ts[k]):04d}_{key}.png"))
            if k in field_at:
                Image.fromarray(_rgb(field_at[k], "field", fvmax)).save(
                    os.path.join(d, f"step{k:0{nd}d}_t{int(ts[k]):04d}_field.png"))

    # ---- summary figure: one row per quantity at panel_steps (denser at the start), FoM curve at the bottom
    idx = [k for k in panel_steps if (k in field_at or not has_field)]
    nq = len(QUANTITIES)
    nr, nc = nq + int(has_field), len(idx)
    fig = plt.figure(figsize=(1.7 * nc + 1.6, 1.55 * nr + 2.4))
    gs = fig.add_gridspec(nr + 1, nc, height_ratios=[1] * nr + [1.3], hspace=0.35, wspace=0.08)
    for r, (key, label, kind) in enumerate(QUANTITIES):
        for c, k in enumerate(idx):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(_rgb(tr[key][k], kind), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(f"t = {ts[k]}\n{_fmt_fom(fom[k])}", fontsize=8)
            if kind == "div":
                ax.text(0.98, 0.03, f"±{np.abs(tr[key][k]).max():.2g}", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=6, color="k",
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
    if has_field:
        for c, k in enumerate(idx):
            ax = fig.add_subplot(gs[nq, c])
            ax.imshow(_rgb(field_at[k], "field", fvmax), interpolation="bilinear")
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel("|field|²", fontsize=8)
    ax = fig.add_subplot(gs[nr, :])
    steps = np.arange(n)
    ax.plot(steps[guided], fom[guided], "o-", ms=2, label="guided steps (x̂₀)")
    if np.isfinite(fom[-1]) and not guided[-1]:
        ax.plot(steps[-1], fom[-1], "*", ms=10, c="tab:red", label="final design")
    for k in idx:
        ax.axvline(k, color="gray", lw=0.4, alpha=0.5)             # where the panels and frames are
    ax.set_xlabel("sampling step (0 = noisiest)")
    ax.set_ylabel("FoM")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.savefig(out_prefix + "_trace.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if not gif:
        return

    # ---- GIFs at frame_steps: one per quantity, plus all side by side
    font_size = max(11, 4 * frame_scale)
    font, line_h = _font(font_size), int(font_size * 1.3)
    gif_steps = [k for k in frame_steps if (k in field_at or not has_field)]

    def tile(key, kind, k):
        if key == "field":
            img = Image.fromarray(_rgb(field_at[k], "field", fvmax))
        else:
            img = Image.fromarray(_rgb(tr[key][k], kind))
        h = tr["xt"][k].shape[1] * frame_scale                     # every tile gets the design's height
        w = max(1, round(img.width * h / img.height))
        return np.asarray(img.resize((w, h), Image.BILINEAR if key == "field" else Image.NEAREST))

    def value_line(key, k, standalone):
        t_txt = f"t = {int(ts[k])}"
        if key == "xt":
            return t_txt
        if key == "field":
            txt = _fmt_fom(fom[k])
        elif key in GRAD_KEYS:
            txt = f"max |·| = {np.abs(tr[key][k]).max():.2e}"
        else:
            txt = ""
        if standalone:                                             # own GIF: always say which step it is
            return f"{t_txt} · {txt}" if txt else t_txt
        return txt

    items = [(key, label, kind) for key, label, kind in QUANTITIES]
    if has_field:
        items.append(("field", "|field|²", "field"))

    def save_gif(frames_, path):
        frames_[0].save(path, save_all=True, append_images=frames_[1:], duration=gif_ms, loop=0)

    for key, label, kind in items:                                 # 1) one GIF per quantity
        frames_ = [Image.fromarray(_with_header(tile(key, kind, k), [label, value_line(key, k, True)], font, line_h))
                   for k in gif_steps]
        save_gif(frames_, f"{out_prefix}_{key}.gif")

    sep = 6                                                        # 2) everything side by side
    frames_ = []
    for k in gif_steps:
        tiles = [_with_header(tile(key, kind, k), [label, value_line(key, k, False)], font, line_h)
                 for key, label, kind in items]
        h = tiles[0].shape[0]
        parts = []
        for tl in tiles:
            parts += [tl, np.full((h, sep, 3), 255, np.uint8)]
        frames_.append(Image.fromarray(np.concatenate(parts[:-1], axis=1)))
    save_gif(frames_, out_prefix + "_trace.gif")


# ----------------------------------------------------------------------------- main loop

def main():
    args = create_argparser().parse_args()
    th.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = th.device("cuda" if th.cuda.is_available() else "cpu")

    factors = [args.train_image_size // int(r) for r in args.train_attention_resolutions.split(",")]
    args.attention_resolutions = ",".join(str(args.image_size // f) for f in factors)
    model, diffusion = create_model_and_diffusion(**args_to_dict(args, model_and_diffusion_defaults().keys()))
    model.load_state_dict(th.load(args.model_path, map_location="cpu"))
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    sim, cfg, mod = load_sim(args)
    if args.save_fields and not hasattr(mod, "get_fields"):
        raise AttributeError(f"{args.sim_module} has no get_fields(design, cfg)")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "sim_cfg.pkl"), "wb") as fh:
        pickle.dump(cfg, fh)

    T = diffusion.num_timesteps
    tmap = getattr(diffusion, "timestep_map", list(range(T)))
    etas = eta_schedule(args, T)
    np.save(os.path.join(args.out_dir, "eta_schedule.npy"), etas)
    mk = {"y": th.full((1,), args.class_id, device=device, dtype=th.long)} if args.class_cond else {}
    shape = (1, 1, args.nx, args.ny)

    # steps (0 = noisiest) that get guidance; frames and panels are chosen among them, denser at the start
    guided_steps = [st for st in range(T) if etas[st] > 0 and (T - 1 - st) % args.inter_rate == 0
                    and (T - 1 - st) > args.stoptime * T]
    cands = sorted(set(guided_steps) | {T - 1})                  # the final design is always included
    frame_steps = [int(k) for k in select_frames(cands, args.gif_frames, args.frame_density)]
    panel_steps = [int(k) for k in select_frames(frame_steps, args.traj_panels, args.frame_density)]
    print(f"GIF frames at steps {frame_steps}")

    def denoise(x, i, grad=False):
        t = th.full((1,), i, device=device, dtype=th.long)
        with th.set_grad_enabled(grad):
            return diffusion.p_mean_variance(model, x, t, clip_denoised=True, model_kwargs=mk)

    for s in range(args.num_samples):
        x = th.randn(*shape, device=device)
        rec = {key: [] for key, _, _ in QUANTITIES}
        rec.update(t=[], fom=[], guided=[], eta=[])
        rec["field"] = []

        for i in reversed(range(T)):
            step = (T - 1) - i
            eta = float(etas[step])
            guide = eta > 0 and i % args.inter_rate == 0 and i > args.stoptime * T

            xt = x.detach().clone().requires_grad_(guide)
            out = denoise(xt, i, grad=guide)
            x0hat = out["pred_xstart"]
            noise = th.randn_like(x)
            nonzero = 1.0 if i > 0 else 0.0
            x_prev_ung = (out["mean"] + nonzero * th.exp(0.5 * out["log_variance"]) * noise).detach()

            g_design = np.zeros((args.nx, args.ny))
            guidance = th.zeros_like(x)
            fom = np.nan
            if guide:
                t0 = time()
                design = x0hat.detach().cpu().numpy() * 0.5 + 0.5
                fom, g = sim(design, i, "trace")
                g_design = np.asarray(g, dtype=float).reshape(args.nx, args.ny)
                g_t = th.from_numpy(g_design).float().to(device).reshape(x0hat.shape)
                # chain rule: design = x0hat*0.5 + 0.5; the constant 0.5 disappears in the normalization
                g_xt = th.autograd.grad(x0hat, xt, grad_outputs=0.5 * g_t)[0]
                guidance = eta * g_xt / g_xt.abs().amax().clamp_min(1e-12)
                print(f"sample {s} step {step:3d} (t={tmap[i]:4d}): FoM {fom:.4f}  ({time() - t0:.1f}s)")

            x_prev = (x_prev_ung + guidance).detach()

            # effect of the guidance on the denoised estimate, judged at the next timestep
            if guide and i > 0:
                dx0 = (denoise(x_prev, i - 1)["pred_xstart"] - denoise(x_prev_ung, i - 1)["pred_xstart"])
                dx0 = dx0[0, 0].cpu().numpy()
            else:
                dx0 = (guidance[0, 0].cpu().numpy() if guide else np.zeros((args.nx, args.ny)))   # last step: direct change

            rec["xt"].append(x[0, 0].detach().cpu().numpy())
            rec["x0hat"].append(x0hat[0, 0].detach().cpu().numpy())
            rec["g_design"].append(g_design)
            rec["guidance"].append(guidance[0, 0].cpu().numpy())
            rec["dx0hat"].append(dx0)
            rec["x_prev"].append(x_prev[0, 0].cpu().numpy())
            rec["t"].append(int(tmap[i])); rec["fom"].append(fom)
            rec["guided"].append(guide); rec["eta"].append(eta)

            # final step is not guided: get its FoM from a forward run so the last frame has one
            if i == 0 and not guide and hasattr(mod, "evaluate"):
                rec["fom"][-1] = float(mod.evaluate(x0hat.detach().cpu().numpy()[0, 0] * 0.5 + 0.5, cfg)["fom"])

            # |field|^2 of the design just simulated (x0_hat), at the GIF frame steps
            fld = None
            if args.save_fields and step in frame_steps:
                fld = mod.get_fields(x0hat.detach().cpu().numpy()[0, 0] * 0.5 + 0.5, cfg)["intensity"]
            rec["field"].append(fld)

            x = x_prev

        fields = rec.pop("field")
        tr = {k: np.array(v) for k, v in rec.items()}
        have = [k for k, f in enumerate(fields) if f is not None]
        if have:
            tr["field"] = np.stack([fields[k] for k in have])
            tr["field_steps"] = np.array(have)
        final = (x.clamp(-1, 1) * 0.5 + 0.5)[0, 0].cpu().numpy()
        tag = f"{s:03d}_class{args.class_id}" if args.class_cond else f"{s:03d}"
        prefix = os.path.join(args.out_dir, f"sample_{tag}")
        np.save(prefix + "_final.npy", final)
        save_trace(tr, prefix, frame_steps, panel_steps, gif=args.traj_gif,
                   frames=args.traj_frames, frame_scale=args.traj_frame_scale, gif_ms=args.gif_ms)
        print(f"sample {s}: saved {prefix}_*  (last guided FoM {tr['fom'][tr['guided']][-1] if tr['guided'].any() else np.nan:.4f})")


if __name__ == "__main__":
    main()
