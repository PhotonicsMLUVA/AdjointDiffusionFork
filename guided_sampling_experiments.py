"""Compare direct and symmetry-constrained photonic designs from the trained checkpoint."""

import argparse
import csv
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np

from guided_diffusion.symmetry import SYMMETRY_GROUPS, SYMMETRY_LABELS, square_transforms


MODES = (
    "splitter-direct", "splitter-crop-mirror", "crossing-direct", "crossing-d4-projected",
)


def design_input(design, shape, crop):
    weights = np.asarray(design).reshape(shape)
    return weights[:, :shape[1] // 2] if crop else weights


def crop_mirror_callback(simulate, shape):
    """Crop on entry and apply the transpose of that crop to the half-grid gradient."""
    def simulate_full(design, *args, **kwargs):
        half = design_input(design, shape, crop=True)
        fom, half_gradient = simulate(half, *args, **kwargs)
        half_gradient = np.asarray(half_gradient).reshape(half.shape)
        gradient = np.zeros(shape, dtype=half_gradient.dtype)
        gradient[:, :half.shape[1]] = half_gradient
        return fom, gradient.ravel()
    return simulate_full


def experiment(mode):
    if mode.startswith("splitter-"):
        from meep_sims import splitter_2by2_3dB as module

        crop = mode == "splitter-crop-mirror"
        cfg = module.Config(Nx=128, Ny_half=32, n_wavelengths=5, wavelength_spacing=0.02,
                            mirror_design=crop)
        return module, cfg, (128, 64), "mirror_x", crop

    from meep_sims import waveguide_crossing as module

    cfg = module.Config(enforce_d4=mode == "crossing-d4-projected")
    return module, cfg, (64, 64), "D4", False


def symmetry_mismatch(design, label):
    transforms = square_transforms(design)
    return {name: float(np.mean(design != transforms[name])) for name in SYMMETRY_GROUPS[label]}


def json_value(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def save_device_plot(output, raw, device, fields, cfg):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    extent = [-cfg.Dx / 2, cfg.Dx / 2, -cfg.Dy / 2, cfg.Dy / 2]
    for axis, image, title in zip(axes[:2], (raw, device), ("Final sampler mask", "Simulated device")):
        axis.imshow(image.T, origin="lower", extent=extent, interpolation="nearest", cmap="binary", vmin=0, vmax=1)
        axis.set_title(title)
    field = axes[2].imshow(fields["intensity"].T, origin="lower", extent=fields["extent"], cmap="magma")
    axes[2].set_title(f"{fields['component']} intensity at {cfg.center_wavelength:.2f} µm")
    fig.colorbar(field, ax=axes[2], shrink=0.65)
    for axis in axes:
        axis.set_xlabel("x (µm)")
        axis.set_ylabel("y (µm)")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def run(args):
    model_path = args.model_path.resolve(strict=True)
    output = args.log_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    os.environ["WANDB_MODE"] = "offline"
    os.environ.setdefault("MPLBACKEND", "Agg")

    from guided_diffusion import logger
    import image_sample_new
    import wandb

    module, cfg, shape, label, crop = experiment(args.mode)
    callback = module.make_sampler_sim(cfg)
    if crop:
        callback = crop_mirror_callback(callback, shape)

    with (output / "guidance.csv").open("w", newline="", encoding="utf-8") as stream:
        trace = csv.writer(stream)
        trace.writerow(("reverse_timestep", "final_pass", "figure_of_merit", "gradient_norm"))

        def record(design, t, *callback_args, **kwargs):
            fom, gradient = callback(design, t, *callback_args, **kwargs)
            if np.asarray(gradient).size != np.prod(shape):
                raise ValueError(f"Expected a {shape} sampler gradient, got {np.shape(gradient)}")
            if not np.isfinite(fom) or not np.isfinite(gradient).all():
                raise ValueError(f"Non-finite simulation value at reverse timestep {t}")
            trace.writerow((t, kwargs.get("flag_last", False), fom, np.linalg.norm(gradient)))
            stream.flush()
            return fom, gradient

        sampler_args = image_sample_new.create_argparser().parse_args([
            "--model_path", str(model_path), "--log_dir", str(output), "--gpu_id", args.gpu_id,
            "--image_size", "64", "--nx", str(shape[0]), "--ny", str(shape[1]),
            "--class_cond", "True", "--class_scheme", "symmetry", "--manual_class_id", str(SYMMETRY_LABELS.index(label)),
            "--gray_imgs", "True", "--learn_sigma", "True", "--dropout", "0.1",
            "--diffusion_steps", "1000", "--noise_schedule", "cosine",
            "--timestep_respacing", str(args.timestep_respacing), "--tsr", str(args.timestep_respacing),
            "--eta", str(args.eta), "--sim_guided", "True", "--guidance_type", "dps", "--use_normed_grad", "True",
            "--batch_size", "1", "--num_samples", "1", "--seed", str(args.seed), "--save_img", "True",
        ])
        logger.configure(dir=str(output))
        try:
            images, _ = image_sample_new.run_sampling(sampler_args, logger, record)
        finally:
            wandb.finish()

    raw = np.load(output / "final.npy", allow_pickle=False).reshape(shape) >= 0.5
    device = module.full_design(design_input(raw, shape, crop), cfg) >= 0.5
    np.save(output / "physical_design.npy", device.astype(np.uint8))
    metrics = {
        "mode": args.mode,
        "model_path": str(model_path),
        "seed": args.seed,
        "reverse_steps": args.timestep_respacing,
        "eta": args.eta,
        "condition": label,
        "sample_shape": shape,
        "device_shape": device.shape,
        "raw_sample_mismatch": symmetry_mismatch(images[0, :, :, 0] >= 128, label),
        "final_sampler_mask_mismatch": symmetry_mismatch(raw, label),
        "physical_device_mismatch": symmetry_mismatch(device, label),
    }
    if args.mode.startswith("splitter-"):
        evaluation_cfg = replace(cfg, mirror_design=False)
        metrics["input_1"] = module.evaluate(device, evaluation_cfg)
        metrics["input_2"] = module.evaluate(device, replace(evaluation_cfg, input_port=2))
    else:
        evaluation_cfg = replace(cfg, enforce_d4=False)
        metrics["west_input"] = module.evaluate(device, evaluation_cfg)
    (output / "metrics.json").write_text(json.dumps(json_value(metrics), indent=2) + "\n", encoding="utf-8")

    fields = module.get_fields(device, evaluation_cfg)
    np.savez_compressed(output / "fields.npz", **fields)
    save_device_plot(output / "device_and_field.png", raw, device, fields, evaluation_cfg)
    print(f"Saved guided results to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--timestep-respacing", type=int, default=100)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-id", default="0")
    args = parser.parse_args()
    if not 2 <= args.timestep_respacing <= 1000:
        parser.error("--timestep-respacing must be between 2 and 1000")
    if not np.isfinite(args.eta) or args.eta <= 0:
        parser.error("--eta must be positive and finite")
    run(args)


if __name__ == "__main__":
    main()
