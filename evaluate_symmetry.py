"""Measure exact symmetry of unmodified samples after binarization."""

import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from guided_diffusion.symmetry import (
    SYMMETRY_GROUPS,
    SYMMETRY_LABELS,
    classify_symmetry,
    square_transforms,
)


def load_samples(directory, class_id, count):
    path = directory / f"samples_{count}x64x64x1.npz"
    with np.load(path, allow_pickle=False) as data:
        images = data["arr_0"]
        labels = data["arr_1"]
    if images.shape != (count, 64, 64, 1) or images.dtype != np.uint8:
        raise ValueError(f"Expected {count} grayscale 64x64 byte images in {path}")
    if labels.shape != (count,) or not np.all(labels == class_id):
        raise ValueError(f"Expected {count} labels with class ID {class_id} in {path}")
    return images[..., 0] >= 128


def evaluate_image(mask, requested):
    if mask.all() or not mask.any():
        observed = "constant"
    else:
        observed = classify_symmetry(mask) or "other"
    transforms = square_transforms(mask)
    worst_mismatch = max(
        (float(np.mean(mask != transforms[name])) for name in SYMMETRY_GROUPS[requested]),
        default=None,
    )
    return observed, worst_mismatch


def save_contact_sheet(examples, output):
    columns = len(examples[0][1])
    left, top, cell_width, cell_height = 90, 37, 100, 116
    sheet = Image.new("RGB", (left + columns * cell_width + 8, top + len(examples) * cell_height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 6), "Requested class on the left", fill="black")
    draw.text((8, 20), "Observed symmetry below", fill="black")
    for row, (requested, images) in enumerate(examples):
        y = top + row * cell_height
        draw.text((8, y + 32), requested, fill="black")
        for column, (mask, observed) in enumerate(images):
            x = left + column * cell_width
            tile = Image.fromarray(mask.astype(np.uint8) * 255).resize((88, 88), Image.Resampling.NEAREST)
            sheet.paste(tile, (x, y))
            draw.rectangle((x, y, x + 87, y + 87), outline="#cccccc")
            color = "#14633c" if observed == requested else "#92451f"
            draw.text((x, y + 91), observed, fill=color)
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_dir", type=Path)
    parser.add_argument("--samples-per-class", type=int, default=32)
    args = parser.parse_args()
    if args.samples_per_class < 1:
        parser.error("--samples-per-class must be positive")

    observations = []
    summary = []
    examples = []
    observed_labels = (*SYMMETRY_LABELS, "constant", "other")
    for class_id, requested in enumerate(SYMMETRY_LABELS):
        masks = load_samples(args.sample_dir / requested, class_id, args.samples_per_class)
        results = [evaluate_image(mask, requested) for mask in masks]
        counts = Counter(observed for observed, _ in results)
        mismatch_values = [mismatch for _, mismatch in results if mismatch is not None]
        observations.extend(
            {"requested": requested, "image": i, "observed": observed, "worst_required_mismatch": mismatch}
            for i, (observed, mismatch) in enumerate(results)
        )
        exact = counts[requested]
        summary.append({
            "requested": requested,
            "total": len(masks),
            "exact": exact,
            "exact_fraction": exact / len(masks),
            "mean_worst_required_mismatch": float(np.mean(mismatch_values)) if mismatch_values else None,
            **{f"observed_{label}": counts[label] for label in observed_labels},
        })
        examples.append((requested, [(mask, result[0]) for mask, result in zip(masks[:8], results[:8])]))
        print(f"{requested}: {exact}/{len(masks)} exact ({exact / len(masks):.1%})")

    for name, rows in (("symmetry_summary.csv", summary), ("symmetry_per_image.csv", observations)):
        with (args.sample_dir / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    save_contact_sheet(examples, args.sample_dir / "symmetry_samples.png")


if __name__ == "__main__":
    main()
