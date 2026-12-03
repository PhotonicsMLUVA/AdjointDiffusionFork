import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from guided_diffusion.symmetry import (
    SYMMETRY_GROUPS,
    classify_symmetry,
    square_transforms,
)


def generate_random_binary_structure(n, rng=None):
    """Generate a random binary structure of size n x n."""
    random_state = np.random if rng is None else rng
    return random_state.randint(0, 2, (n, n), dtype=np.uint8) * 255


def apply_gaussian_filter(image, sigma):
    """Apply a Gaussian filter to an image."""
    return gaussian_filter(image, sigma=sigma)


def binarize_image(image, threshold=255 / 2):
    """Binarize an image based on a threshold."""
    return (image > threshold).astype(np.uint8) * 255


def save_image_as_png(array, filename="image.png"):
    """Save the binary levels verbatim as an 8-bit grayscale PNG."""
    Image.fromarray(array.astype(np.uint8, copy=False)).save(filename)


def generate_sigma_dataset(output_root, k, count, label_sigma):
    directory = output_root / "64" / f"sigma{k}" / "struct"
    directory.mkdir(parents=True, exist_ok=True)
    prefix = f"sigma{k}_" if label_sigma else ""
    for index in range(count):
        binary = generate_random_binary_structure(64)
        image = binarize_image(apply_gaussian_filter(binary, k))
        save_image_as_png(image, directory / f"{prefix}{index}.png")
    print(f"Saved {count} images in {directory}")


def symmetry_orbit_sources(label):
    """Return the source pixel index for each pixel in a 64x64 seed."""
    pixel_indices = np.arange(64 * 64).reshape(64, 64)
    transformed = square_transforms(pixel_indices)
    return np.minimum.reduce(
        [pixel_indices, *(transformed[name] for name in SYMMETRY_GROUPS[label])]
    )


def generate_symmetry_candidate(sources, *, k, rng=None):
    """Draw a binary mask with Gaussian sigma k. rng may be a RandomState."""
    # Give every pixel in a symmetry orbit the same random value before filtering.
    binary = generate_random_binary_structure(64, rng=rng).ravel()[sources]
    # Use float intermediates so axis order cannot bias the two filter passes.
    return binarize_image(apply_gaussian_filter(binary.astype(np.float64), k))


def generate_symmetry_dataset(output_root, count):
    directory = output_root / "64" / "sigma5"
    if directory.exists():
        raise FileExistsError(f"Choose an output root without an existing {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as staging:
        dataset = Path(staging) / "sigma5"
        for label in SYMMETRY_GROUPS:
            sources = symmetry_orbit_sources(label)
            class_dir = dataset / label
            class_dir.mkdir(parents=True)
            written = 0
            while written < count:
                image = generate_symmetry_candidate(sources, k=5)
                if not image.any() or image.all() or classify_symmetry(image) != label:
                    continue
                save_image_as_png(image, class_dir / f"{written}.png")
                written += 1
        dataset.rename(directory)
    print(f"Saved {count} images per symmetry class in {directory}")


def main():
    parser = argparse.ArgumentParser(description="Generate 64x64 binary diffusion data.")
    parser.add_argument("--k", type=int, help="Gaussian sigma (default: 8, or 5 with --symmetry)")
    parser.add_argument("--count", type=int, help="Images per class (default: 30000, or 6000 with --symmetry)")
    parser.add_argument("--output-root", type=Path, help="Dataset root (default: datasets or datasets_symmetry)")
    parser.add_argument("--seed", type=int, help="Seed for reproducible generation")
    parser.add_argument("--label-sigma", action="store_true", help="Prefix legacy filenames with their sigma label")
    parser.add_argument("--symmetry", action="store_true", help="Generate the five exclusive symmetry classes")
    args = parser.parse_args()

    if args.count is not None and args.count < 1:
        parser.error("--count must be positive")
    if args.k is not None and args.k < 1:
        parser.error("--k must be positive")
    if args.symmetry and (args.k not in (None, 5) or args.label_sigma):
        parser.error("--symmetry uses k=5 and class folders")

    if args.seed is not None:
        np.random.seed(args.seed)
    if args.symmetry:
        generate_symmetry_dataset(args.output_root or Path("datasets_symmetry"), args.count or 6000)
    else:
        generate_sigma_dataset(
            args.output_root or Path("datasets"), args.k or 8, args.count or 30000, args.label_sigma
        )


if __name__ == "__main__":
    main()
