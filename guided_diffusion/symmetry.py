"""Exact symmetries of square designs indexed as [x, y]."""

import numpy as np


SYMMETRY_GROUPS = {
    "asymmetric": (),
    "mirror_x": ("mirror_x",),
    "mirror_y": ("mirror_y",),
    "D2": ("mirror_x", "mirror_y", "half_turn"),
    "D4": ("mirror_x", "mirror_y", "half_turn", "diagonal", "antidiagonal",
           "quarter_turn", "three_quarter_turn"),
}
SYMMETRY_LABELS = tuple(SYMMETRY_GROUPS)
_LABEL_BY_GROUP = {group: label for label, group in SYMMETRY_GROUPS.items()}


def square_transforms(array):
    return {
        "mirror_x": array[:, ::-1],
        "mirror_y": array[::-1, :],
        "half_turn": array[::-1, ::-1],
        "diagonal": array.T,
        "antidiagonal": array.T[::-1, ::-1],
        "quarter_turn": np.rot90(array),
        "three_quarter_turn": np.rot90(array, 3),
    }


def classify_symmetry(array):
    """Return the exclusive label, or None for an unsupported group."""
    group = tuple(
        name for name, transformed in square_transforms(array).items()
        if np.array_equal(array, transformed)
    )
    return _LABEL_BY_GROUP.get(group)


def project_d4(array):
    """Average each D4 pixel orbit. Its adjoint is the same projection."""
    weights = np.asarray(array, dtype=float)
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("D4 projection requires a square 2D design")
    indices = np.arange(weights.size).reshape(weights.shape)
    orbits = np.minimum.reduce([indices, *square_transforms(indices).values()]).ravel()
    totals = np.bincount(orbits, weights=weights.ravel())
    counts = np.bincount(orbits)
    return (totals[orbits] / counts[orbits]).reshape(weights.shape)
