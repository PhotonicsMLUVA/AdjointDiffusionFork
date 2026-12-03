"""Guidance schedules in sampling order: index 0 is the noisiest step."""

import numpy as np


SCHEDULE_NAMES = ("constant", "middle-cut", "alternating")


def validate_schedule(values):
    schedule = np.asarray(values, dtype=float)
    if schedule.ndim != 1 or schedule.size == 0:
        raise ValueError("eta schedule must be a nonempty one-dimensional array")
    if not np.isfinite(schedule).all() or (schedule < 0).any():
        raise ValueError("eta schedule values must be finite and nonnegative")
    return schedule


def build_schedule(name, steps, eta=1.0, cut_start=0.25, cut_end=0.75, period=1):
    """Reproduce the three schedules in splitter_1by2_scheduling_coverage.ipynb.

    The middle interval is [cut_start, cut_end). Alternation starts with
    guidance enabled and switches after every `period` sampling steps.
    """
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 2:
        raise ValueError("steps must be an integer >= 2")
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("eta must be finite and nonnegative")
    if not 0 <= cut_start < cut_end <= 1:
        raise ValueError("require 0 <= cut_start < cut_end <= 1")
    if not isinstance(period, int) or isinstance(period, bool) or period < 1:
        raise ValueError("alternating period must be a positive integer")
    if name == "constant":
        weights = np.ones(steps)
    elif name == "middle-cut":
        progress = np.linspace(0, 1, steps)
        weights = ((progress < cut_start) | (progress >= cut_end)).astype(float)
    elif name == "alternating":
        weights = ((np.arange(steps) // period) % 2 == 0).astype(float)
    else:
        raise ValueError(f"unknown schedule {name!r}; choose from {SCHEDULE_NAMES}")
    return weights * eta


def guided_step_count(values, inter_rate=1, stoptime=0.0):
    """Count guidance updates, excluding the sampler's final evaluations.

    This is not a count of Meep forward/adjoint solves. The sampler performs
    extra evaluations at t=0 even when that schedule entry is zero.
    """
    schedule = validate_schedule(values)
    if not isinstance(inter_rate, int) or isinstance(inter_rate, bool) or inter_rate < 1:
        raise ValueError("inter_rate must be a positive integer")
    if not np.isfinite(stoptime) or not 0 <= stoptime <= 1:
        raise ValueError("stoptime must be between 0 and 1")
    timesteps = np.arange(len(schedule) - 1, -1, -1)
    guided = ((schedule > 0) & (timesteps % inter_rate == 0)
              & (timesteps > stoptime * len(schedule)))
    return int(guided.sum())
