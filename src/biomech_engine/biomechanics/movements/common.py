"""Shared detector helpers: sustained intervals and foot-floor state."""

import numpy as np


def segments(mask: np.ndarray, minimum_frames: int) -> list[tuple[int, int]]:
    """Return inclusive (start, end) runs of True that last at least minimum_frames."""
    changes = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return [(int(start), int(end)) for start, end in zip(starts, ends) if end - start + 1 >= minimum_frames]


def foot_floor_masks(
    positions: np.ndarray,
    detected_2d: np.ndarray,
    observed: np.ndarray,
    joint_index: dict[str, int],
    floor_reference: dict[str, dict[str, float]],
    *,
    air_height_m: float = 0.05,
    air_pixel_margin: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate when both feet are clear and when at least one is near the floor."""
    sides = ("left", "right")
    ankles = [joint_index[f"{side}_ankle"] for side in sides]
    hips = [joint_index[f"{side}_hip"] for side in sides]
    ankle_y = detected_2d[:, ankles, 1]
    leg_pixels = np.abs(detected_2d[observed][:, hips, 1] - ankle_y[observed])
    leg_pixels = leg_pixels[np.isfinite(leg_pixels)]
    pixel_tolerance = max(5.0, 0.02 * float(np.median(leg_pixels))) if len(leg_pixels) else 5.0  # scales with leg size in pixels

    # Image evidence, where available, must agree with the estimated 3D ankle height.
    height = positions[:, ankles, 1] - [floor_reference[side]["height_m"] for side in sides]
    pixels = [floor_reference[side]["pixel_y"] for side in sides] - ankle_y
    image_valid = np.isfinite(pixels)
    clear = (height > air_height_m) & (~image_valid | (pixels > air_pixel_margin * pixel_tolerance))
    grounded = (height <= 0.02) & (~image_valid | (pixels <= 2 * pixel_tolerance))
    return clear.all(axis=1), grounded.any(axis=1)
