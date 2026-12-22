"""Squat detection and squat-specific metrics."""

import numpy as np

from biomech_engine.biomechanics.movements.common import foot_floor_masks, segments


def detect_squats(
    kinematics: dict[str, np.ndarray],
    static_camera_positions: np.ndarray,
    detected_2d: np.ndarray,
    observed: np.ndarray,
    joint_index: dict[str, int],
    fps: float,
    floor_reference: dict[str, dict[str, float]],
) -> tuple[list[dict], list[int]]:
    """Find knee bends with a lowering and rising pelvis and no clear flight."""
    # Looser clearance thresholds tolerate apparent ankle drift in a grounded squat.
    airborne, _ = foot_floor_masks(
        static_camera_positions, detected_2d, observed, joint_index, floor_reference,
        air_height_m=0.10, air_pixel_margin=3.0,
    )
    mean_knee = (kinematics["left_knee_deg"] + kinematics["right_knee_deg"]) / 2
    mean_trunk_thigh = (kinematics["left_trunk_thigh_deg"] + kinematics["right_trunk_thigh_deg"]) / 2
    pelvis = kinematics["pelvis_height_m"]

    # Estimate the upright knee angle from the straighter, non-airborne poses.
    standing_samples = mean_knee[~airborne & np.isfinite(mean_knee)]
    if not len(standing_samples):
        return [], []
    baseline = float(np.quantile(standing_samples, 0.15))
    flexion_threshold = max(40.0, baseline + 30.0)

    squats = []
    for start, end in segments(mean_knee >= flexion_threshold, max(3, round(fps / 10))):
        bottom = start + int(np.argmax(mean_knee[start : end + 1]))
        # Reject knee tucks and partial bends that lack a lowering and rising phase.
        if not start < bottom < end or airborne[bottom] or segments(airborne[start : end + 1], 2):
            continue
        if min(pelvis[start], pelvis[end]) - pelvis[bottom] < 0.03:
            continue
        interval = slice(start, end + 1)
        peak_knee = float(np.max(mean_knee[interval]))
        squats.append({
            "phases": {"start": start, "bottom": bottom, "end": end},
            "confidence": round(float(np.clip((peak_knee - flexion_threshold) / 60.0, 0.0, 1.0)), 6),
            "metrics": {
                "maximum_mean_knee_deg": round(peak_knee, 6),
                "maximum_mean_trunk_thigh_deg": round(float(np.max(mean_trunk_thigh[interval])), 6),
                "peak_trunk_tilt_deg": round(float(np.max(kinematics["trunk_tilt_deg"][interval])), 6),
            },
        })
    return squats, []
