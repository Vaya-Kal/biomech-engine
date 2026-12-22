"""Vertical jump detection and jump-specific metrics."""

import numpy as np

from biomech_engine.biomechanics.movements.common import foot_floor_masks, segments


def detect_jumps(
    kinematics: dict[str, np.ndarray],
    static_camera_positions: np.ndarray,
    detected_2d: np.ndarray,
    observed: np.ndarray,
    joint_index: dict[str, int],
    fps: float,
    floor_reference: dict[str, dict[str, float]],
) -> tuple[list[dict], list[int]]:
    """Find complete flight intervals; also return takeoffs that never land."""
    # Both feet must be clear, so one lifted leg cannot trigger a jump.
    airborne, near_floor = foot_floor_masks(static_camera_positions, detected_2d, observed, joint_index, floor_reference)
    ankle_height = kinematics["mean_ankle_height_m"]
    pelvis_height = kinematics["pelvis_height_m"]
    knee_above_hip = {
        side: static_camera_positions[:, joint_index[f"{side}_knee"], 1] - static_camera_positions[:, joint_index[f"{side}_hip"], 1]
        for side in ("left", "right")
    }
    baseline = float(np.mean([foot["height_m"] for foot in floor_reference.values()]))
    minimum_frames = max(3, round(fps / 10))
    jumps = []
    incomplete = []

    for candidate_start, airborne_end in segments(airborne, minimum_frames):
        visible = np.flatnonzero(observed[candidate_start : airborne_end + 1])
        if not len(visible):
            continue
        takeoff = candidate_start + int(visible[0])
        flight = slice(takeoff, airborne_end + 1)

        # Require clear lift relative to the floor and to the lowest pelvis before takeoff.
        preparation_start = max(0, takeoff - round(fps / 2))
        pelvis_low = preparation_start + int(np.argmin(pelvis_height[preparation_start : takeoff + 1]))
        ankle_lift = float(np.max(ankle_height[flight]) - baseline)
        pelvis_rise = float(np.max(pelvis_height[flight]) - pelvis_height[pelvis_low])
        if ankle_lift < 0.1 or pelvis_rise < 0.1:
            continue
        prior_floor_frames = np.flatnonzero(near_floor[:takeoff] & observed[:takeoff])
        if not len(prior_floor_frames):
            continue

        # Landing is the first observed near-floor frame of the next sustained floor contact.
        floor_returns = [floor_start for floor_start, _ in segments(near_floor, minimum_frames) if floor_start > airborne_end]
        landing_frames = np.flatnonzero(near_floor[floor_returns[0]:] & observed[floor_returns[0]:]) if floor_returns else []
        if not len(landing_frames):
            incomplete.append(takeoff)
            continue
        landing = floor_returns[0] + int(landing_frames[0])
        observed_start = np.flatnonzero(observed[prior_floor_frames[-1] + 1 : takeoff + 1])
        start = int(prior_floor_frames[-1] + 1 + observed_start[0]) if len(observed_start) else takeoff

        observed_flight = np.flatnonzero(observed[flight]) + takeoff
        apex = int(observed_flight[np.argmax(pelvis_height[observed_flight])])
        knee_lift = {side: float(np.max(values[flight]) - values[takeoff]) for side, values in knee_above_hip.items()}
        jumps.append({
            "phases": {"start": start, "takeoff": takeoff, "apex": apex, "landing": landing},
            "confidence": round(float(np.clip((ankle_lift + pelvis_rise) / 0.4, 0.0, 1.0)), 6),
            "metrics": {
                "flight_time_ms": int(round((landing - takeoff) * 1000.0 / fps)),
                "pelvis_air_rise_m": round(float(pelvis_height[apex] - pelvis_height[takeoff]), 6),
                "pelvis_rise_m": round(pelvis_rise, 6),
                "maximum_ankle_lift_m": round(ankle_lift, 6),
                "knee_drive": {
                    "left_peak_lift_relative_to_pelvis_m": round(knee_lift["left"], 6),
                    "right_peak_lift_relative_to_pelvis_m": round(knee_lift["right"], 6),
                    "asymmetry_m": round(abs(knee_lift["left"] - knee_lift["right"]), 6),
                    "left_peak_knee_deg": round(float(np.max(kinematics["left_knee_deg"][flight])), 6),
                    "right_peak_knee_deg": round(float(np.max(kinematics["right_knee_deg"][flight])), 6),
                },
            },
        })
    return jumps, incomplete
