"""Shared joint-level kinematic calculations."""

import numpy as np


ANGLE_LANDMARKS = {
    "knee": ("hip", "knee", "ankle"),
    "elbow": ("shoulder", "elbow", "wrist"),
    "trunk_thigh": ("shoulder", "hip", "knee"),
}


def calculate_kinematics(
    world: np.ndarray,
    joint_index: dict[str, int],
    static: np.ndarray,
) -> dict[str, np.ndarray]:
    """Calculate shared angles, displacement, and estimated floor-relative heights."""
    metrics = {}

    # Joint bending angles (deg): left/right knee, elbow, and trunk-thigh proxy; straight is zero.
    for name, landmarks in ANGLE_LANDMARKS.items():
        for side in ("left", "right"):
            points = [world[:, joint_index[f"{side}_{joint}"]] for joint in landmarks]
            metrics[f"{side}_{name}_deg"] = 180.0 - joint_angle(*points)

    # Side differences (deg): absolute left/right knee and elbow differences.
    for name in ("knee", "elbow"):
        metrics[f"{name}_diff_deg"] = np.abs(metrics[f"left_{name}_deg"] - metrics[f"right_{name}_deg"])

    # Trunk tilt (deg): pelvis-to-shoulder midpoint angle from upward vertical.
    pelvis = (world[:, joint_index["left_hip"]] + world[:, joint_index["right_hip"]]) / 2
    shoulders = (world[:, joint_index["left_shoulder"]] + world[:, joint_index["right_shoulder"]]) / 2
    trunk = shoulders - pelvis
    trunk_length = np.linalg.norm(trunk, axis=1)
    cosine = np.divide(
        trunk[:, 1], trunk_length,
        out=np.full_like(trunk_length, np.nan), where=trunk_length > 1e-8,
    )
    metrics["trunk_tilt_deg"] = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

    # Pelvis displacement (m): signed dx/dy/dz and distance from the first valid world position.
    valid = np.flatnonzero(np.isfinite(pelvis).all(axis=1))
    displacement = pelvis - pelvis[valid[0]] if len(valid) else np.full_like(pelvis, np.nan)
    for index, axis in enumerate("xyz"):
        metrics[f"pelvis_d{axis}_m"] = displacement[:, index]
    metrics["pelvis_distance_m"] = np.linalg.norm(displacement, axis=1)

    # Estimated floor heights (m): static-camera pelvis, left/right ankles, and mean ankle height.
    metrics["pelvis_height_m"] = (static[:, joint_index["left_hip"], 1] + static[:, joint_index["right_hip"], 1]) / 2

    for side in ("left", "right"):
        metrics[f"{side}_ankle_height_m"] = static[:, joint_index[f"{side}_ankle"], 1]

    metrics["mean_ankle_height_m"] = (metrics["left_ankle_height_m"] + metrics["right_ankle_height_m"]) / 2

    return metrics


def joint_angle(start: np.ndarray, vertex: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Return the interior angle at vertex for each frame."""
    first = start - vertex
    second = end - vertex
    denominator = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    cosine = np.divide(
        np.sum(first * second, axis=1), denominator,
        out=np.full_like(denominator, np.nan), where=denominator > 1e-8,
    )
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
