"""Serialization of extracted pose data to JSON."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from biomech_engine.constants import coco_joint_names, foot_contact_names, smpl_joint_names


# Per-frame COCO joint fields: JSON key -> pose array key.
COCO_FIELDS = {
    "joints_3d_root_m": "joints_3d_root",
    "joints_3d_camera_m": "joints_3d_camera",
    "joints_3d_static_camera_m": "joints_3d_static_camera",
    "joints_3d_world_m": "joints_3d_world",
    "joints_2d_projected_pixels": "joints_2d",
    "joints_2d_detected_pixels": "detected_joints_2d",
}


def write_pose_json(output_path: Path, input_video: Path, video: dict[str, int | float], pose: dict[str, Any]) -> None:
    """Write pose frames and processing metadata to JSON."""
    def rounded(values: np.ndarray) -> list[float]:
        return np.round(np.asarray(values, dtype=np.float64), 6).tolist()

    def named(names: tuple[str, ...], values: np.ndarray) -> dict:
        return {name: rounded(value) if np.ndim(value) else round(float(value), 6) for name, value in zip(names, values)}

    frames = []
    for index, frame_id in enumerate(pose["frame_ids"]):
        frames.append({
            "frame_index": int(frame_id),
            "time_seconds": round(float(frame_id) / float(video["fps"]), 6),
            **{field: named(coco_joint_names, pose[key][index]) for field, key in COCO_FIELDS.items()},
            "joints_2d_detected_confidence": named(coco_joint_names, pose["detected_joint_confidence"][index]),
            "smpl_pose_axis_angle": named(smpl_joint_names, pose["pose_axis_angle"][index]),
            "smpl_betas": rounded(pose["betas"][index]),
            "root_translation_camera_m": rounded(pose["translation"][index]),
            "foot_contact_score": named(foot_contact_names, pose["contact"][index]),
        })

    document = {
        "schema_version": "0.4.0",
        "source": {
            "video": input_video.name,
            **video,
        },
        "processing": {
            "pose_2d": "usyd-community/vitpose-plus-large (COCO expert)",
            "pose_3d": "WHAM wham_vit_bedlam_w_3dpw",
            "person_selection": "largest detected person per frame",
            "camera_motion": "disabled; static camera assumed",
            "camera_intrinsics": "estimated from frame dimensions by WHAM",
            "contact_threshold": pose["contact_threshold"],
            "coordinate_systems": {
                "joints_3d_root_m": "pelvis-centered WHAM body coordinates",
                "joints_3d_camera_m": "camera coordinates: x right, y down, z forward",
                "joints_3d_static_camera_m": (
                    "camera coordinates converted to y-up; vertical origin is the "
                    "10th-percentile mean ankle height"
                ),
                "joints_3d_world_m": "WHAM contact-refined world trajectory",
            },
            "static_camera_floor_y_m": round(
                float(pose["static_camera_floor_y_m"]), 6
            ),
            "foot_contact_score": (
                "raw WHAM stationary-foot score; compared with contact_threshold "
                "during trajectory refinement, not a calibrated probability"
            ),
            "scale": {
                "method": (
                    "subject_height" if pose["person_height_m"] else "smpl_nominal"
                ),
                "person_height_m": pose["person_height_m"],
                "predicted_smpl_height_m": round(float(pose["smpl_height_m"]), 6),
                "scale_factor": round(float(pose["scale_factor"]), 6),
            },
        },
        "detected_frame_count": len(frames),
        "frames": frames,
    }

    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(document, output_file, indent=2, allow_nan=False)
        output_file.write("\n")

