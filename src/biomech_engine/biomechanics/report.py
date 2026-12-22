"""Assemble the biomechanics report from measurements and detected movements."""

from pathlib import Path

import numpy as np

from biomech_engine.biomechanics.definitions import report_definitions
from biomech_engine.biomechanics.phases import assess_movements, measure_phases
from settings import SUPPORTED_MOVEMENTS, BiomechanicsConfig


LANDMARK_SCORE_THRESHOLD = 0.3
MAX_INTERPOLATED_GAP = 4  # longest run of missing frames filled for detection


def build_report(
    pose_path: Path,
    pose_document: dict,
    frame_indices: np.ndarray,
    times: np.ndarray,
    kinematics: dict[str, np.ndarray],
    movements: list[dict],
    smoothing_windows: list[dict],
    settings: BiomechanicsConfig,
    interpolated_frames: list[int],
    incomplete_movements: list[dict],
) -> dict:
    """Build the complete biomechanics report from calculated measurements."""
    frames = pose_document["frames"]
    source = pose_document["source"]
    fps = float(source["fps"])
    definitions = report_definitions(frame_indices, kinematics)
    summaries, measured_frames = summarize_measurements(
        frames, frame_indices, times, kinematics, definitions["measurements"]
    )

    # Measure event posture and interval extrema, then assess their landmark inputs.
    movements = measure_phases(movements, measured_frames, fps, settings.start_s, settings.end_s)
    movements = assess_movements(movements, frames, LANDMARK_SCORE_THRESHOLD)

    # Detector landmark scores and missing frames describe input quality only.
    all_scores = np.asarray([
        score
        for frame in frames
        for score in frame["joints_2d_detected_confidence"].values()
        if score is not None and np.isfinite(score)
    ], dtype=np.float64)
    quality = {
        "overall": None,
        "source": "ViTPose 2D landmark scores describe input quality, not 3D measurement accuracy",
        "landmark_score_threshold": LANDMARK_SCORE_THRESHOLD,
        "detected_frame_count": len(frames),
        "missing_frame_count": int(source["frame_count"]) - len(frames),
        "incomplete_movements": incomplete_movements,
    }
    if len(all_scores):
        quality["overall"] = round(float(np.mean(all_scores)), 6)
        quality["low_landmark_score_fraction"] = round(float(np.mean(all_scores < LANDMARK_SCORE_THRESHOLD)), 6)
    else:
        quality["source"] = "ViTPose landmark scores are unavailable"

    return {
        "schema_version": "0.13.0",
        "source": {
            "pose_json": pose_path.name,
            "pose_schema_version": pose_document["schema_version"],
            "video": source["video"],
        },
        "processing": {
            "kinematic_coordinates": "joints_3d_world_m",
            "phase_coordinates": "joints_3d_static_camera_m",
            "floor_reference": {
                "frame_index": int(frames[0]["frame_index"]),
                "assumption": "both feet are on the floor in the first available pose frame",
            },
            "detection_interpolation": {
                "max_missing_frames": MAX_INTERPOLATED_GAP,
                "frame_indices": interpolated_frames,
                "scope": "movement detection only; source poses and reported frame measurements remain observed values",
            },
            "smoothing": {
                "method": settings.smoothing_method,
                "segments": smoothing_windows,
                "polynomial_order": settings.smoothing_polynomial_order,
            },
            "summary_scope": "all available frames; not per-repetition range of motion",
            "supported_movements": [movement for movement in SUPPORTED_MOVEMENTS if movement != "general"],
            "scope": "estimated kinematics only; not force, torque, or safety assessment",
        },
        "quality": quality,
        "analysis_selection": {
            "movement": settings.movement,
            "start_s": settings.start_s,
            "end_s": settings.end_s,
            "status": (
                "general_measurements" if settings.movement == "general"
                else "detected" if movements else "no_matching_movement"
            ),
        },
        "duration_s": round(float(times[-1] - times[0]), 6),
        "definitions": definitions,
        "summary": summaries,
        "movements": movements,
        "frames": measured_frames,
    }


def summarize_measurements(
    frames: list[dict],
    frame_indices: np.ndarray,
    times: np.ndarray,
    kinematics: dict[str, np.ndarray],
    measurements: dict[str, dict],
) -> tuple[dict[str, dict], list[dict]]:
    """Return per-measurement summaries and per-frame values with landmark scores."""
    def rounded(value):  # null for unavailable values
        return round(float(value), 6) if np.isfinite(value) else None

    # Each measurement's score is its weakest required landmark score.
    landmark_scores = {}
    for name, definition in measurements.items():
        scores = []
        for frame in frames:
            values = [frame["joints_2d_detected_confidence"].get(joint) for joint in definition["landmarks"]]
            scores.append(min(values) if all(value is not None and np.isfinite(value) for value in values) else np.nan)
        landmark_scores[name] = np.asarray(scores, dtype=np.float64)

    summaries = {}
    for name, values in kinematics.items():
        valid = np.flatnonzero(np.isfinite(values))
        scores = landmark_scores[name]
        finite_scores = scores[np.isfinite(scores)]
        valid_scores = scores[valid]
        summary = {
            "unit": measurements[name]["unit"],
            "finite_frame_count": len(valid),
            "frames_above_score_threshold": (
                int(np.count_nonzero(valid_scores >= LANDMARK_SCORE_THRESHOLD))
                if np.isfinite(valid_scores).all() else None
            ),
            "minimum": None,
            "maximum": None,
            "range": None,
            "minimum_frame_index": None,
            "minimum_time_seconds": None,
            "landmark_score_at_min": None,
            "maximum_frame_index": None,
            "maximum_time_seconds": None,
            "landmark_score_at_max": None,
            "mean_landmark_score": round(float(np.mean(finite_scores)), 6) if len(finite_scores) else None,
            "low_landmark_score_fraction": (
                round(float(np.mean(finite_scores < LANDMARK_SCORE_THRESHOLD)), 6) if len(finite_scores) else None
            ),
        }
        if len(valid):
            minimum = int(valid[np.argmin(values[valid])])
            maximum = int(valid[np.argmax(values[valid])])
            for label, index in (("minimum", minimum), ("maximum", maximum)):
                summary[label] = round(float(values[index]), 6)
                summary[f"{label}_frame_index"] = int(frame_indices[index])
                summary[f"{label}_time_seconds"] = round(float(times[index]), 6)
                summary[f"landmark_score_at_{label[:3]}"] = rounded(scores[index])
            summary["range"] = round(float(values[maximum] - values[minimum]), 6)
        summaries[name] = summary

    measured_frames = [
        {
            "frame_index": int(frame_index),
            "time_seconds": round(float(times[index]), 6),
            **{name: rounded(values[index]) for name, values in kinematics.items()},
            "landmark_scores": {name: rounded(scores[index]) for name, scores in landmark_scores.items()},
        }
        for index, frame_index in enumerate(frame_indices)
    ]
    return summaries, measured_frames
