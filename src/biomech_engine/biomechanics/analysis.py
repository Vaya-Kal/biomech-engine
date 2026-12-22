"""Read pose data and export generic measurements plus movement evidence."""

import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from biomech_engine.biomechanics.kinematics import calculate_kinematics
from biomech_engine.biomechanics.movements import MOVEMENTS, detect_movements
from biomech_engine.biomechanics.report import LANDMARK_SCORE_THRESHOLD, MAX_INTERPOLATED_GAP, build_report
from biomech_engine.constants import coco_joint_names
from settings import BiomechanicsConfig, config


COORDINATES = ("joints_3d_world_m", "joints_3d_static_camera_m")


def analyze_biomechanics(
    pose_path: Path, output_path: Path, *, settings: BiomechanicsConfig | None = None
) -> None:
    """Read poses, calculate measurements and movement phases, and export the report."""
    with pose_path.open(encoding="utf-8") as pose_file:
        pose_document = json.load(pose_file)
    frames = pose_document["frames"]
    if not frames:
        raise ValueError("Pose JSON contains no frames")

    # Arrange timestamps and named joints into world and static-camera trajectories.
    source = pose_document["source"]
    fps = float(source["fps"])
    settings = settings if settings is not None else config.biomechanics
    settings.validate(float(source["frame_count"]) / fps)
    joint_index = {name: index for index, name in enumerate(coco_joint_names)}
    frame_indices = np.asarray([frame["frame_index"] for frame in frames])
    times = np.asarray([frame["time_seconds"] for frame in frames], dtype=np.float64)
    positions = {
        coordinate: np.asarray(
            [[frame[coordinate][name] for name in coco_joint_names] for frame in frames], dtype=np.float64
        )
        for coordinate in COORDINATES
    }

    smoothing_windows = smooth_trajectories(positions, frame_indices, fps, settings)
    kinematics = calculate_kinematics(positions["joints_3d_world_m"], joint_index, positions["joints_3d_static_camera_m"])
    movements, interpolated_frames, incomplete = detect_selected_movement(
        frames, frame_indices, times, positions, kinematics, joint_index, fps, settings
    )

    document = build_report(
        pose_path, pose_document, frame_indices, times, kinematics, movements,
        smoothing_windows, settings, interpolated_frames, incomplete,
    )
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(document, output_file, indent=2, allow_nan=False)
        output_file.write("\n")


def smooth_trajectories(
    positions: dict[str, np.ndarray], frame_indices: np.ndarray, fps: float, settings: BiomechanicsConfig
) -> list[dict]:
    """Filter each continuous sequence in place, never across missing frames."""
    if settings.smoothing_method not in ("savitzky_golay", "none"):
        raise ValueError("smoothing_method must be 'savitzky_golay' or 'none'")
    if settings.smoothing_method != "none" and settings.smoothing_window_seconds <= 0:
        raise ValueError("smoothing_window_seconds must be greater than zero")

    boundaries = np.r_[0, np.flatnonzero(np.diff(frame_indices) != 1) + 1, len(frame_indices)]
    windows = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        length = end - start
        window = 1
        if settings.smoothing_method != "none" and length >= 5:
            window = max(5, round(fps * settings.smoothing_window_seconds)) | 1  # odd window
            window = min(window, length if length % 2 else length - 1)
            if not 0 < settings.smoothing_polynomial_order < window:
                raise ValueError("smoothing_polynomial_order must be positive and smaller than the window")
            for values in positions.values():
                values[start:end] = savgol_filter(
                    values[start:end], window_length=window, polyorder=settings.smoothing_polynomial_order, axis=0
                )
        windows.append({
            "start_frame_index": int(frame_indices[start]),
            "end_frame_index": int(frame_indices[end - 1]),
            "window_frames": window,
        })
    return windows


def detect_selected_movement(
    frames: list[dict],
    frame_indices: np.ndarray,
    times: np.ndarray,
    positions: dict[str, np.ndarray],
    kinematics: dict[str, np.ndarray],
    joint_index: dict[str, int],
    fps: float,
    settings: BiomechanicsConfig,
) -> tuple[list[dict], list[int], list[dict]]:
    """Detect the selected movement inside the requested time interval."""
    selected = times >= settings.start_s
    if settings.end_s is not None:
        selected &= times <= settings.end_s
    movement = MOVEMENTS.get(settings.movement)
    if movement is None or not np.any(selected):
        return [], [], []

    # Keep confident image landmarks; unavailable ones stay NaN so detectors rely on 3D.
    image_positions = np.full((len(frames), len(joint_index), 2), np.nan)
    for index, frame in enumerate(frames):
        points = frame["joints_2d_detected_pixels"]
        scores = frame["joints_2d_detected_confidence"]
        for name, joint in joint_index.items():
            score = scores.get(name)
            if name in points and score is not None and score >= LANDMARK_SCORE_THRESHOLD:
                image_positions[index, joint] = points[name][:2]

    # The first available pose is the floor reference for every detector.
    floor_reference = {
        side: {
            "height_m": float(positions["joints_3d_static_camera_m"][0, joint_index[f"{side}_ankle"], 1]),
            "pixel_y": float(image_positions[0, joint_index[f"{side}_ankle"], 1]),
        }
        for side in ("left", "right")
    }

    indices = frame_indices[selected]
    poses = {name: values[selected] for name, values in positions.items()}
    detected_2d = image_positions[selected]
    observed = np.ones(len(indices), dtype=bool)
    interpolated_frames = []
    if movement.fill_gaps:
        # Filled frames are used for detection only; reported values stay observed.
        indices, poses, observed = interpolate_short_gaps(indices, {**poses, "detected_2d": detected_2d})
        detected_2d = poses.pop("detected_2d")
        interpolated_frames = indices[~observed].tolist()
        detection_kinematics = calculate_kinematics(
            poses["joints_3d_world_m"], joint_index, poses["joints_3d_static_camera_m"]
        )
    else:
        detection_kinematics = {name: values[selected] for name, values in kinematics.items()}

    movements, incomplete = detect_movements(
        movement, indices, indices / fps, detection_kinematics, poses["joints_3d_static_camera_m"],
        joint_index, fps, detected_2d, observed, floor_reference,
    )
    return movements, interpolated_frames, incomplete


def interpolate_short_gaps(
    frame_indices: np.ndarray, poses: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Linearly fill short runs of missing frames and mark which frames were observed."""
    expanded = {name: [values[0]] for name, values in poses.items()}
    indices = [int(frame_indices[0])]
    observed = [True]
    for position in range(1, len(frame_indices)):
        gap = int(frame_indices[position] - frame_indices[position - 1] - 1)
        if 0 < gap <= MAX_INTERPOLATED_GAP:
            for step in range(1, gap + 1):
                weight = step / (gap + 1)
                indices.append(int(frame_indices[position - 1] + step))
                observed.append(False)
                for name, values in poses.items():
                    expanded[name].append((1 - weight) * values[position - 1] + weight * values[position])
        indices.append(int(frame_indices[position]))
        observed.append(True)
        for name, values in poses.items():
            expanded[name].append(values[position])
    return np.asarray(indices), {name: np.asarray(values) for name, values in expanded.items()}, np.asarray(observed)
