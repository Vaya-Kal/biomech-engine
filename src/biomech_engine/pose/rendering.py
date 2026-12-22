"""OpenCV rendering of the 2D pose overlay and the 3D world skeleton."""

from pathlib import Path

import cv2
import numpy as np


# COCO joint index pairs: legs, hips, torso, arms (the first 12 form the body), then face.
COCO_EDGES = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8), (7, 9), (8, 10),
    (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
)
BODY_EDGES = COCO_EDGES[:12]
LEFT_JOINTS = {5, 7, 9, 11, 13, 15}
RIGHT_JOINTS = {6, 8, 10, 12, 14, 16}
LEFT_COLOR, RIGHT_COLOR, CENTER_COLOR = (220, 120, 40), (40, 120, 220), (70, 170, 70)  # BGR


def render_pose_video(
    input_video: Path,
    output_video: Path,
    frame_ids: np.ndarray,
    joints_2d: np.ndarray,
    detected_joints_2d: np.ndarray,
) -> None:
    """Overlay WHAM's projected body with ViTPose's facial landmarks on the source video."""
    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {input_video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create rendered video: {output_video}")

    pose_by_frame = {}
    for frame_id, projected_pose, detected_pose in zip(frame_ids, joints_2d, detected_joints_2d):
        pose = projected_pose.copy()
        pose[:5] = detected_pose[:5]  # face joints from ViTPose
        pose_by_frame[int(frame_id)] = pose

    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            pose = pose_by_frame.get(frame_index)
            if pose is not None:
                _draw_pose(frame, pose)
                label, color = "WHAM body + ViTPose face", (80, 220, 80)
            else:
                label, color = "No pose detected", (80, 80, 255)
            cv2.putText(frame, label, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()


def _draw_pose(frame: np.ndarray, pose: np.ndarray) -> None:
    height, width = frame.shape[:2]
    valid = np.isfinite(pose).all(axis=1)
    valid &= (pose[:, 0] >= 0) & (pose[:, 0] < width)
    valid &= (pose[:, 1] >= 0) & (pose[:, 1] < height)
    points = np.rint(pose).astype(np.int32)
    for start, end in COCO_EDGES:
        if valid[start] and valid[end]:
            cv2.line(frame, tuple(points[start]), tuple(points[end]), (80, 220, 80), 4, cv2.LINE_AA)
    for index, point in enumerate(points):
        if valid[index]:
            cv2.circle(frame, tuple(point), 6, (30, 120, 255), -1, cv2.LINE_AA)


def render_3d_skeleton_video(
    output_video: Path,
    frame_ids: np.ndarray,
    joints_3d: np.ndarray,
    fps: float,
    frame_count: int,
    canvas_size: int = 960,
) -> None:
    """Render a fixed-view skeleton from WHAM's refined world trajectory over a ground grid."""
    output_video.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (canvas_size, canvas_size))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create 3D skeleton video: {output_video}")

    poses = np.asarray(joints_3d, dtype=np.float32)
    grid_lines = _ground_grid(poses)
    view = _fit_view(poses, grid_lines, canvas_size)
    pose_by_frame = {int(frame_id): pose for frame_id, pose in zip(frame_ids, poses)}
    try:
        for frame_index in range(frame_count):
            frame = np.full((canvas_size, canvas_size, 3), 248, dtype=np.uint8)
            _draw_ground(frame, grid_lines, view)
            pose = pose_by_frame.get(frame_index)
            if pose is not None:
                _draw_3d_pose(frame, pose, view)
            cv2.putText(frame, "WHAM contact-refined world skeleton", (24, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (45, 45, 45), 2, cv2.LINE_AA)
            cv2.putText(frame, f"frame {frame_index}   time {frame_index / fps:.2f} s", (24, canvas_size - 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 80), 2, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()


def _ground_grid(poses: np.ndarray, padding: float = 0.75, step: float = 0.5) -> list[np.ndarray]:
    """Grid lines on the y = 0 floor, covering the skeleton's horizontal range."""
    x_min, x_max = np.nanpercentile(poses[..., 0], [1, 99])
    z_min, z_max = np.nanpercentile(poses[..., 2], [1, 99])
    x_min, z_min = (np.floor((value - padding) / step) * step for value in (x_min, z_min))
    x_max, z_max = (np.ceil((value + padding) / step) * step for value in (x_max, z_max))
    lines = [np.array([[x, 0.0, z_min], [x, 0.0, z_max]]) for x in np.arange(x_min, x_max + step / 2, step)]
    lines += [np.array([[x_min, 0.0, z], [x_max, 0.0, z]]) for z in np.arange(z_min, z_max + step / 2, step)]
    return lines


def _fit_view(poses: np.ndarray, grid_lines: list[np.ndarray], canvas_size: int) -> tuple[np.ndarray, float, np.ndarray]:
    """Center, scale, and pixel offset that fit the skeleton and grid on the canvas."""
    grid_points = np.concatenate(grid_lines, axis=0)
    center = np.nanmean(poses.reshape(-1, 3), axis=0)
    center[1] = grid_points[0, 1]
    viewed = _world_to_view(np.concatenate((poses.reshape(-1, 3), grid_points), axis=0) - center)
    viewed_2d = np.column_stack((viewed[:, 0], -viewed[:, 1]))
    minimum = np.nanmin(viewed_2d, axis=0)
    maximum = np.nanmax(viewed_2d, axis=0)
    scale = float(canvas_size * 0.82 / np.maximum(maximum - minimum, 1e-6).max())
    offset = np.array([canvas_size, canvas_size], dtype=np.float32) / 2
    offset -= (minimum + maximum) * scale / 2
    return center, scale, offset


def _world_to_view(points: np.ndarray) -> np.ndarray:
    """Rotate world points to a fixed camera view (azimuth, then elevation)."""
    azimuth = np.deg2rad(35.0)
    elevation = np.deg2rad(18.0)
    x = np.cos(azimuth) * points[..., 0] - np.sin(azimuth) * points[..., 2]
    depth = np.sin(azimuth) * points[..., 0] + np.cos(azimuth) * points[..., 2]
    y = np.cos(elevation) * points[..., 1] - np.sin(elevation) * depth
    z = np.sin(elevation) * points[..., 1] + np.cos(elevation) * depth
    return np.stack((x, y, z), axis=-1)


def _project(points: np.ndarray, view: tuple[np.ndarray, float, np.ndarray]) -> np.ndarray:
    center, scale, offset = view
    viewed = _world_to_view(points - center)
    return np.rint(np.column_stack((viewed[..., 0], -viewed[..., 1])) * scale + offset).astype(np.int32)


def _draw_ground(frame: np.ndarray, grid_lines: list[np.ndarray], view: tuple) -> None:
    for line in grid_lines:
        points = _project(line, view)
        cv2.line(frame, tuple(points[0]), tuple(points[1]), (210, 210, 210), 1)

    # Short world axes from the floor point under the view center.
    center = view[0]
    origin = np.array([center[0], grid_lines[0][0, 1], center[2]])
    origin_2d = _project(origin[None], view)[0]
    for direction, color, label in (
        ((0.6, 0.0, 0.0), (60, 60, 220), "X"),
        ((0.0, 0.6, 0.0), (70, 180, 70), "Y"),
        ((0.0, 0.0, 0.6), (220, 100, 60), "Z"),
    ):
        end = _project((origin + np.array(direction))[None], view)[0]
        cv2.arrowedLine(frame, tuple(origin_2d), tuple(end), color, 3, tipLength=0.12)
        cv2.putText(frame, label, tuple(end), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def _draw_3d_pose(frame: np.ndarray, pose: np.ndarray, view: tuple) -> None:
    points = _project(pose, view)
    for start, end in BODY_EDGES:
        if start in LEFT_JOINTS and end in LEFT_JOINTS:
            color = LEFT_COLOR
        elif start in RIGHT_JOINTS and end in RIGHT_JOINTS:
            color = RIGHT_COLOR
        else:
            color = CENTER_COLOR
        cv2.line(frame, tuple(points[start]), tuple(points[end]), color, 5, cv2.LINE_AA)

    # Neck line from the shoulder midpoint to the nose; face joints are not drawn.
    head_line = _project(np.stack(((pose[5] + pose[6]) / 2, pose[0])), view)
    cv2.line(frame, tuple(head_line[0]), tuple(head_line[1]), CENTER_COLOR, 5, cv2.LINE_AA)
    for index in sorted(LEFT_JOINTS | RIGHT_JOINTS):
        cv2.circle(frame, tuple(points[index]), 7, LEFT_COLOR if index in LEFT_JOINTS else RIGHT_COLOR, -1, cv2.LINE_AA)
    cv2.circle(frame, tuple(points[0]), 9, CENTER_COLOR, -1, cv2.LINE_AA)
