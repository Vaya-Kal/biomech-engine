"""Read video duration and render the video preview and pose frames."""

import json
from base64 import b64encode
from math import isfinite
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import streamlit as st

from biomech_engine.constants import coco_joint_names
from biomech_engine.pose.rendering import COCO_EDGES

# Player markup, styles and overlay script; filled with string.Template placeholders.
PREVIEW_TEMPLATE = Template((Path(__file__).parent / "video_preview.html").read_text(encoding="utf-8"))
SKELETON_BUTTON = '<button id="skeleton" type="button" aria-label="Show skeleton overlay" aria-pressed="false" title="Show skeleton overlay">Skeleton</button>'
FRAME_WIDTH, FRAME_HEIGHT = 300, 210


@st.cache_data(show_spinner=False)
def video_duration(video_bytes, suffix):
    """Read the uploaded video's duration for the interval controls."""
    with TemporaryDirectory() as directory:
        path = Path(directory) / f"video{suffix}"
        path.write_bytes(video_bytes)
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise ValueError("Could not open the uploaded video")
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        finally:
            capture.release()
    if not isfinite(fps) or fps <= 0 or not isfinite(frame_count) or frame_count <= 0:
        raise ValueError("Could not determine the uploaded video's duration")
    return frame_count / fps


@st.cache_data(show_spinner=False)
def pose_landmarks(pose_path: str, threshold: float) -> tuple[float, dict[int, list]]:
    """Load 2D landmarks per frame in COCO order; low-score or invalid points are None."""
    with Path(pose_path).open(encoding="utf-8") as pose_file:
        document = json.load(pose_file)
    frames = {}
    for frame in document["frames"]:
        scores = frame["joints_2d_detected_confidence"]
        coordinates = frame["joints_2d_detected_pixels"]
        points = []
        for name in coco_joint_names:
            point = coordinates.get(name)
            score = scores.get(name)
            valid = point is not None and score is not None and score >= threshold
            points.append(point[:2] if valid and all(isfinite(value) for value in point[:2]) else None)
        frames[frame["frame_index"]] = points
    return float(document["source"]["fps"]), frames


def render_video_preview(video_bytes: bytes, suffix: str, seek: float, pose_path: str | None = None, threshold: float = 0.0) -> None:
    """Show the video with an optional skeleton overlay drawn in the browser."""
    fps, frames = pose_landmarks(pose_path, threshold) if pose_path else (0.0, {})
    st.iframe(PREVIEW_TEMPLATE.substitute(
        button=SKELETON_BUTTON if pose_path else "",
        mime="video/quicktime" if suffix == ".mov" else "video/mp4",
        encoded=b64encode(video_bytes).decode("ascii"),
        frames=json.dumps(frames),
        edges=json.dumps(COCO_EDGES),
        fps=fps,
        seek=seek,
    ), height=254)


@st.cache_data(show_spinner=False)
def pose_overlay_frames(pose_path: str, indices: tuple[int, ...], threshold: float) -> dict[int, bytes]:
    """Draw detected 2D poses on selected source frames and return them as PNG bytes."""
    _, landmarks = pose_landmarks(pose_path, threshold)
    with Path(pose_path).open(encoding="utf-8") as pose_file:
        video_path = Path(pose_path).parent / json.load(pose_file)["source"]["video"]
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open source video: {video_path}")

    images = {}
    try:
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = capture.read()
            if not ok:
                continue
            # Keep only landmarks that fall inside the frame.
            points = [None] * len(coco_joint_names)
            for joint, point in enumerate(landmarks.get(index, points)):
                if point is None:
                    continue
                x, y = map(round, point)
                if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
                    points[joint] = (x, y)
            for start, end in COCO_EDGES:
                if points[start] and points[end]:
                    cv2.line(image, points[start], points[end], (238, 125, 47), 5, cv2.LINE_AA)
            for point in filter(None, points):
                cv2.circle(image, point, 7, (76, 181, 253), -1, cv2.LINE_AA)

            # Letterbox each frame into the same preview size without stretching it.
            height, width = image.shape[:2]
            scale = min(FRAME_WIDTH / width, FRAME_HEIGHT / height)
            resized = cv2.resize(image, (round(width * scale), round(height * scale)))
            canvas = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
            top = (FRAME_HEIGHT - resized.shape[0]) // 2
            left = (FRAME_WIDTH - resized.shape[1]) // 2
            canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
            encoded, data = cv2.imencode(".png", canvas)
            if encoded:
                images[index] = data.tobytes()
    finally:
        capture.release()
    return images
