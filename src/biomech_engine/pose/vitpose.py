"""Person detection with YOLO and 2D keypoints with ViTPose."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from scipy import signal
from transformers import AutoImageProcessor, VitPoseForPoseEstimation
from ultralytics import YOLO

from settings import config


class VitPoseTracker:
    """Track the largest person and produce the tracking structure WHAM expects."""

    def __init__(
        self, vitpose_path: Path, yolo_path: Path, device: str, detection_confidence: float, minimum_frames: int
    ) -> None:
        self.device = torch.device(device)
        self.detection_confidence = detection_confidence
        self.minimum_frames = minimum_frames
        self.image_processor = AutoImageProcessor.from_pretrained(vitpose_path, local_files_only=True, use_fast=False)
        self.pose_model = VitPoseForPoseEstimation.from_pretrained(vitpose_path, local_files_only=True).to(self.device).eval()
        self.person_detector = YOLO(yolo_path)
        self.frame_index = 0
        self.frame_ids: list[int] = []
        self.boxes: list[np.ndarray] = []
        self.keypoints: list[np.ndarray] = []

    @torch.inference_mode()
    def track(self, image_bgr: np.ndarray) -> None:
        """Extract the largest detected person's COCO keypoints from one frame."""
        detections = self.person_detector.predict(
            image_bgr, device=str(self.device), classes=0, conf=self.detection_confidence, save=False, verbose=False,
        )[0].boxes
        if len(detections) == 0:  # no person in this frame
            self.frame_index += 1
            return

        # Keep the person with the largest bounding box.
        boxes_xyxy = detections.xyxy.detach().cpu().numpy()
        areas = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])
        x1, y1, x2, y2 = boxes_xyxy[np.argmax(areas)]
        box_xywh = np.array([[x1, y1, x2 - x1, y2 - y1]], dtype=np.float32)

        # Estimate keypoints inside the box and map them back to image coordinates.
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.image_processor(images=image_rgb, boxes=[box_xywh], return_tensors="pt").to(self.device)
        dataset_index = torch.zeros(inputs["pixel_values"].shape[0], dtype=torch.long, device=self.device)
        outputs = self.pose_model(**inputs, dataset_index=dataset_index)
        pose = self.image_processor.post_process_pose_estimation(outputs, boxes=[box_xywh])[0][0]

        # Store keypoints with scores and WHAM's padded box (center x, center y, scale).
        xy = pose["keypoints"].cpu().numpy()
        confidence = pose["scores"].cpu().numpy()[:, None]
        self.frame_ids.append(self.frame_index)
        self.keypoints.append(np.concatenate((xy, confidence), axis=1))
        self.boxes.append(np.array([(x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 1.2 / 200], dtype=np.float32))
        self.frame_index += 1

    def process(self, fps: float) -> dict[int, dict[str, np.ndarray | list]]:
        """Return one subject in WHAM's tracking format, or nothing if too few frames had a person."""
        if len(self.frame_ids) < self.minimum_frames:
            return {}

        # Median-filter box center and scale over an odd window of about half a second.
        boxes = np.asarray(self.boxes)
        kernel = max(1, int(fps / 2)) | 1
        if kernel > len(boxes):
            kernel = len(boxes) if len(boxes) % 2 == 1 else len(boxes) - 1
        if kernel > 1:
            boxes = np.stack([signal.medfilt(values, kernel) for values in boxes.T], axis=1)

        # WHAM's feature extractor fills in the empty feature list.
        return {0: {
            "frame_id": np.asarray(self.frame_ids),
            "bbox": boxes,
            "keypoints": np.asarray(self.keypoints),
            "features": [],
        }}


def extract_2d_pose(
    input_video: Path,
    video: dict[str, int | float],
    device: str,
    detection_confidence: float,
    minimum_frames: int,
) -> dict[int, dict[str, Any]]:
    """Extract ViTPose keypoints for the largest detected person in every frame."""
    tracker = VitPoseTracker(
        config.checkpoint_root / "huggingface" / "vitpose-plus-large",
        config.checkpoint_root / "wham" / "yolov8x.pt",
        device,
        detection_confidence,
        minimum_frames,
    )
    capture = cv2.VideoCapture(str(input_video))
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            tracker.track(frame)
    finally:
        capture.release()

    tracking_results = tracker.process(float(video["fps"]))
    del tracker  # free GPU memory before WHAM
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    if not tracking_results:
        raise RuntimeError(f"Fewer than {minimum_frames} frames contained a detected person")
    return tracking_results
