"""End-to-end pipeline: video -> 2D pose -> 3D pose -> JSON, biomechanics report, optional renders."""

from pathlib import Path

import cv2
import torch

from settings import BiomechanicsConfig, config
from biomech_engine.biomechanics import analyze_biomechanics
from biomech_engine.pose import extract_2d_pose, extract_3d_pose
from biomech_engine.pose.pose_json import write_pose_json
from biomech_engine.pose.rendering import render_3d_skeleton_video, render_pose_video


def run_pipeline(
    input_video: Path,
    output_dir: Path,
    *,
    person_height_m: float | None = config.person_height_m,
    render: bool = config.render,
    render_3d: bool = config.render_3d,
    device: str = config.device,
    detection_confidence: float = config.detection_confidence,
    contact_threshold: float = config.contact_threshold,
    minimum_frames: int = config.minimum_frames,
    biomechanics: BiomechanicsConfig | None = None,
) -> dict[str, Path]:
    """Run pose extraction and return paths to the generated result files."""
    input_video = input_video.resolve()
    output_dir = output_dir.resolve()

    # 1. Validate the video, device, source tree, and model checkpoints.
    video = _read_video_metadata(input_video)
    settings = biomechanics if biomechanics is not None else config.biomechanics
    settings.validate(float(video["frame_count"]) / float(video["fps"]))
    _validate_runtime(device)
    if person_height_m is not None and person_height_m <= 0:
        raise ValueError("Person height must be greater than zero meters")
    if not 0.0 <= contact_threshold <= 1.0:
        raise ValueError("Contact threshold must be between 0 and 1")

    # 2. Detect the person and extract ViTPose COCO keypoints frame by frame.
    tracking_results = extract_2d_pose(input_video, video, device, detection_confidence, minimum_frames)

    # 3. Extract height-scaled temporal 3D pose with WHAM.
    pose = extract_3d_pose(input_video, tracking_results, video, person_height_m, contact_threshold, device)

    # 4. Export the recovered pose and metadata as agent-friendly JSON.
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "pose.json"
    write_pose_json(json_path, input_video, video, pose)
    result_files = {"json": json_path}

    # 5. Calculate kinematic biomechanics from world-coordinate pose.
    biomechanics_path = output_dir / "biomechanics.json"
    analyze_biomechanics(json_path, biomechanics_path, settings=settings)
    result_files["biomechanics"] = biomechanics_path

    # 6. Optionally render WHAM's projected 3D skeleton over the source video.
    if render:
        video_path = output_dir / "pose_overlay.mp4"
        render_pose_video(input_video, video_path, pose["frame_ids"], pose["joints_2d"], pose["detected_joints_2d"])
        result_files["video"] = video_path

    # 7. Optionally render WHAM's contact-refined world trajectory.
    if render_3d:
        world_video_path = output_dir / "skeleton_3d.mp4"
        render_3d_skeleton_video(
            world_video_path, pose["frame_ids"], pose["joints_3d_world"], float(video["fps"]), int(video["frame_count"])
        )
        result_files["video_3d"] = world_video_path

    return result_files


def _read_video_metadata(input_video: Path) -> dict[str, int | float]:
    if not input_video.is_file():
        raise FileNotFoundError(f"Input video does not exist: {input_video}")

    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {input_video}")

    metadata = {
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "frame_count": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    capture.release()

    if metadata["fps"] <= 0 or metadata["frame_count"] <= 0:
        raise ValueError(f"Video metadata is invalid: {input_video}")
    return metadata


def _validate_runtime(device: str) -> None:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available to PyTorch")

    wham = config.checkpoint_root / "wham"
    required_paths = (
        config.wham_root / "configs" / "yamls" / "demo.yaml",
        config.wham_root / "configs" / "yamls" / "model_base.yaml",
        config.checkpoint_root / "huggingface" / "vitpose-plus-large" / "model.safetensors",
        wham / "yolov8x.pt",
        wham / "hmr2a.ckpt",
        wham / "wham_vit_bedlam_w_3dpw.pth.tar",
        wham / "body_models" / "smpl" / "SMPL_NEUTRAL.pkl",
        wham / "body_models" / "smpl_mean_params.npz",
        wham / "body_models" / "J_regressor_wham.npy",
        wham / "body_models" / "J_regressor_h36m.npy",
        wham / "body_models" / "J_regressor_feet.npy",
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required model files:\n" + "\n".join(missing))
