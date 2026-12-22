"""Height-scaled temporal 3D pose with WHAM."""

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

from settings import config


@torch.inference_mode()
def extract_3d_pose(
    input_video: Path,
    tracking_results: dict[int, dict[str, Any]],
    video: dict[str, int | float],
    person_height_m: float | None,
    contact_threshold: float,
    device: str,
) -> dict[str, Any]:
    """Run WHAM on the tracked person and return scaled camera, static-camera, and world joints."""
    wham_config, wham_network = _build_wham(device)
    from lib.data.datasets.dataset_custom import CustomDataset
    from lib.models.preproc.extractor import FeatureExtractor
    from lib.utils.transforms import matrix_to_axis_angle

    # Extract image features from the person crops, then free the extractor's GPU memory.
    feature_extractor = FeatureExtractor(
        device, flip_eval=wham_config.FLIP_EVAL, checkpoint_path=str(config.checkpoint_root / "wham" / "hmr2a.ckpt"),
    )
    tracking_results = feature_extractor.run(str(input_video), tracking_results)
    del feature_extractor
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    # A static camera has zero translation and identity rotation (quaternion w = 1).
    subject_id = next(iter(tracking_results))
    static_camera = np.zeros((len(tracking_results[subject_id]["frame_id"]), 7), dtype=np.float32)
    static_camera[:, 3] = 1.0
    dataset = CustomDataset(
        wham_config, tracking_results, static_camera, int(video["width"]), int(video["height"]), float(video["fps"]),
    )
    subject_id, x, inits, features, mask, init_root, cam_angvel, frame_ids, kwargs = dataset.load_data(0)

    # Predict temporal body pose; foot contact scores refine the world motion.
    prediction = wham_network(
        x, inits, features, mask=mask, init_root=init_root, cam_angvel=cam_angvel,
        return_y_up=True, contact_threshold=contact_threshold, **kwargs,
    )
    body_rotation = prediction["poses_body"]
    pose_matrices = torch.cat((prediction["poses_root_cam"], body_rotation), dim=1)
    pose_axis_angle = matrix_to_axis_angle(pose_matrices).reshape(-1, 24, 3)

    # Scale the predicted body to the supplied person height.
    betas = prediction["betas"].squeeze(0)
    smpl_height_m = _measure_smpl_height(wham_network, betas)
    scale_factor = person_height_m / smpl_height_m if person_height_m else 1.0
    joints_root = wham_network.output.joints[:, :17] * scale_factor
    translation = prediction["trans_cam"].reshape(-1, 3) * scale_factor
    joints_camera = joints_root + translation.unsqueeze(1)
    joints_2d = wham_network.output.full_joints2d.squeeze(0)[:, :17]  # projected pixels

    # Static camera: flip to y-up and put the floor at the 10th-percentile mean ankle height.
    joints_static_camera = joints_camera.clone()
    joints_static_camera[..., 1] *= -1
    ankle_height = joints_static_camera[:, [15, 16], 1].mean(dim=1)
    static_camera_floor_y = torch.quantile(ankle_height, 0.1)
    joints_static_camera[..., 1] -= static_camera_floor_y

    # World joints from the predicted world rotation and translation.
    world_body = wham_network.smpl.get_output(
        global_orient=prediction["poses_root_world"].reshape(-1, 1, 3, 3),
        body_pose=body_rotation,
        betas=betas,
        transl=prediction["trans_world"].reshape(-1, 3),
        pose2rot=False,
    )
    joints_world = world_body.joints[:, :17] * scale_factor
    detected_keypoints = np.asarray(tracking_results[subject_id]["keypoints"], dtype=np.float32)

    def numpy(tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().cpu().numpy()

    return {
        "frame_ids": np.asarray(frame_ids, dtype=np.int64),
        "joints_3d_root": numpy(joints_root),
        "joints_3d_camera": numpy(joints_camera),
        "joints_3d_static_camera": numpy(joints_static_camera),
        "joints_3d_world": numpy(joints_world),
        "joints_2d": numpy(joints_2d),
        "detected_joints_2d": detected_keypoints[..., :2],
        "detected_joint_confidence": detected_keypoints[..., 2],
        "pose_axis_angle": numpy(pose_axis_angle),
        "betas": numpy(betas),
        "translation": numpy(translation),
        "contact": numpy(prediction["contact"].squeeze(0)),
        "person_height_m": person_height_m,
        "smpl_height_m": smpl_height_m,
        "scale_factor": scale_factor,
        "contact_threshold": contact_threshold,
        "static_camera_floor_y_m": float(static_camera_floor_y.item()),
    }


def _build_wham(device: str):
    """Make the vendored WHAM importable, point it at local model files, and build the network."""
    wham_path = str(config.wham_root)
    if wham_path not in sys.path:
        sys.path.insert(0, wham_path)
    from configs import constants as wham_constants
    from configs.config import get_cfg_defaults
    from lib.models import build_body_model, build_network

    body_models = config.checkpoint_root / "wham" / "body_models"
    wham_constants.BMODEL.FLDR = str(body_models / "smpl")
    wham_constants.BMODEL.MEAN_PARAMS = str(body_models / "smpl_mean_params.npz")
    wham_constants.BMODEL.JOINTS_REGRESSOR_WHAM = str(body_models / "J_regressor_wham.npy")
    wham_constants.BMODEL.JOINTS_REGRESSOR_H36M = str(body_models / "J_regressor_h36m.npy")
    wham_constants.BMODEL.JOINTS_REGRESSOR_FEET = str(body_models / "J_regressor_feet.npy")

    wham_config = get_cfg_defaults()
    wham_config.merge_from_file(str(config.wham_root / "configs" / "yamls" / "demo.yaml"))
    wham_config.DEVICE = device
    wham_config.FLIP_EVAL = False
    wham_config.MODEL_CONFIG = str(config.wham_root / "configs" / "yamls" / "model_base.yaml")
    wham_config.TRAIN.CHECKPOINT = str(config.checkpoint_root / "wham" / "wham_vit_bedlam_w_3dpw.pth.tar")
    smpl = build_body_model(device, batch_size=1)
    return wham_config, build_network(wham_config, smpl).eval()


def _measure_smpl_height(network, betas: torch.Tensor) -> float:
    """Height of the neutral-pose SMPL mesh built from the median body shape."""
    median_betas = torch.median(betas, dim=0).values.unsqueeze(0)
    identity = torch.eye(3, device=betas.device, dtype=betas.dtype)
    neutral_body = network.smpl.get_output(
        global_orient=identity.reshape(1, 1, 3, 3),
        body_pose=identity.reshape(1, 1, 3, 3).repeat(1, 23, 1, 1),
        betas=median_betas,
        pose2rot=False,
    )
    vertices_y = neutral_body.vertices[0, :, 1]
    return float((vertices_y.max() - vertices_y.min()).item())
