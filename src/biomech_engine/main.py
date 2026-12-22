"""Command-line entry point for biomech-engine."""

import argparse
from pathlib import Path

from settings import config
from biomech_engine.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract camera-relative 3D human pose from a video.")
    parser.add_argument("input_video", type=Path, nargs="?", default=config.input_video)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--person-height-m", type=float, default=config.person_height_m)
    parser.add_argument("--render", action="store_true", default=config.render)
    parser.add_argument("--render-3d", action="store_true", default=config.render_3d)
    parser.add_argument("--device", default=config.device)
    parser.add_argument("--detection-confidence", type=float, default=config.detection_confidence)
    parser.add_argument("--contact-threshold", type=float, default=config.contact_threshold)
    parser.add_argument("--minimum-frames", type=int, default=config.minimum_frames)
    args = parser.parse_args()

    output_dir = (
        args.output_dir
        or config.output_dir
        or config.project_root / "data" / "outputs" / args.input_video.stem
    )
    result_files = run_pipeline(
        args.input_video,
        output_dir,
        person_height_m=args.person_height_m,
        render=args.render,
        render_3d=args.render_3d,
        device=args.device,
        detection_confidence=args.detection_confidence,
        contact_threshold=args.contact_threshold,
        minimum_frames=args.minimum_frames,
    )

    for name, path in result_files.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
