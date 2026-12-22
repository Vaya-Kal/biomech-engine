"""Registry of detectable movements and conversion of detections to the video timeline."""

from typing import Callable, NamedTuple

import numpy as np

from biomech_engine.biomechanics.definitions import MOVEMENT_TYPES
from biomech_engine.biomechanics.movements.jump import detect_jumps
from biomech_engine.biomechanics.movements.squat import detect_squats


class Movement(NamedTuple):
    type: str  # report type and definition key
    detect: Callable  # returns detections with local phase indices, plus incomplete-attempt indices
    fill_gaps: bool  # interpolate short pose gaps before detection


# Keyed by the movement name selected in settings.
MOVEMENTS = {
    "squat": Movement("squat", detect_squats, fill_gaps=False),
    "jump": Movement("vertical_jump", detect_jumps, fill_gaps=True),
}


def detect_movements(
    movement: Movement,
    frame_indices: np.ndarray,
    times: np.ndarray,
    kinematics: dict[str, np.ndarray],
    static_camera_positions: np.ndarray,
    joint_index: dict[str, int],
    fps: float,
    detected_2d: np.ndarray,
    observed: np.ndarray,
    floor_reference: dict[str, dict[str, float]],
) -> tuple[list[dict], list[dict]]:
    """Run the detector on each continuous sequence and map phases to original frames."""
    def event(index: int) -> dict[str, int | float]:
        return {"frame_index": int(frame_indices[index]), "time_seconds": round(float(times[index]), 6)}

    # Detect within continuous sequences so missing frames cannot form a movement.
    boundaries = np.r_[0, np.flatnonzero(np.diff(frame_indices) != 1) + 1, len(frame_indices)]
    movements = []
    incomplete = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start == end:
            continue
        detected, unfinished = movement.detect(
            {name: values[start:end] for name, values in kinematics.items()},
            static_camera_positions[start:end], detected_2d[start:end], observed[start:end],
            joint_index, fps, floor_reference,
        )
        incomplete.extend({"type": movement.type, **event(start + index)} for index in unfinished)
        for item in detected:
            movements.append({
                "id": f"{movement.type}_{len(movements) + 1}",
                "type": movement.type,
                "label": f"{MOVEMENT_TYPES[movement.type]['name'].title()} {len(movements) + 1}",
                "detection_confidence": item["confidence"],
                "phases": {phase: event(start + index) for phase, index in item["phases"].items()},
                "metrics": item["metrics"],
            })
    return movements, incomplete
