"""Event posture, interval measurements, and input-quality checks for detected movements."""

import numpy as np

from biomech_engine.biomechanics.definitions import (
    INTERVAL_DEFINITIONS, INTERVAL_METRICS, POST_EVENT_SAMPLES, POSTURE_DEFINITIONS,
)


QUALITY_LANDMARKS = [f"{side}_{joint}" for joint in ("shoulder", "hip", "knee", "ankle") for side in ("left", "right")]


def measure_phases(movements: list[dict], frames: list[dict], fps: float, start_s: float, end_s: float | None) -> list[dict]:
    """Attach event posture and interval extrema using the existing frame measurements."""
    by_index = {frame["frame_index"]: frame for frame in frames}
    selected = [frame for frame in frames if frame["time_seconds"] >= start_s and (end_s is None or frame["time_seconds"] <= end_s)]
    if not selected:
        return movements
    first = selected[0]["frame_index"]
    measured = []
    for movement_index, movement in enumerate(movements):
        events = dict(movement["phases"])

        # Optional posture sample shortly after an event, without crossing gaps or the next movement.
        sample = POST_EVENT_SAMPLES.get(movement["type"])
        if sample is not None:
            reference = events[sample["after_event"]]
            next_start = (
                min(event["time_seconds"] for event in movements[movement_index + 1]["phases"].values())
                if movement_index + 1 < len(movements) else float("inf")
            )
            low, high = sample["window_s"]
            followup = next((
                frame for frame in selected
                if low <= frame["time_seconds"] - reference["time_seconds"] <= high and frame["time_seconds"] < next_start
            ), None)
            if followup is not None and all(index in by_index for index in range(reference["frame_index"], followup["frame_index"] + 1)):
                events[sample["name"]] = {"frame_index": followup["frame_index"], "time_seconds": followup["time_seconds"]}

        # Read posture exactly at each event frame; no nearby frame is substituted.
        phases = {}
        event_names = list(events)
        for index, (name, event) in enumerate(events.items()):
            frame = by_index.get(event["frame_index"], {})
            posture = {}
            for field in POSTURE_DEFINITIONS:
                value = frame.get(field)
                posture[field] = round(float(value), 6) if value is not None and np.isfinite(value) else None
            if sample is not None and name == sample["name"]:
                reference = phases[sample["after_event"]]
                posture[f"time_after_{sample['after_event']}_s"] = round(float(event["time_seconds"] - reference["time_seconds"]), 6)
                before, after = reference["measurements"]["trunk_tilt_deg"], posture["trunk_tilt_deg"]
                posture["trunk_change_deg"] = round(abs(after - before), 6) if after is not None and before is not None else None
            next_event = events[event_names[index + 1]] if index + 1 < len(event_names) else None
            duration = round(float(next_event["time_seconds"] - event["time_seconds"]), 6) if next_event is not None else None
            phases[name] = {**event, "time_to_next_event_s": duration, "measurements": posture}

        # Intervals run between two events, or cover a fixed window before an event.
        intervals = {}
        for name, definition in INTERVAL_DEFINITIONS[movement["type"]].items():
            end_event = phases[definition["end_event"]]
            end = end_event["frame_index"]
            if definition["start_event"] is None:
                requested = end - round(fps * definition["window_s"])
                start = max(first, requested)
                start_time = by_index[start]["time_seconds"] if start in by_index else end_event["time_seconds"] - (end - start) / fps
                shortened = start > requested
            else:
                start_event = phases[definition["start_event"]]
                start = start_event["frame_index"]
                start_time = start_event["time_seconds"]
                shortened = False
            sample_end = end - 1 if definition.get("exclude_end") else end
            samples = [frame for frame in selected if start <= frame["frame_index"] <= sample_end]
            values = {"duration_s": round(float(end_event["time_seconds"] - start_time), 6)}
            for field, metric in INTERVAL_METRICS.items():
                if field == "duration_s":
                    continue
                finite = [frame[metric["source"]] for frame in samples if frame.get(metric["source"]) is not None and np.isfinite(frame[metric["source"]])]
                value = (max(finite) if metric["reduction"] == "maximum" else min(finite)) if finite else None
                values[field] = round(float(value), 6) if value is not None else None
            intervals[name] = {
                "start_frame_index": int(start),
                "end_frame_index": int(end),
                "start_time_seconds": round(float(start_time), 6),
                "end_time_seconds": float(end_event["time_seconds"]),
                "shortened": shortened,
                "missing_frame_count": max(0, sample_end - start + 1 - len(samples)),
                "measurements": values,
            }
        measured.append({**movement, "phases": phases, "intervals": intervals})
    return measured


def assess_movements(movements: list[dict], frames: list[dict], threshold: float) -> list[dict]:
    """Flag low or missing landmark scores and missing pose frames in each movement window."""
    assessed = []
    for movement in movements:
        # The window runs from the preparation interval every movement defines to its last event.
        start = movement["intervals"]["preparation"]["start_frame_index"]
        end = max(event["frame_index"] for event in movement["phases"].values())
        selected = [frame for frame in frames if start <= frame["frame_index"] <= end]

        # Check each landmark separately so isolated poor detections are not averaged away.
        scores = np.full((len(selected), len(QUALITY_LANDMARKS)), np.nan, dtype=np.float64)
        for index, frame in enumerate(selected):
            for column, landmark in enumerate(QUALITY_LANDMARKS):
                score = frame["joints_2d_detected_confidence"].get(landmark)
                if score is not None and np.isfinite(score):
                    scores[index, column] = score
        low = scores < threshold
        missing = ~np.isfinite(scores)
        missing_frames = end - start + 1 - len(selected)
        finite = scores[np.isfinite(scores)]
        input_quality = {
            "status": "review" if low.any() or missing.any() or missing_frames else "scores_above_threshold",
            "landmark_score_threshold": threshold,
            "start_frame_index": int(start),
            "end_frame_index": int(end),
            "landmarks": QUALITY_LANDMARKS,
            "low_score_landmarks": [name for column, name in enumerate(QUALITY_LANDMARKS) if low[:, column].any()],
            "missing_score_landmarks": [name for column, name in enumerate(QUALITY_LANDMARKS) if missing[:, column].any()],
            "low_score_frame_count": int(np.count_nonzero(low.any(axis=1))),
            "missing_score_frame_count": int(np.count_nonzero(missing.any(axis=1))),
            "missing_pose_frame_count": int(missing_frames),
            "minimum_landmark_score": round(float(np.min(finite)), 6) if len(finite) else None,
        }
        assessed.append({**movement, "input_quality": input_quality})
    return assessed
