"""Definitions for generic measurements, movement phases, and input quality."""

import numpy as np

from biomech_engine.biomechanics.kinematics import ANGLE_LANDMARKS


DISPLAY_UNITS = {"m": (100, "cm", 2), "ms": (0.001, "s", 3), "s": (1, "s", 3), "deg": (1, "°", 2)}

METRIC_DEFINITIONS = {
    "maximum_mean_knee_deg": {
        "display_name": "Average knee bend",
        "highlight": True,
        "group": "Joint angles",
        "unit": "deg",
        "definition": "Largest average bend of both knees during the detected squat. Straight knees correspond to zero degrees.",
    },
    "maximum_mean_trunk_thigh_deg": {
        "display_name": "Trunk-thigh bend",
        "group": "Body alignment",
        "unit": "deg",
        "definition": "Largest average trunk-to-thigh bend during the squat, using shoulder, hip, and knee positions. This is a geometric estimate of posture, not anatomical hip rotation.",
    },
    "peak_trunk_tilt_deg": {
        "display_name": "Trunk tilt",
        "highlight": True,
        "group": "Body alignment",
        "unit": "deg",
        "definition": "Greatest trunk tilt from vertical during the squat. The trunk runs from the midpoint of the hips to the midpoint of the shoulders.",
    },
    "flight_time_ms": {
        "display_name": "Flight time",
        "highlight": True,
        "group": "Jump timing",
        "unit": "ms",
        "definition": "Time between detected takeoff and landing. These events are estimated from ankle clearance, so they may differ from the exact moments of foot contact.",
    },
    "pelvis_air_rise_m": {
        "display_name": "Airborne rise",
        "highlight": True,
        "group": "Vertical movement",
        "unit": "m",
        "scope": {"quantity": "pelvis rise", "start": "takeoff", "end": "apex"},
        "definition": "Estimated pelvis rise from detected takeoff to the highest pelvis frame in flight. This excludes rising from the crouch but is not a validated center-of-mass jump height.",
    },
    "pelvis_rise_m": {
        "display_name": "Low-to-apex rise",
        "group": "Vertical movement",
        "unit": "m",
        "scope": {"quantity": "pelvis rise", "start": "preparation", "end": "apex"},
        "definition": "Estimated pelvis rise from its lowest position in the half-second before detected takeoff to its highest position in flight. This includes rising out of a crouch and is not jump height.",
    },
    "maximum_ankle_lift_m": {
        "display_name": "Ankle rise",
        "group": "Vertical movement",
        "unit": "m",
        "definition": "Highest average ankle clearance during flight relative to the first pose frame, which is assumed to show both feet on the floor. Bending the legs can increase this clearance.",
    },
    "knee_drive.left_peak_lift_relative_to_pelvis_m": {
        "display_name": "Left knee lift",
        "group": "Knee movement",
        "unit": "m",
        "definition": "Largest upward movement of the left knee relative to its hip during flight, compared with takeoff. It need not occur at the apex. Zero means no additional relative lift.",
    },
    "knee_drive.right_peak_lift_relative_to_pelvis_m": {
        "display_name": "Right knee lift",
        "group": "Knee movement",
        "unit": "m",
        "definition": "Largest upward movement of the right knee relative to its hip during flight, compared with takeoff. It need not occur at the apex. Zero means no additional relative lift.",
    },
    "knee_drive.asymmetry_m": {
        "display_name": "Knee lift difference",
        "group": "Knee movement",
        "unit": "m",
        "definition": "Absolute difference between the left and right peak knee lifts relative to their hips. The two peaks may occur at different times.",
    },
    "knee_drive.left_peak_knee_deg": {
        "display_name": "Left knee bend",
        "group": "Knee angles",
        "unit": "deg",
        "peak_during": "flight",  # a peak within this interval, not a value at one event
        "definition": "Greatest left knee bend during flight. A straight knee is zero degrees. This peak may occur at a different time from the right knee peak.",
    },
    "knee_drive.right_peak_knee_deg": {
        "display_name": "Right knee bend",
        "group": "Knee angles",
        "unit": "deg",
        "peak_during": "flight",  # a peak within this interval, not a value at one event
        "definition": "Greatest right knee bend during flight. A straight knee is zero degrees. This peak may occur at a different time from the left knee peak.",
    },
}

# Name of each movement type, and why an attempt that never finished was left out.
MOVEMENT_TYPES = {
    "vertical_jump": {"name": "jump", "incomplete": "no observed landing, and flight time is unavailable"},
    "squat": {"name": "squat", "incomplete": "the movement did not finish"},
}

METRIC_GROUPS = ["Jump timing", "Vertical movement", "Knee movement", "Knee angles", "Joint angles", "Body alignment"]

PHASE_DEFINITIONS = {
    "vertical_jump": {
        "start": {
            "display_name": "Start",
            "definition": "First frame after the ankles leave the near-ground band before flight. This marks the detected jump interval, not the beginning of the preparatory crouch.",
        },
        "takeoff": {
            "display_name": "Takeoff",
            "key_moment": True,
            "definition": "First frame of a sustained interval with average ankle clearance more than 5 cm above the estimated ground baseline. This is an estimated event, not exact foot-off time.",
        },
        "apex": {
            "display_name": "Apex",
            "key_moment": True,
            "definition": "Frame with the highest estimated pelvis position during flight. Other joints may reach their peaks at different times.",
            "key_moment_label": "Estimated pelvis peak",
            # Key moments show the frame where these 2D landmarks are highest between the two events instead.
            "visual_peak": {
                "label": "Visual peak",
                "landmarks": ["left_hip", "right_hip"],
                "start_event": "takeoff",
                "end_event": "landing",
                "note": "Visual peak is the highest visible hip midpoint during detected flight; the report's 3D pelvis apex may differ.",
            },
        },
        "landing": {
            "display_name": "Landing",
            "key_moment": True,
            "definition": "Start of the next sustained interval with ankles within 2 cm of the estimated ground baseline. If no such interval is found, the last airborne frame is used.",
        },
        "early_post_landing": {
            "display_name": "Post-landing snapshot",
            "definition": "Single posture sample at the first available frame 0.09–0.15 seconds after detected landing. Requires continuous pose detections, stays within the selected interval, and precedes the next movement. It does not capture maximum bending over landing absorption.",
        },
    },
    "squat": {
        "start": {
            "display_name": "Start",
            "key_moment": True,
            "definition": "First frame of a sustained knee bend with a lowering and rising pelvis. Intervals with clear flight are excluded. The actual descent may begin earlier.",
        },
        "bottom": {
            "display_name": "Bottom",
            "key_moment": True,
            "definition": "Frame with the greatest average bend of both knees during the squat. It may differ from the frame with the lowest pelvis position.",
        },
        "end": {
            "display_name": "End",
            "key_moment": True,
            "definition": "Last frame of the detected knee-bending interval. It does not necessarily mark a fully upright standing position.",
        },
    },
}

POSTURE_DEFINITIONS = {
    "left_knee_deg": {"display_name": "Left knee bend", "unit": "deg", "definition": "Left knee bend measured from straight.", "comparison_note": "A smaller bend angle means a straighter knee. A straight knee is 0°."},
    "right_knee_deg": {"display_name": "Right knee bend", "unit": "deg", "definition": "Right knee bend measured from straight.", "comparison_note": "A smaller bend angle means a straighter knee. A straight knee is 0°."},
    "trunk_tilt_deg": {"display_name": "Trunk tilt", "unit": "deg", "definition": "Trunk tilt from vertical at this detected event, measured between the hip and shoulder midpoints."},
    "left_trunk_thigh_deg": {"display_name": "Left trunk-thigh bend", "unit": "deg", "definition": "Left shoulder-based trunk-to-thigh bend at this event. This describes estimated posture, not anatomical hip rotation."},
    "right_trunk_thigh_deg": {"display_name": "Right trunk-thigh bend", "unit": "deg", "definition": "Right shoulder-based trunk-to-thigh bend at this event. This describes estimated posture, not anatomical hip rotation."},
    "knee_diff_deg": {"display_name": "Knee bend difference", "unit": "deg", "definition": "Absolute difference between left and right knee bend at the same event frame."},
}

EVENT_TIMING = {"display_name": "Time to next event", "unit": "s", "definition": "Elapsed time from this event to the next listed event or sampled posture. This is calculated from their video timestamps."}

POST_LANDING_METRICS = {
    "time_after_landing_s": {"display_name": "Time after landing", "unit": "s", "definition": "Actual time between detected landing and this sampled frame. The frame is selected within a 0.09–0.15-second window, so the delay depends on available video frames."},
    "trunk_change_deg": {"display_name": "Trunk tilt change", "unit": "deg", "definition": "Absolute change in trunk tilt between detected landing and the sampled posture shortly afterward. It does not describe the full landing absorption phase."},
}

INTERVAL_METRICS = {
    "duration_s": {"display_name": "Duration", "unit": "s", "definition": "Time between the displayed interval boundaries. A shortened preparation window may cover less than 0.5 seconds."},
    "max_left_knee_deg": {"display_name": "Max left knee bend", "unit": "deg", "source": "left_knee_deg", "reduction": "maximum", "definition": "Greatest left knee bend among available frames in this interval. It may occur at a different time from the right knee peak."},
    "max_right_knee_deg": {"display_name": "Max right knee bend", "unit": "deg", "source": "right_knee_deg", "reduction": "maximum", "definition": "Greatest right knee bend among available frames in this interval. It may occur at a different time from the left knee peak."},
    "max_trunk_tilt_deg": {"display_name": "Max trunk tilt", "unit": "deg", "source": "trunk_tilt_deg", "reduction": "maximum", "definition": "Greatest trunk tilt from vertical among available frames in this interval."},
    "min_pelvis_height_m": {"display_name": "Lowest pelvis height", "unit": "m", "source": "pelvis_height_m", "reduction": "minimum", "definition": "Lowest estimated pelvis height above the ankle-based ground reference among available frames in this interval."},
}

INTERVAL_DEFINITIONS = {
    "vertical_jump": {
        "preparation": {"display_name": "Preparation window", "start_event": None, "end_event": "takeoff", "window_s": 0.5, "exclude_end": True, "definition": "Fixed 0.5-second window before takeoff, excluding the takeoff frame. Shortened at the video or selected interval start; it does not detect the true crouch onset."},
        "ascent": {"display_name": "Ascent", "start_event": "takeoff", "end_event": "apex", "definition": "Detected takeoff through the highest pelvis frame, including both boundary frames."},
        "descent": {"display_name": "Descent", "start_event": "apex", "end_event": "landing", "definition": "Highest pelvis frame through detected landing, including both boundary frames. This does not cover absorption after landing."},
        "flight": {"display_name": "Flight", "start_event": "takeoff", "end_event": "landing", "exclude_end": True, "definition": "Detected takeoff up to detected landing, excluding the landing frame."},
    },
    "squat": {
        "preparation": {"display_name": "Preparation window", "start_event": None, "end_event": "start", "window_s": 0.5, "exclude_end": True, "definition": "Fixed 0.5-second window before detected squat start, excluding the start frame. It may include initial descent because start uses a knee-bending threshold. Shortened at the video or selected interval start."},
        "descent": {"display_name": "Descent", "start_event": "start", "end_event": "bottom", "definition": "Detected squat start through greatest knee bend, including both boundary frames. The knee threshold may omit the initial descent."},
        "ascent": {"display_name": "Ascent", "start_event": "bottom", "end_event": "end", "definition": "Greatest knee bend through detected squat end, including both boundary frames. This may end before fully upright standing."},
    },
}

# Posture sampled a short time after an event, with its extra measurements; only movements listed here get one.
POST_EVENT_SAMPLES = {
    "vertical_jump": {"name": "early_post_landing", "after_event": "landing", "window_s": (0.09, 0.15), "measurements": POST_LANDING_METRICS},
}

SECTION_ORDER = {
    "vertical_jump": ["preparation", "start", "takeoff", "ascent", "apex", "descent", "landing", "early_post_landing"],
    "squat": ["preparation", "start", "descent", "bottom", "ascent", "end"],
}


ANGLE_LABELS = {"knee": "knee bend angle", "elbow": "elbow bend angle", "trunk_thigh": "trunk-to-thigh bend angle"}
ANGLE_LIMITATIONS = {"trunk_thigh": "Shoulder-based trunk-thigh proxy, not anatomical hip rotation"}
HEIGHT_LANDMARKS = {
    "pelvis": ("Pelvis", ["left_hip", "right_hip"]),
    "left_ankle": ("Left ankle", ["left_ankle"]),
    "right_ankle": ("Right ankle", ["right_ankle"]),
    "mean_ankle": ("Average ankle", ["left_ankle", "right_ankle"]),
}


def report_definitions(frame_indices: np.ndarray, kinematics: dict[str, np.ndarray]) -> dict:
    """Describe measurements, movement phases, and landmark-score fields in one report section."""
    definitions = {}

    # Bending angles, side differences, and trunk tilt.
    for name, landmarks in ANGLE_LANDMARKS.items():
        for side in ("left", "right"):
            definitions[f"{side}_{name}_deg"] = {
                "display_name": f"{side.title()} {ANGLE_LABELS[name]}",
                "group": "Joint angles",
                "unit": "deg",
                "landmarks": [f"{side}_{joint}" for joint in landmarks],
                "definition": "180 minus the 3D interior angle at the middle landmark; straight is zero",
            }
            if name in ANGLE_LIMITATIONS:
                definitions[f"{side}_{name}_deg"]["limitation"] = ANGLE_LIMITATIONS[name]
    for name in ("knee", "elbow"):
        definitions[f"{name}_diff_deg"] = {
            "display_name": f"Left-right {name} angle difference",
            "group": "Joint angles",
            "unit": "deg",
            "landmarks": [f"{side}_{joint}" for side in ("left", "right") for joint in ANGLE_LANDMARKS[name]],
            "definition": "Absolute left-right angle difference at the same timestamp",
        }
    definitions["trunk_tilt_deg"] = {
        "display_name": "Trunk tilt from upright",
        "group": "Body alignment",
        "unit": "deg",
        "landmarks": ["left_hip", "right_hip", "left_shoulder", "right_shoulder"],
        "definition": "Angle from upward world vertical to pelvis-to-shoulder midpoint vector",
    }

    # Pelvis displacement relative to the first finite position.
    for axis in ("x", "y", "z", None):
        name = f"pelvis_d{axis}_m" if axis else "pelvis_distance_m"
        definitions[name] = {
            "display_name": f"Pelvis displacement on {axis.upper()} axis" if axis else "Pelvis distance from starting position",
            "group": "Pelvis movement",
            "unit": "m",
            "landmarks": ["left_hip", "right_hip"],
            "definition": (
                f"Signed {axis}-axis pelvis midpoint displacement from the first finite pelvis frame"
                if axis else "Euclidean pelvis midpoint distance from the first finite pelvis frame; not path length"
            ),
            "limitation": "WHAM world trajectory estimate; y is up and horizontal axes are model-defined",
        }
    valid_pelvis = np.flatnonzero(np.isfinite(kinematics["pelvis_distance_m"]))
    reference = int(frame_indices[valid_pelvis[0]]) if len(valid_pelvis) else None
    for name in definitions:
        definitions[name]["coordinate_system"] = "joints_3d_world_m"
        if name.startswith("pelvis_d"):
            definitions[name]["reference_frame_index"] = reference

    # Static-camera heights above the exported floor reference.
    for name, (label, landmarks) in HEIGHT_LANDMARKS.items():
        definitions[f"{name}_height_m"] = {
            "display_name": f"{label} height above estimated floor",
            "group": "Height above estimated floor",
            "unit": "m",
            "landmarks": landmarks,
            "coordinate_system": "joints_3d_static_camera_m",
            "definition": "Mean landmark y coordinate above the exported ankle-based floor reference",
            "floor_reference": "10th percentile of mean ankle height before analysis smoothing",
            "limitation": "Estimated reference, not a detected floor plane or proof of foot contact; negative heights are retained",
        }
    return {
        "measurements": definitions,
        "measurement_group_order": [
            "Joint angles",
            "Body alignment",
            "Pelvis movement",
            "Height above estimated floor",
        ],
        "movement_types": MOVEMENT_TYPES,
        "movement_metrics": METRIC_DEFINITIONS,
        "movement_metric_group_order": METRIC_GROUPS,
        "movement_phases": PHASE_DEFINITIONS,
        "event_measurements": POSTURE_DEFINITIONS,
        "event_timing": EVENT_TIMING,
        "post_event_samples": POST_EVENT_SAMPLES,
        "movement_section_order": SECTION_ORDER,
        "movement_intervals": INTERVAL_DEFINITIONS,
        "interval_measurements": INTERVAL_METRICS,
        "movement_input_quality": {
            "method": "Check each required 2D landmark score against the threshold, including missing scores and missing pose frames",
            "window": "Preparation window through the final event or available post-event sample, bounded by the selected interval. Checks shoulders, hips, knees, and ankles",
            "status": "review means at least one low score, missing score, or missing pose frame; scores_above_threshold does not establish 3D accuracy",
            "low_score_frame_count": "Frames with at least one required landmark below the threshold",
            "missing_score_frame_count": "Detected frames missing at least one required finite landmark score",
            "minimum_landmark_score": "Lowest available required landmark score in the movement window",
        },
        "landmark_scores": {
            "method": "Minimum ViTPose 2D score across the landmarks listed in definitions.measurements; null if any required score is missing; not 3D accuracy",
            "landmark_scores": "Per-frame scores keyed by measurement name, using its weakest required landmark",
            "landmark_score_at_min": "Landmark score at the frame with the minimum measurement value, not the minimum score",
            "landmark_score_at_max": "Landmark score at the frame with the maximum measurement value, not the maximum score",
            "mean_landmark_score": "Mean of all available per-measurement landmark scores, including frames with nonfinite measurement values",
            "low_landmark_score_fraction": "Fraction of available scores below quality.landmark_score_threshold",
            "finite_frame_count": "Number of finite measurement values, regardless of landmark scores",
            "frames_above_score_threshold": "Number of finite measurements whose landmark score meets quality.landmark_score_threshold; null if any finite measurement lacks a score",
        },
    }
