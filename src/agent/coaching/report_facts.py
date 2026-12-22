"""Facts from one analysis report: its measurements per repetition, readable comparisons, and the lists the
chat chooses from."""

import re
from collections.abc import Sequence
from math import isfinite

from biomech_engine.biomechanics.definitions import DISPLAY_UNITS
from settings import config


def knee_lift_relevant(movement: dict) -> bool:
    """Use the measured lift and bend of both knees as a high-knee coaching heuristic."""
    knee = movement["metrics"].get("knee_drive", {})
    return all(
        knee.get(f"{side}_peak_lift_relative_to_pelvis_m", 0) >= config.high_knee_lift_m
        and knee.get(f"{side}_peak_knee_deg", 0) >= config.high_knee_bend_deg
        for side in ("left", "right")
    )


def comparison_guidance(report: dict) -> str:
    """Shared coaching guidance for interpreting estimated side-to-side measurements."""
    guidance = (
        f"Side-to-side distance differences below {config.side_difference_m * 100:g} cm and angle differences "
        f"below {config.side_difference_deg:g} degrees are approximately equal for coaching purposes. "
        "These are provisional coaching tolerances. Small gaps may reflect pose error and should not lead to "
        "asymmetry claims or corrective cues. Larger gaps are estimated differences to check in further repetitions. "
        "Always give the measured values when the user requests them, even for approximately equal sides."
    )
    jumps = [movement for movement in report["movements"] if movement.get("type") == "vertical_jump"]
    if jumps:
        high_knees = [movement["label"] for movement in jumps if knee_lift_relevant(movement)]
        guidance += (
            f" Knee lift is relevant to automatic coaching for these high-knee-like jumps: "
            f"{', '.join(high_knees) or 'none'}. Prioritize flight time, airborne rise and posture for other jumps. "
            "When asked directly about knee lift, answer with the recorded values."
        )
    return guidance


def measurement_context(report: dict) -> dict:
    """Prepare complete summarized measurement evidence for the initial interpretation."""
    movements = sorted(
        report["movements"],
        key=lambda movement: min(
            (phase["time_seconds"] for phase in movement["phases"].values()),
            default=float("inf"),
        ),
    )
    return {
        "movements": [
            {
                "movement_id": movement["id"],
                "label": movement["label"],
                "type": movement["type"],
                "phases": movement["phases"],
                "metrics": movement["metrics"],
                "input_quality": movement["input_quality"],
                "intervals": movement["intervals"],
            }
            for movement in movements
        ],
        "quality": report["quality"],
        "analysis_selection": report["analysis_selection"],
        "definitions": report["definitions"],
        "summary": report["summary"],
    }


def has_tracking_warning(quality: dict) -> bool:
    """Ignore short missing-pose gaps when deciding whether to show a warning."""
    return bool(
        quality["missing_pose_frame_count"] >= 5
        or quality["low_score_landmarks"]
        or quality["missing_score_landmarks"]
    )


def measurement_rows(
    metadata: dict, movements: list[dict], *, event: str | None = None,
    all_events: bool = False, frames: Sequence[dict] = (),
):
    """Pair each saved measurement with its event and values across repetitions."""
    metric_definitions = metadata["movement_metrics"]
    phase_definitions = metadata["movement_phases"].get(movements[0]["type"], {})
    intervals = metadata["movement_intervals"].get(movements[0]["type"], {})
    event_definitions = metadata["event_measurements"]
    if event is None:
        for key, definition in metric_definitions.items():
            values = []
            for movement in movements:
                value = movement["metrics"]
                for part in key.split("."):
                    value = value.get(part) if isinstance(value, dict) else None
                values.append(value)
            title = definition["display_name"]
            if definition.get("peak_during") in intervals:  # tells it apart from the same measurement at an event
                title += f" at its peak during {intervals[definition['peak_during']]['display_name'].lower()}"
            yield key, None, None, title, definition, values
    for phase, phase_definition in phase_definitions.items():
        if event is not None and event != phase:
            continue
        if event is None and not all_events and not phase_definition.get("key_moment"):
            continue
        phase_title = phase_definition["display_name"].lower()
        for key, definition in event_definitions.items():
            values = [movement["phases"].get(phase, {}).get("measurements", {}).get(key) for movement in movements]
            yield key, phase, None, f"{definition['display_name']} at {phase_title}", definition, values

    # Saved interval values that are not frame extrema, such as the interval's duration.
    for phase, interval_definition in intervals.items():
        if (event is None and not all_events) or (event is not None and event != phase):
            continue
        for key, definition in metadata["interval_measurements"].items():
            if "source" not in definition:
                values = [movement["intervals"].get(phase, {}).get("measurements", {}).get(key) for movement in movements]
                yield key, phase, None, f"{definition['display_name']} of {interval_definition['display_name'].lower()}", definition, values

    # Calculate extrema from observed frames within each saved interval.
    if not frames or (event is None and not all_events):
        return
    for phase, interval_definition in intervals.items():
        if event is not None and event != phase:
            continue
        label = interval_definition["display_name"].lower()
        samples = []
        for movement in movements:
            interval = movement["intervals"].get(phase, {})
            start, end = interval.get("start_frame_index"), interval.get("end_frame_index")
            if end is not None and interval_definition.get("exclude_end"):
                end -= 1
            samples.append([frame for frame in frames if start is not None and end is not None and start <= frame["frame_index"] <= end])
        for key, definition in event_definitions.items():
            observed = [
                [frame[key] for frame in group if isinstance(frame.get(key), (int, float)) and isfinite(frame[key])]
                for group in samples
            ]
            for reduction, reduce in (("minimum", min), ("maximum", max)):
                title = f"{definition['display_name']}, {reduction} during {label}"
                yield key, phase, reduction, title, definition, [reduce(values, default=None) for values in observed]


def coaching_facts(
    context: dict, *, measurement: str | None = None, event: str | None = None,
    frames: Sequence[dict] = (), reduction: str | None = None, prefer_lower: bool = False,
    include_side_patterns: bool = False, include_differences: bool = False, for_notes: bool = False, all_events: bool = False,
) -> list[dict[str, str]]:
    """Build readable observations from comparable measurements in the report."""
    groups = {}
    for movement in context["movements"]:
        groups.setdefault(movement["type"], []).append(movement)

    facts = []
    for movements in groups.values():
        movement_facts = {}
        displayed_values = {}
        side_formats = {}
        # Format the values once and keep their repetition labels attached.
        for key, phase, statistic, title, definition, values in measurement_rows(
            context["definitions"], movements, event=event, frames=frames, all_events=all_events,
        ):
            if measurement and (phase != event or statistic != reduction):
                continue
            if measurement and measurement not in (key.casefold(), definition["display_name"].casefold()):
                continue
            if not all(isinstance(value, (int, float)) and isfinite(value) for value in values):
                continue
            measured_movements = movements
            if for_notes and key.startswith("knee_drive.") and definition["unit"] == "m":
                relevant = [(movement, value) for movement, value in zip(movements, values) if knee_lift_relevant(movement)]
                if not relevant:
                    continue
                measured_movements, values = zip(*relevant)
                if key == "knee_drive.asymmetry_m" and all(value < config.side_difference_m for value in values):
                    continue
            scale, unit, decimals = DISPLAY_UNITS[definition["unit"]]
            tolerance = {"m": config.side_difference_m, "deg": config.side_difference_deg}.get(definition["unit"], 0) * scale
            side_formats[title] = (tolerance, unit, decimals)
            displayed = [(movement["label"], round(value * scale, decimals)) for movement, value in zip(measured_movements, values)]
            separator = "" if unit == "°" else " "
            amounts = [f"{value:.{decimals}f}".rstrip("0").rstrip(".") + f"{separator}{unit}" for _, value in displayed]
            if len(displayed) == 1:
                sentence = f"{displayed[0][0]} measured {amounts[0]}."
            elif len(set(amounts)) == 1:
                subset = " relevant" if len(displayed) < len(movements) else ""
                sentence = f"All {len(displayed)}{subset} repetitions measured {amounts[0]}."
            elif len(displayed) == 2:
                sentence = f"{displayed[0][0]} measured {amounts[0]}, compared with {amounts[1]} for {displayed[1][0]}."
            elif len(displayed) <= 10:
                # List every repetition so none of the values has to be guessed.
                listed = [f"{label} {amount}" for (label, _), amount in zip(displayed, amounts)]
                sentence = f"{', '.join(listed[:-1])} and {listed[-1]}."
            else:
                low = min(range(len(displayed)), key=lambda i: displayed[i][1])
                high = max(range(len(displayed)), key=lambda i: displayed[i][1])
                sentence = f"Values ranged from {amounts[low]} in {displayed[low][0]} to {amounts[high]} in {displayed[high][0]}."
            if (measurement or include_differences) and len(set(amounts)) > 1:
                highest = max(value for _, value in displayed)
                lowest = min(value for _, value in displayed)
                difference = f"{highest - lowest:.{decimals}f}".rstrip("0").rstrip(".")
                if len(displayed) == 2:
                    if prefer_lower:
                        lower_label = min(displayed, key=lambda item: item[1])[0]
                        sentence += f" {lower_label} measured {difference}{separator}{unit} lower."
                    else:
                        higher_label = max(displayed, key=lambda item: item[1])[0]
                        sentence += f" {higher_label} was {difference}{separator}{unit} higher."
                else:
                    sentence += f" The difference between the highest and lowest was {difference}{separator}{unit}."
            movement_facts[title] = {
                "title": title,
                "sentence": sentence,
                "definition": definition["definition"],
                "comparison_note": definition.get("comparison_note", ""),
            }
            if key == "knee_drive.asymmetry_m" and all(value < config.side_difference_m for value in values):
                movement_facts[title]["comparison_note"] = "The measured side-to-side gaps are below the provisional coaching tolerance and may reflect pose error."
            if include_side_patterns:
                group = definition.get("group", "Event posture" if phase else "Other measurements")
                movement_facts[title]["groups"] = ["Knee movement" if group == "Knee angles" else group]
                displayed_values[title] = displayed
                if len(displayed) == 1:
                    pattern = f"Only {displayed[0][0]} was measured."
                elif len(set(amounts)) == 1:
                    pattern = "The displayed values were the same across repetitions."
                else:
                    low = min(value for _, value in displayed)
                    high = max(value for _, value in displayed)
                    minimum = ", ".join(label for label, value in displayed if value == low)
                    maximum = ", ".join(label for label, value in displayed if value == high)
                    pattern = f"Highest in {maximum}, lowest in {minimum}."
                    movement_facts[title]["highest"] = maximum
                movement_facts[title]["pattern"] = pattern

        facts.extend(movement_facts.values() if measurement else paired_sides(movement_facts, displayed_values, include_side_patterns, side_formats))
    return facts


def paired_sides(movement_facts: dict[str, dict], displayed_values: dict, include_side_patterns: bool, side_formats: dict) -> list[dict]:
    """Merge each left and right fact into one, with which side measured higher in each repetition."""
    paired_facts = []
    for title, fact in movement_facts.items():
        side, _, name = title.partition(" ")
        if side not in {"Left", "Right"}:
            paired_facts.append(fact)
            continue
        left = movement_facts.get(f"Left {name}")
        right = movement_facts.get(f"Right {name}")
        if not left or not right:
            paired_facts.append(fact)
        elif side == "Left":
            paired = {
                "title": name[0].upper() + name[1:],
                "sentence": f"Left: {left['sentence']} Right: {right['sentence']}",
                "definition": f"{left['definition']} {right['definition']}",
                "comparison_note": left["comparison_note"] or right["comparison_note"],
            }
            if include_side_patterns:
                # Compare within each repetition using the provisional coaching tolerance.
                paired["groups"] = left["groups"]
                paired["pattern"] = f"Left: {left['pattern']} Right: {right['pattern']}"
                pattern = []
                higher_sides = set()
                within_tolerance = {}
                gaps = []
                tolerance, unit, decimals = side_formats[title]
                for (label, left_value), (_, right_value) in zip(displayed_values[title], displayed_values[f"Right {name}"]):
                    gap = abs(left_value - right_value)
                    higher_side = "left" if left_value > right_value else "right"
                    gaps.append((gap, label, higher_side))
                    within_tolerance[label] = left_value == right_value or gap < tolerance
                    if left_value == right_value:
                        pattern.append(f"{label}: equal at the displayed precision.")
                        continue
                    if within_tolerance[label]:
                        pattern.append(f"{label}: approximately equal within the provisional coaching tolerance; the gap may reflect pose error.")
                        continue
                    higher_sides.add(higher_side)
                    pattern.append(f"{label}: the {higher_side} side measured higher.")
                if len(higher_sides) == 2:
                    pattern.append("The side with the higher value switched across repetitions.")
                paired["side_pattern"] = " ".join(pattern)
                paired["within_tolerance"] = within_tolerance
                gap, label, higher_side = max(gaps, key=lambda item: item[0])
                amount = f"{gap:.{decimals}f}".rstrip("0").rstrip(".") + (unit if unit == "°" else f" {unit}")
                if not gap:
                    paired["card_summary"] = "Left and right values matched at the displayed precision."
                elif all(within_tolerance.values()):
                    paired["card_summary"] = f"Similar on both sides, with a maximum difference of {amount}."
                else:
                    paired["card_summary"] = f"The largest side-to-side difference was {amount} in {label}, with the {higher_side} side higher."
            paired_facts.append(paired)
    return paired_facts


def measurement_choices(report: dict) -> list[dict]:
    """List report measurements the chat can look up, without exposing their values."""
    context = measurement_context(report)
    choices = []
    for kind in dict.fromkeys(movement["type"] for movement in context["movements"]):
        movements = [movement for movement in context["movements"] if movement["type"] == kind]
        for key, phase, reduction, title, definition, values in measurement_rows(
            context["definitions"], movements, all_events=True, frames=report["frames"]
        ):
            labels = [
                movement["label"] for movement, value in zip(movements, values)
                if isinstance(value, (int, float)) and isfinite(value)
            ]
            if labels:
                choices.append({
                    "measurement": key,
                    "phase": phase,
                    "reduction": reduction,
                    "title": title,
                    "label": definition["display_name"],
                    "scope": definition.get("scope"),
                    "definition": definition["definition"],
                    "comparison_note": definition.get("comparison_note", ""),
                    "repetitions": labels,
                })
    return choices


def report_topic(report: dict) -> str:
    """The analysed movement in words, for searching the papers."""
    movements = sorted({movement["type"].replace("_", " ") for movement in report["movements"]})
    selected = report["analysis_selection"]["movement"].replace("_", " ")
    return ", ".join(movements) or ("human movement" if selected == "general" else selected)


def report_highlights(context: dict) -> tuple[set[str], list[str]]:
    """The measurements the report highlights, and the repetitions whose tracking needs a warning."""
    definitions = context["definitions"]["movement_metrics"]
    highlighted = {definition["display_name"] for definition in definitions.values() if definition.get("highlight")}
    return highlighted, [movement["label"] for movement in context["movements"] if has_tracking_warning(movement["input_quality"])]


def measured_list(report: dict) -> str:
    """The report's measurements, named and defined once each."""
    if not report["movements"]:  # a general report defines its whole-recording measurements instead
        measurements = report["definitions"]["measurements"]
        return "\n".join(f"- {measurements[key]['display_name']}: {measurements[key]['definition']}" for key in report["summary"] if key in measurements)
    definitions = {}
    for choice in measurement_choices(report):
        name = re.sub(r"^(?:Left|Right) ", "", choice["label"])
        definitions.setdefault(name[0].upper() + name[1:], choice["definition"].replace("left ", "").replace("right ", ""))
    return "\n".join(f"- {name}: {definition}" for name, definition in definitions.items())
