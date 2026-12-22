"""Analysis results from the report: summary and per-repetition tables, highlights, key frames, and charts."""

from base64 import b64encode
from html import escape
from math import isfinite
from statistics import mean, pstdev
from textwrap import dedent

import altair as alt
import pandas as pd
import streamlit as st

from biomech_engine.biomechanics.definitions import DISPLAY_UNITS
from biomech_engine.constants import coco_joint_names
from ui.video import pose_landmarks, pose_overlay_frames


def is_number(value) -> bool:
    return isinstance(value, (int, float)) and isfinite(value)


TABLE_STYLE = dedent("""
    <style>
        .motion-table-wrap { width: fit-content; max-width: 100%; }
        .motion-table-wrap table.motion-table { width: auto; border-collapse: collapse; }
        .motion-table th, .motion-table td { padding: 10px 16px; border: 1px solid rgba(128,128,128,.25); text-align: left; vertical-align: top; white-space: nowrap; }
        .motion-group { background: rgba(128,128,128,.08); }
        .motion-max { background: #E2F5F2; border-radius: 4px; padding: 2px 5px; }
        .motion-help { display: inline-block; position: relative; margin-left: 4px; cursor: pointer; }
        .motion-info { opacity: .65; }
        .motion-tooltip { display: none; position: absolute; top: calc(100% + 6px); left: 0; z-index: 100; width: 290px; padding: 10px 12px; border-radius: 6px; background: #262730; color: #fff; box-shadow: 0 4px 14px rgba(0,0,0,.2); font-size: .9em; line-height: 1.5; white-space: normal; pointer-events: none; }
        .motion-help:hover .motion-tooltip, .motion-help:focus-visible .motion-tooltip { display: block; }
    </style>
""").strip()


def format_value(value, unit_key: str) -> str:
    scale, unit, decimals = DISPLAY_UNITS[unit_key]
    return f"{value * scale:.{decimals}f} {unit}" if value is not None else "Unavailable"


def summary_tables(report: dict) -> dict[str, str]:
    """Group whole-video minima, maxima and ranges using the saved definitions."""
    definitions = report["definitions"]["measurements"]
    by_group = {name: [] for name in report["definitions"]["measurement_group_order"]}
    for name, summary in report["summary"].items():
        definition = definitions[name]
        cells = [format_value(summary[field], definition["unit"]) for field in ("minimum", "maximum", "range")]
        explanation = definition["definition"]
        if definition.get("limitation"):
            explanation += ". " + definition["limitation"]
        explanation += ". Values summarize the whole video; range is maximum minus minimum, not a per-repetition measurement."
        by_group[definition["group"]].append((definition["display_name"], explanation, cells))
    columns = ["Measurement", "Minimum", "Maximum", "Range"]
    return {group: comparison_table(columns, rows, f"summary-{index}") for index, (group, rows) in enumerate(by_group.items()) if rows}


def movement_tables(report: dict) -> dict[str, dict[str, str]]:
    """Build overall and phase comparison tables for each detected movement type."""
    definitions = report["definitions"]

    # Keep repetitions in chronological order and flatten nested metric names.
    movements = sorted(report["movements"], key=lambda movement: min(phase["time_seconds"] for phase in movement["phases"].values()))
    by_type = {}
    for movement in movements:
        values = {}
        pending = [("", movement["metrics"])]
        while pending:
            prefix, fields = pending.pop()
            for name, value in fields.items():
                key = f"{prefix}.{name}" if prefix else name
                if isinstance(value, dict):
                    pending.append((key, value))
                else:
                    values[key] = value
        by_type.setdefault(movement["type"], []).append({**movement, "metrics": values})

    tables = {}
    for movement_type, repetitions in by_type.items():
        columns = ["Metric", *[movement["label"] for movement in repetitions]]
        rows, highlighted = overall_rows(definitions, repetitions)
        tables[definitions["movement_types"][movement_type]["name"].title()] = {
            "Overall measurements": comparison_table(columns, rows, f"{movement_type}-overall", highlighted),
            "Phase details": comparison_table(columns, phase_rows(definitions, movement_type, repetitions), f"{movement_type}-phases"),
        }
    return tables


def overall_rows(definitions: dict, repetitions: list[dict]) -> tuple[list[tuple], dict[int, set[int]]]:
    """Rows of repetition metrics under group headings, with the highest value per row marked."""
    metrics = definitions["movement_metrics"]
    group_order = {name: index for index, name in enumerate(definitions["movement_metric_group_order"])}
    metric_order = {name: index for index, name in enumerate(metrics)}
    names = {name for movement in repetitions for name in movement["metrics"]}
    names = sorted(names, key=lambda name: (group_order[metrics[name]["group"]], metric_order[name]))

    rows, highlighted = [], {}
    previous_group = None
    for name in names:
        definition = metrics[name]
        if definition["group"] != previous_group:
            rows.append((definition["group"], None, None))
            previous_group = definition["group"]

        # Compare the rounded values that are displayed, so ties are marked together.
        scale, unit, decimals = DISPLAY_UNITS[definition["unit"]]
        values = [movement["metrics"].get(name) for movement in repetitions]
        displayed = [round(value * scale, decimals) if is_number(value) else None for value in values]
        valid = [value for value in displayed if value is not None]
        if len(valid) > 1:
            highlighted[len(rows)] = {index for index, value in enumerate(displayed) if value == max(valid)}
        cells = [f"{value:.{decimals}f} {unit}" if value is not None else "Unavailable" for value in displayed]
        rows.append((definition["display_name"], definition["definition"], cells))
    return rows, highlighted


def phase_rows(definitions: dict, movement_type: str, repetitions: list[dict]) -> list[tuple]:
    """Rows of phase times, then event postures and interval maxima in stage order."""
    phases = definitions["movement_phases"][movement_type]
    intervals = definitions["movement_intervals"][movement_type]

    # Detected phase timestamps on the original video timeline.
    rows = [("Phases — time in video", None, None)]
    for name in dict.fromkeys(name for movement in repetitions for name in movement["phases"]):
        cells = []
        for movement in repetitions:
            phase = movement["phases"].get(name)
            cells.append(f"{phase['time_seconds']:.3f} s" if phase is not None else "Unavailable")
        rows.append((phases[name]["display_name"], phases[name]["definition"] + " Time is measured from the start of the video.", cells))

    for name in definitions["movement_section_order"][movement_type]:
        interval = name in intervals
        entries = [movement["intervals" if interval else "phases"].get(name, {}) for movement in repetitions]
        if not any("measurements" in entry for entry in entries):
            continue
        section = intervals[name] if interval else phases[name]
        sample = definitions["post_event_samples"].get(movement_type, {})
        title = section["display_name"] if interval or name == sample.get("name") else f"{section['display_name']} posture"
        rows.append((title, None, None))
        if interval:
            cells = [f"{entry['start_time_seconds']:.3f}–{entry['end_time_seconds']:.3f} s" + (" (shortened)" if entry["shortened"] else "") if entry else "Unavailable" for entry in entries]
            rows.append(("Time window", section["definition"] + " Times are measured from the start of the video.", cells))
        elif any(entry.get("time_to_next_event_s") is not None for entry in entries):
            timing = definitions["event_timing"]
            cells = [f"{entry['time_to_next_event_s']:.3f} s" if entry.get("time_to_next_event_s") is not None else "Unavailable" for entry in entries]
            rows.append((timing["display_name"], timing["definition"], cells))
        fields = definitions["interval_measurements"] if interval else definitions["event_measurements"]
        if name == sample.get("name"):
            fields = {**fields, **sample["measurements"]}
        for field, definition in fields.items():
            cells = [format_value(entry.get("measurements", {}).get(field), definition["unit"]) for entry in entries]
            rows.append((definition["display_name"], definition["definition"], cells))
    return rows


def comparison_table(columns: list[str], rows: list[tuple], table_id: str, highlighted: dict[int, set[int]] | None = None) -> str:
    """Render rows as (label, explanation, cells); rows without cells are group headings."""
    highlighted = highlighted or {}
    markup = ["<div class='motion-table-wrap'><table class='motion-table'><thead><tr>"]
    markup.extend(f"<th scope='col'>{escape(column)}</th>" for column in columns)
    markup.append("</tr></thead><tbody>")

    # Explanations float outside the row layout and show on hover or keyboard focus.
    for index, (label, explanation, cells) in enumerate(rows):
        if cells is None:
            markup.append(f"<tr class='motion-group'><th colspan='{len(columns)}'>{escape(label)}</th></tr>")
            continue
        tooltip_id = f"{table_id}-info-{index}"
        markup.append(f"<tr><td>{escape(label)} <span class='motion-help' tabindex='0' aria-label='About {escape(label)}' aria-describedby='{escape(tooltip_id)}'><span class='motion-info' aria-hidden='true'>ⓘ</span><span class='motion-tooltip' id='{escape(tooltip_id)}' role='tooltip'>{escape(explanation)}</span></span></td>")
        for cell_index, cell in enumerate(cells):
            content = escape(cell)
            if cell_index in highlighted.get(index, set()):
                content = f"<span class='motion-max' title='Highest displayed value'>{content}</span>"
            markup.append(f"<td>{content}</td>")
        markup.append("</tr>")
    markup.append("</tbody></table></div>")
    return TABLE_STYLE + "\n".join(markup)


def selected_frames(report: dict) -> list[dict]:
    """Frames inside the analyzed interval."""
    selection = report["analysis_selection"]
    return [
        frame for frame in report["frames"]
        if selection["start_s"] <= frame["time_seconds"]
        and (selection["end_s"] is None or frame["time_seconds"] <= selection["end_s"])
    ]


def phase_label(phase_definitions: dict, name: str) -> str:
    return phase_definitions.get(name, {}).get("display_name", name.replace("_", " ").title())


def highlighted_metrics(report: dict) -> list[tuple[str, list[float], str, int, str]]:
    """Up to two metrics measured in every repetition, preferring those marked as highlights."""
    definitions = report["definitions"]["movement_metrics"]
    available = {}
    for name, definition in definitions.items():
        values = []
        for movement in report["movements"]:
            value = movement["metrics"]
            for part in name.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            if not is_number(value):
                break
            values.append(value)
        if len(values) == len(report["movements"]) and values:
            scale, unit, digits = DISPLAY_UNITS[definition["unit"]]
            digits = {"s": 3, "cm": 1, "°": 1}.get(unit, digits)
            available[name] = (definition["display_name"], [value * scale for value in values], unit, digits, definition["definition"])
    preferred = [name for name in available if definitions[name].get("highlight")]
    ordered = preferred or list(available)
    return [available[name] for name in ordered[:2]]


def render_highlights(report: dict) -> None:
    """Show the repetition count and highlighted metric averages without ranking or norms."""
    movements = report["movements"]
    name = report["definitions"]["movement_types"][movements[0]["type"]]["name"]
    plural = f"{name}s" if len(movements) > 1 else name
    estimate = "Single-camera estimate; input checks do not establish 3D accuracy."
    items = [(plural.title(), str(len(movements)), "", "")]
    for label, values, unit, digits, definition in highlighted_metrics(report):
        # ± is the spread across repetitions, not measurement uncertainty.
        deviation = f"± {pstdev(values):.{digits}f} {unit} across {plural}" if len(values) > 1 else ""
        items.append((label, f"{mean(values):.{digits}f} {unit}", deviation, f"{definition} {estimate}"))
    for column, (label, value, deviation, definition) in zip(st.columns(len(items), width=930), items):
        help_text = f' <span title="{escape(definition, quote=True)}" style="cursor:pointer">ⓘ</span>' if definition else ""
        with column:
            st.html(
                '<div style="background:#fff;border-left:4px solid #0E9F8E;border-radius:0.6rem;'
                'padding:0.7rem 0.9rem;min-height:6.4rem">'
                f'<div style="font-size:0.85rem;color:#64748B">{escape(label)}{help_text}</div>'
                f'<strong style="display:block;font-size:1.7rem;line-height:1.2;color:#1E293B;margin-top:0.2rem">{escape(value)}</strong>'
                f'<span style="font-size:0.78rem;color:#64748B">{escape(deviation)}</span></div>'
            )


def with_visual_peaks(events: list[tuple], movement: dict, definitions: dict, pose_path: str, threshold: float) -> list[tuple]:
    """Each key moment as (event, label, note). A phase whose definition has a visual peak shows the frame where
    the mean height of its 2D landmarks is highest between two events instead."""
    moments = []
    for name, event in events:
        definition = definitions.get(name, {})
        check = definition.get("visual_peak")
        label = definition.get("key_moment_label") or phase_label(definitions, name)
        if check and check["start_event"] in movement["phases"] and check["end_event"] in movement["phases"]:
            try:
                fps, points_by_frame = pose_landmarks(pose_path, threshold)
            except (OSError, ValueError) as error:
                st.warning(f"Visual peak could not be selected: {error}")
                moments.append((event, label, None))
                continue
            joints = [coco_joint_names.index(landmark) for landmark in check["landmarks"]]
            first = movement["phases"][check["start_event"]]["frame_index"]
            last = movement["phases"][check["end_event"]]["frame_index"]
            candidates = [
                (index, sum(points[joint][1] for joint in joints) / len(joints))  # image y grows downward
                for index, points in points_by_frame.items()
                if first <= index < last and all(points[joint] is not None for joint in joints)
            ]
            if candidates:
                peak = min(candidates, key=lambda item: item[1])[0]
                moments.append(({"frame_index": peak, "time_seconds": peak / fps}, check["label"], check["note"]))
                continue
        moments.append((event, label, None))
    return moments


def render_key_moments(analysis: dict) -> None:
    """Show up to three source frames with detected poses at a repetition's key events."""
    report = analysis["report"]
    movements = report["movements"]
    pose_path = analysis["pose_path"]
    threshold = report["quality"]["landmark_score_threshold"]
    st.subheader("Key moments")
    chosen = 0
    if len(movements) > 1:
        chosen = st.segmented_control(
            "Repetition", range(len(movements)), default=0, required=True,
            format_func=lambda index: movements[index]["label"],
            key=f"key_moments_{pose_path}",
            label_visibility="collapsed",
        )
    movement = movements[chosen]
    definitions = report["definitions"]["movement_phases"].get(movement["type"], {})

    # Use the report's key moments, or the first, middle and last phases when none are marked.
    ordered = sorted(movement["phases"].items(), key=lambda item: item[1]["time_seconds"])
    events = [(name, event) for name, event in ordered if definitions.get(name, {}).get("key_moment")]
    if not events and ordered:
        events = [ordered[index] for index in sorted({0, len(ordered) // 2, len(ordered) - 1})]
    moments = with_visual_peaks(events[:3], movement, definitions, pose_path, threshold)
    if not moments:
        st.info("No key events are available for this movement.")
        return
    try:
        images = pose_overlay_frames(pose_path, tuple(event["frame_index"] for event, _, _ in moments), threshold)
    except (OSError, ValueError) as error:
        st.warning(f"Key moments could not be displayed: {error}")
        return

    # Embed the frames directly so they show without an image viewer.
    with st.container(width=1000):
        for column, (event, label, _) in zip(st.columns(len(moments)), moments):
            with column.container(border=True):
                image = images.get(event["frame_index"])
                if image:
                    encoded = b64encode(image).decode("ascii")
                    st.markdown(
                        f'<img src="data:image/png;base64,{encoded}" alt="{label} pose overlay" '
                        'style="display:block;width:100%;max-width:300px;height:auto;cursor:default">',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"{label} · {event['time_seconds']:.2f} s")
                else:
                    st.info(f"{label} frame is unavailable.")
    notes = [note for _, _, note in moments if note]
    st.caption(" ".join([*notes, "Pose overlays use 2D landmarks above the input score threshold." if notes
                         else "Pose overlays use detected 2D landmarks above the input score threshold."]))


def render_timeline(report: dict) -> None:
    """Plot any frame measurement over time with each repetition's events marked."""
    definitions = report["definitions"]["measurements"]
    frames = selected_frames(report)
    names = [name for name in definitions if any(is_number(frame.get(name)) for frame in frames)]
    if not names:
        st.info("No frame measurements are available for this chart.")
        return

    st.subheader("Measurement over time")
    name = st.selectbox("Choose a measurement to plot", names, format_func=lambda key: definitions[key]["display_name"])
    scale, unit, _ = DISPLAY_UNITS[definitions[name]["unit"]]
    label = definitions[name]["display_name"]
    points = [
        {"frame": frame["frame_index"], "time": frame["time_seconds"], "value": frame[name] * scale}
        for frame in frames if is_number(frame.get(name))
    ]
    chart = alt.Chart(pd.DataFrame(points)).mark_line(color="#0E9F8E", strokeWidth=2).encode(
        x=alt.X("time:Q", title="Time in video (s)", scale=alt.Scale(zero=False)),
        y=alt.Y("value:Q", title=f"{label} ({unit})", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("time:Q", title="Time", format=".2f"), alt.Tooltip("value:Q", title=label, format=".2f")],
    )

    # Shade from each repetition's first to last key event and mark the event frames.
    spans, event_points = [], []
    by_frame = {point["frame"]: point for point in points}
    for movement in report["movements"]:
        phases = report["definitions"]["movement_phases"].get(movement["type"], {})
        events = [(phase, event) for phase, event in movement["phases"].items() if phases.get(phase, {}).get("key_moment")]
        events = sorted(events or movement["phases"].items(), key=lambda item: item[1]["time_seconds"])
        if len(events) >= 2:
            spans.append({"start": events[0][1]["time_seconds"], "end": events[-1][1]["time_seconds"]})
        for phase, event in events:
            point = by_frame.get(event["frame_index"])
            if point is not None:
                event_points.append({**point, "phase": phase_label(phases, phase)})
    if spans:
        chart = alt.Chart(pd.DataFrame(spans)).mark_rect(color="#F59E0B", opacity=0.15).encode(x="start:Q", x2="end:Q") + chart
    if event_points:
        chart += alt.Chart(pd.DataFrame(event_points)).mark_circle(color="#EA580C", size=70).encode(
            x="time:Q", y="value:Q", tooltip=["phase:N", alt.Tooltip("time:Q", format=".2f")]
        )
    with st.container(width=860):
        st.altair_chart(chart.properties(height=290).configure_view(stroke=None), width="stretch")
    st.caption("Shading spans displayed movement events; orange points mark their estimated frames.")


def render_repetition_chart(report: dict) -> None:
    """Compare highlighted metrics across repetitions."""
    movements = report["movements"]
    metrics = highlighted_metrics(report) if len(movements) > 1 else []
    if not metrics:
        return
    st.subheader("Repetition comparison")
    labels = [movement["label"] for movement in movements]
    for column, (title, values, unit, digits, _) in zip(st.columns(len(metrics), width=930), metrics):
        chart = alt.Chart(pd.DataFrame({"repetition": labels, "value": values})).mark_point(filled=True, size=95, color="#0E9F8E").encode(
            x=alt.X("repetition:N", title=None, sort=labels, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value:Q", title=unit, scale=alt.Scale(zero=False), axis=alt.Axis(format=f".{digits}f")),
            tooltip=[alt.Tooltip("repetition:N", title="Repetition"), alt.Tooltip("value:Q", title=title, format=f".{digits}f")],
        )
        with column:
            st.markdown(f"**{title}**")
            st.altair_chart(chart.properties(height=220).configure_view(stroke=None), width="stretch")
    st.caption("Points show each repetition; small differences may reflect pose error.")


def render_side_chart(report: dict) -> None:
    """Compare any measurement that has left and right versions."""
    definitions = report["definitions"]["measurements"]
    pairs = [name for name in definitions if name.startswith("left_") and f"right_{name[5:]}" in definitions]
    if not pairs:
        return
    st.subheader("Left and right comparison")
    side_free = {key: definitions[key]["display_name"].removeprefix("Left ") for key in pairs}
    side_free = {key: label[:1].upper() + label[1:] for key, label in side_free.items()}
    name = st.selectbox("Choose a measurement to compare", pairs, format_func=side_free.get)
    scale, unit, _ = DISPLAY_UNITS[definitions[name]["unit"]]
    label = side_free[name]
    points = []
    for frame in selected_frames(report):
        for side in ("left", "right"):
            value = frame.get(f"{side}_{name[5:]}")
            if is_number(value):
                points.append({"time": frame["time_seconds"], "side": side.title(), "value": value * scale})
    if not points:
        st.info("No paired measurements are available for this interval.")
        return

    chart = alt.Chart(pd.DataFrame(points)).mark_line(strokeWidth=2).encode(
        x=alt.X("time:Q", title="Time in video (s)", scale=alt.Scale(zero=False)),
        y=alt.Y("value:Q", title=f"{label} ({unit})", scale=alt.Scale(zero=False)),
        color=alt.Color("side:N", title="Side", scale=alt.Scale(domain=["Left", "Right"], range=["#0E9F8E", "#EA580C"])),
        tooltip=[alt.Tooltip("time:Q", title="Time", format=".2f"), "side:N", alt.Tooltip("value:Q", title="Value", format=".2f")],
    )
    with st.container(width=860):
        st.altair_chart(chart.properties(height=330).configure_view(stroke=None), width="stretch")
    st.caption("Small side-to-side differences may reflect pose error.")
