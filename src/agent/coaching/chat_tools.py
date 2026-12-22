"""The read-only tools the follow-up chat model can call: report lookups and the paper search."""

from math import isfinite

from agent.coaching.report_facts import coaching_facts, has_tracking_warning, measurement_context


FOLLOW_UP_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_coaching_fact",
            "description": "Answer a direct question about a saved repetition measurement, a comparison between repetitions, or how much higher or lower one was. Use the exact metric key or table label; each measurement's definition says what it covers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "measurement": {"type": "string", "description": "Exact metric key or display label from the report"},
                    "movement_ids": {"type": "array", "items": {"type": "string"}, "description": "Requested movement IDs or repetition labels from the report. Omit to compare all repetitions."},
                    "phase": {"type": "string", "description": "Event key for a posture measurement, from the report. Omit for overall movement measurements."},
                    "reduction": {"type": "string", "enum": ["minimum", "maximum"], "description": "Optional statistic over a named interval. Omit for event snapshots or overall metrics."},
                },
                "required": ["measurement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_movement_overview",
            "description": "Get whole-video summaries, definitions, quality, and overall movement metrics. Lists available events and intervals with timing; use get_phase_measurements for their detailed measurements.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_phase_measurements",
            "description": "Read posture at a named event or extrema over a named interval from the saved report. A posture sample taken shortly after an event is listed as an event too.",
            "parameters": {
                "type": "object",
                "properties": {
                    "movement_id": {"type": "string", "description": "Movement ID from the overview"},
                    "phase": {"type": "string", "description": "Event or interval name from the overview"},
                },
                "required": ["movement_id", "phase"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_measurement_series",
            "description": "Read the numeric time series behind a measurement chart, with detected event times and exact extrema. Use for trends or changes over time, not for overall summaries. Measurement names are listed in the overview definitions. Optionally limit to one movement's detected event span. Values use the report's units; long series are sampled to at most 120 points.",
            "parameters": {
                "type": "object",
                "properties": {
                    "measurement": {"type": "string", "description": "Measurement key or display name from the report"},
                    "movement_id": {"type": "string", "description": "Optional movement ID from the overview"},
                },
                "required": ["measurement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search curated academic papers for research evidence or coaching guidance. Returns cited PDF pages and extracted text. Use report tools for this video's measurements.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Specific research question or topic to search"},
                },
                "required": ["query"],
            },
        },
    },
]


def get_coaching_fact(
    report: dict, measurement: str, movement_ids: list[str] | None = None, phase: str | None = None,
    reduction: str | None = None, *, prefer_lower: bool = False,
) -> dict:
    """Look up the requested measurement and return display-ready report text."""
    if not isinstance(measurement, str) or not measurement.strip():
        raise ValueError("Choose a specific measurement from the report overview.")
    if phase is not None and not isinstance(phase, str):
        raise ValueError("Phase must be an event key from the report overview.")
    if reduction is not None and (not phase or reduction not in ("minimum", "maximum")):
        raise ValueError("Minimum or maximum requires a named interval.")
    context = measurement_context(report)
    if movement_ids is not None:
        if not isinstance(movement_ids, list) or not movement_ids or not all(isinstance(name, str) for name in movement_ids):
            raise ValueError("Provide movement IDs or labels as a list.")
        movements_by_name = {
            name.casefold(): movement
            for movement in context["movements"]
            for name in (movement["movement_id"], movement["label"])
        }
        requested = [name.strip().casefold() for name in movement_ids]
        if any(name not in movements_by_name for name in requested):
            raise ValueError("A requested repetition was not found. Use the labels from the report overview.")
        selected_ids = {movements_by_name[name]["movement_id"] for name in requested}
        context["movements"] = [movement for movement in context["movements"] if movement["movement_id"] in selected_ids]
    if len({movement["type"] for movement in context["movements"]}) > 1:
        raise ValueError("Choose repetitions of the same movement type.")

    facts = coaching_facts(
        context, measurement=measurement.strip().casefold(), event=phase.strip().casefold() if phase else None,
        frames=report["frames"] if reduction else (), reduction=reduction, prefer_lower=prefer_lower,
    )
    if len(facts) != 1:
        raise ValueError("This measurement is unavailable for the selected repetitions. Check its exact name and event in the report overview.")
    fact = facts[0]
    text = f"**{fact['title']}.** {fact['sentence']}"
    review = [movement["label"] for movement in context["movements"] if has_tracking_warning(movement["input_quality"])]
    if review:
        text += f" Tracking issues make the measurements for {', '.join(review)} uncertain."
    return {"answer": text, "definition": fact["definition"], "comparison_note": fact["comparison_note"]}


def get_movement_overview(report: dict) -> dict:
    """List movements, timing, and overall measurements without phase-level detail."""
    context = measurement_context(report)
    # Keep event and interval metadata so the model can request the relevant detail.
    for movement in context["movements"]:
        for field in ("phases", "intervals"):
            movement[field] = {
                name: {key: value for key, value in entry.items() if key != "measurements"}
                for name, entry in movement[field].items()
            }
    return context


def get_phase_measurements(report: dict, movement_id: str, phase: str) -> dict:
    """Return posture at a named event or extrema over a named movement interval."""
    if not isinstance(movement_id, str) or not isinstance(phase, str):
        raise ValueError("movement_id and phase must be strings")

    source = next((item for item in report["movements"] if item["id"] == movement_id), None)
    if source is None:
        raise ValueError(f"Unknown movement ID: {movement_id}")
    interval = source["intervals"].get(phase)
    if interval is not None:
        return {"movement_id": movement_id, "type": source["type"], "phase": phase, "interval": interval}
    event = source["phases"].get(phase)
    if event is None:
        available = ", ".join([*source["phases"], *source["intervals"]])
        raise ValueError(f"No measurements for phase {phase!r}; available: {available}")
    return {
        "movement_id": movement_id,
        "type": source["type"],
        "phase": phase,
        "event": event,
    }


def get_measurement_series(report: dict, measurement: str, movement_id: str | None = None) -> dict:
    """Give follow-up chat one saved frame measurement without sending the full report."""
    definitions = report["definitions"]["measurements"]
    if isinstance(measurement, str) and measurement not in definitions:
        name = measurement.strip().casefold()
        names = report["definitions"].get("event_measurements", {})
        matches = [
            key for key, definition in definitions.items()
            if name and name in {
                definition.get("display_name", "").casefold(),
                names.get(key, {}).get("display_name", "").casefold(),
            }
        ]
        if len(matches) == 1:
            measurement = matches[0]
    if not isinstance(measurement, str) or measurement not in definitions:
        raise ValueError(f"Unknown measurement: {measurement}; available: {', '.join(definitions)}")
    if movement_id is not None and not isinstance(movement_id, str):
        raise ValueError("movement_id must be a string")

    movements = report["movements"]
    if movement_id is not None:
        movement = next((item for item in movements if item["id"] == movement_id), None)
        if movement is None:
            raise ValueError(f"Unknown movement ID: {movement_id}")
        event_times = [event["time_seconds"] for event in movement["phases"].values()]
        if not event_times:
            raise ValueError(f"No timed events for movement ID: {movement_id}")
        start_s, end_s = min(event_times), max(event_times)
        movements = [movement]
    else:
        selection = report["analysis_selection"]
        start_s, end_s = selection["start_s"], selection["end_s"]

    # Keep all valid values for exact extrema, then bound the points sent to chat.
    points = [
        {"frame_index": frame["frame_index"], "time_seconds": frame["time_seconds"], "value": frame[measurement]}
        for frame in report["frames"]
        if frame["time_seconds"] >= start_s
        and (end_s is None or frame["time_seconds"] <= end_s)
        and isinstance(frame.get(measurement), (int, float))
        and isfinite(frame[measurement])
    ]
    limit = 120
    sampled = len(points) > limit
    shown = [points[round(index * (len(points) - 1) / (limit - 1))] for index in range(limit)] if sampled else points
    events = [
        {"movement_id": movement["id"], "phase": name, "frame_index": event["frame_index"], "time_seconds": event["time_seconds"]}
        for movement in movements
        for name, event in movement["phases"].items()
        if event["time_seconds"] >= start_s and (end_s is None or event["time_seconds"] <= end_s)
    ]
    definition = definitions[measurement]
    return {
        "measurement": measurement,
        "display_name": definition.get("display_name", measurement.replace("_", " ").title()),
        "unit": definition["unit"],
        "movement_id": movement_id,
        "start_s": start_s,
        "end_s": end_s,
        "valid_point_count": len(points),
        "sampled": sampled,
        "minimum": min(points, key=lambda point: point["value"]) if points else None,
        "maximum": max(points, key=lambda point: point["value"]) if points else None,
        "events": events,
        "points": shown,
    }
