"""Route a chat question and, for a lookup, match it to one saved measurement and read its value.

The model routes the question and, for a lookup, picks a measurement, window and statistic from a catalog of
the report's measurements; Python then matches that choice to exactly one saved value.
"""

import json
import re

from ollama import Client

from agent.coaching.chat_tools import get_coaching_fact
from agent.coaching.ollama_calls import ask_json
from agent.coaching.report_facts import measurement_choices
from settings import config


# How to route a question and, for a lookup, how to pick from the measurement catalog.
ROUTING_PROMPT = (
    "Route the latest user message about a movement video. Return a JSON object with route, measurement, "
    "window, statistic, repetitions (a list of display labels), comparison ('lower' or 'higher'), "
    "and clarification (a string). "
    "Use route 'interpret' for questions about what a measurement means for this video, how the movement looks, "
    "what to change, or how several observations fit together. This also applies to requests to explain a prior "
    "numerical reply. If the question asks for both a number and an interpretation, choose 'interpret'. "
    "An open-ended request to judge which repetition is better is an interpretation. "
    "Compare relevant criteria even if the user did not pick a specific goal. "
    "Use route 'lookup' when a specific saved number or numeric comparison fully answers the question. "
    "Asking which repetition measured higher or lower and by how much is a numeric comparison. "
    "A question asking how much, how far, how high, how bent, how straight or how long a quantity in the catalog "
    "was at a named event or during a named interval asks for a saved number, so it is a lookup. "
    "If the catalog does not measure the quantity asked about, do not substitute another measurement for it. "
    "For a lookup, copy one exact measurement key, one window key under that measurement, "
    "and one statistic key under that window. When either side of a paired measurement is suitable, select one side. "
    "Both sides of a body measurement are one lookup. Python handles the side selection. "
    "Select a difference or symmetry metric only when the user asks for the gap between sides. "
    "A snapshot or whole-repetition measurement uses 'value'. The 'minimum' and 'maximum' are over the named interval. "
    "Use the measurement's start and end described in the catalog. A measure that includes frames outside "
    "the requested time window cannot answer the question, even when it measures the same body part. "
    "If the user says 'after' an event, exclude measurements whose definition starts before that event. "
    "If the requested property increases as the underlying angle or value decreases, select comparison 'lower' "
    "and choose 'minimum' for an interval extremum. Do not select a peak in the opposite direction. "
    "Use prior turns to resolve references. "
    "Use an empty repetitions list when the user gives no restriction so all available repetitions are compared. "
    "Use route 'clarify' when a specific measurement can refer to several times or statistics and the user gives no way to choose. "
    "Mentioning a repetition does not specify an event or interval within it. Ask one short question with concrete choices. "
    "Leave clarification empty when the route is 'lookup'. "
    "Use route 'concept' when the user asks what a term, technique or idea means, such as a biomechanics or "
    "coaching concept, rather than about this video's values or how this movement looked. "
    "Use route 'other' for research questions or chart trends. "
    "When the catalog can answer a direct measurement question, use lookup. Do not answer the question yourself.\n\n"
)

# Words that ask for the lowest or the highest value over an interval; angles here are measured from straight.
LOWER_WORDS = r"\b(?:lowest|least|smallest|minimum|min|straight\w*|upright|shortest)\b"
HIGHER_WORDS = r"\b(?:highest|most|largest|greatest|biggest|maximum|max|peak|deepest|longest)\b"
UNAVAILABLE = ("clarify", "I couldn’t match that question to a saved measurement. Can you specify which part of the movement you mean?")


def plain_words(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def names_measurement(question: str, report: dict) -> bool:
    """Whether the question names one of the report's measurements."""
    words = plain_words(question)
    names = {
        re.sub(r"^(?:left|right) ", "", plain_words(re.sub(r"\(.*?\)", "", term)))  # "knee bend" names both sides
        for choice in measurement_choices(report)
        for term in (choice["label"], choice["measurement"].replace("_", " "))
    }
    return any(name and re.search(rf"\b{re.escape(name)}\b", words) for name in names)


def route_question(
    client: Client, model: str, report: dict, messages: list[dict[str, str]], question: str,
) -> tuple[str, str | None]:
    """The route for the question, with the verified value text for a lookup or the question to ask for clarify."""
    # "How many squats/jumps/reps": the count is the report's repetition list, not a measurement.
    words = plain_words(question)
    movement_names = {item["name"] for item in report["definitions"]["movement_types"].values()}
    counted = "|".join(re.escape(name) for name in sorted(movement_names))
    count = re.match(rf"how many ({counted}|rep|repetition)s?\b", words)
    if count and re.search(r"\b(?:should|next session|per set|recommend\w*)\b", words):
        if sum(message["role"] == "user" for message in messages) == 1 and re.fullmatch(
            r" should i (?:do|perform|complete)(?: (?:next session|per set|per session|today|tomorrow))?",
            words[count.end():],
        ):
            return "clarify", "What is your training goal for the next session, and how experienced are you with this exercise?"
        return "other", None
    if count and re.fullmatch(r"(?: did i (?:do|perform|complete)| were (?:there|detected|recorded))?(?: in (?:this|the|my) (?:video|recording|clip))?", words[count.end():]):
        analyzed = report["analysis_selection"]["movement"]
        if analyzed == "general":
            return "clarify", "General measurements do not detect repetitions. Analyze the video with a movement type to count them."
        requested = count[1]
        if requested in movement_names and requested != analyzed:
            return "clarify", f"This report counts {analyzed} repetitions. Select {requested} analysis to count {requested} repetitions."
        labels = [movement["label"] for movement in report["movements"]]
        if not labels:
            return "lookup", f"The report detected 0 {analyzed} repetitions in the selected interval."
        return "lookup", f"**Repetitions.** The report detected {len(labels)}: {', '.join(labels)}."
    if not report["movements"]:
        return "other", None
    # A moment only another movement type has ("my landing" in a squat video) is a general training question.
    metadata = report["definitions"]
    kinds = {movement["type"] for movement in report["movements"]}
    own, foreign = set(), {}
    for group in ("movement_phases", "movement_intervals"):
        for kind, phases in metadata[group].items():
            for phase, definition in phases.items():
                for name in {phase.replace("_", " "), definition["display_name"].lower()}:
                    if kind in kinds:
                        own.add(name)
                    else:
                        foreign[name] = definition["display_name"].lower()
    missing = [shown for name, shown in foreign.items() if name not in own and re.search(rf"\b{re.escape(name)}s?\b", question, re.I)]
    # "My squat" in a jump video: a movement type the video does not have.
    missing += [
        movement["name"] + "s" for kind, movement in metadata["movement_types"].items() if kind not in kinds
        and re.search(rf"\b(?:my|the|each|every|first|second|third|last)\s+{re.escape(movement['name'])}s?\b", question, re.I)
    ]
    if missing:
        names = " and ".join(sorted({metadata["movement_types"][kind]["name"] + "s" for kind in kinds}))
        return "other", f"This video has no {' or '.join(dict.fromkeys(missing))}: its movements are {names}."
    choices = measurement_choices(report)
    if not choices:
        return "other", None

    # Group the options by measurement so the model selects names, windows, and statistics directly.
    catalog = {}
    for choice in choices:
        key = choice["measurement"]
        entry = catalog.setdefault(key, {
            "label": choice["label"],
            "meaning": f"{choice['definition']} {choice['comparison_note']}".strip(),
            "windows": {},
        })
        if choice["scope"]:
            entry["scope"] = choice["scope"]
        window = choice["phase"] or "overall"
        labels = entry["windows"].setdefault(window, {}).setdefault(choice["reduction"] or "value", [])
        labels.extend(label for label in choice["repetitions"] if label not in labels)
    prompt = f"{ROUTING_PROMPT}Measurement catalog:\n{json.dumps(catalog, ensure_ascii=False)}"
    selection = ask_json(
        client, model, [{"role": "system", "content": prompt}, *messages[-5:]],
        {
            "type": "object",
            "properties": {
                "route": {"enum": ["lookup", "interpret", "clarify", "concept", "other"]},
                "measurement": {"enum": [*catalog, ""]},
                "window": {"enum": [*dict.fromkeys(window for item in catalog.values() for window in item["windows"]), ""]},
                "statistic": {"enum": ["value", "minimum", "maximum", ""]},
                "repetitions": {"type": "array", "items": {"type": "string"}},
                "comparison": {"enum": ["lower", "higher", ""]},
                "clarification": {"type": "string"},
            },
            "required": ["route", "measurement", "window", "statistic", "repetitions", "comparison", "clarification"],
        },
        think=True, options={"temperature": 0, "seed": config.agent_seed, "num_predict": 4096},  # usual thinking is under 2,100 tokens
    )
    # A plain value question naming a measurement is a lookup, which asks for the moment when several exist.
    moments = {
        phase for group in ("movement_phases", "movement_intervals") for kind in kinds
        for phase, definition in metadata[group].get(kind, {}).items()
        if any(re.search(rf"\b{re.escape(plain_words(name))}\b", words) for name in (phase, definition["display_name"]))
    }
    named = sorted(
        (choice for choice in choices if re.search(rf"\b{re.escape(re.sub(r'^(?:left|right) ', '', plain_words(choice['label'])))}\b", words)),
        key=lambda choice: -len(choice["label"]),
    )
    plain_value = re.match(r"\s*(?:what|how\s+(?:much|high|far|long|big|deep))\b", question, re.I) and not re.search(
        r"\b(?:why|should|mean|means|measure|say|tell|indicate|better|best|worse|improve|compare|good|bad|change)\b", question, re.I)
    if plain_value and named and len(moments) == 1:
        # A named snapshot takes precedence over a similarly named whole-repetition peak.
        moment = next(iter(moments))
        snapshots = [choice for choice in named if choice["phase"] == moment and choice["reduction"] is None]
        if snapshots and re.search(r"\bat\b", words) and selection.get("route") in {"lookup", "interpret", "concept"}:
            choice = snapshots[0]
            selection.update(route="lookup", measurement=choice["measurement"], window=moment, statistic="value")
            selection.setdefault("repetitions", [])
    elif plain_value and named and not moments and selection.get("route") in {"interpret", "concept"}:
        if len(messages) <= 1:  # follow-ups can refer to a moment in the previous turn
            choice = named[0]
            selection.update(route="lookup", measurement=choice["measurement"], window=choice["phase"] or "overall",
                             statistic=choice["reduction"] or "value", repetitions=[])
    if selection.get("route") in {"interpret", "concept"}:
        return selection["route"], None
    side_only = re.search(r"\bleft\b.{0,40}\bright\b|\bright\b.{0,40}\bleft\b", str(selection.get("clarification")), re.I)
    if selection.get("route") == "clarify" and side_only and selection.get("measurement") and selection.get("window"):
        selection["route"] = "lookup"  # the lookup returns both sides itself
    single = {(choice["phase"], choice["reduction"]) for choice in choices if choice["measurement"] == selection.get("measurement")} == {(None, None)}
    if selection.get("route") == "clarify" and single and selection.get("measurement") in {choice["measurement"] for choice in named}:
        selection["route"] = "lookup"  # the named measurement has one value per repetition: no moment to choose
    if selection.get("route") == "clarify" and not selection.get("measurement"):
        return "other", None  # clarify is for a measurement with several moments; without one, answer generally
    if selection.get("route") == "clarify":
        clarification = selection.get("clarification")
        if not isinstance(clarification, str) or not clarification.strip():
            clarification = "Which measurement or part of the movement do you mean?"
        return "clarify", re.sub(r"\bcatalog\b", "report", clarification)  # the user knows the report, not the catalog
    if selection.get("route") != "lookup":
        return "other", None
    labels = {label for choice in choices for label in choice["repetitions"]}
    if sum(bool(re.search(rf"\b{re.escape(label)}\b", question, re.I)) for label in labels) > 1 and not names_measurement(question, report):
        return "interpret", None  # "compare Jump 1 and Jump 2" compares every measurement, not one
    if len(moments) > 1:
        return "interpret", None  # "was my descent faster than my ascent": one lookup reads one moment
    if re.search(r"\b(?:best|better|worse|worst|good|bad)\b", question, re.I) and not names_measurement(question, report):
        return "interpret", None  # "which jump was best" needs a criterion, not one measurement
    earlier = " ".join(message["content"] for message in messages[-5:-1] if message["role"] == "user")
    return look_up(report, choices, selection, question, earlier)


def look_up(report: dict, choices: list[dict], selection: dict, question: str, earlier: str = "") -> tuple[str, str]:
    """Match the model's lookup choice to exactly one saved measurement, or both sides of one, and read its values.
    `earlier` is the user's previous messages, which can name the moment a follow-up refers to."""
    repetitions = selection.get("repetitions")
    if not isinstance(repetitions, list) or not all(isinstance(label, str) for label in repetitions):
        return UNAVAILABLE
    measurement = selection.get("measurement")
    window = selection.get("window")
    statistic = selection.get("statistic")
    movement_types = {movement["type"] for movement in report["movements"]}
    metadata = report["definitions"]

    # A measurement recorded at several moments needs the question to name one of them.
    selected = next((choice for choice in choices if choice["measurement"] == measurement), None)
    if selected:
        name = re.sub(r"^(?:left|right)\s+", "", selected["label"].lower())
        moments = {}  # (phase, statistic) -> how the question can name it, and how to offer it
        for choice in choices:
            if re.sub(r"^(?:left|right)\s+", "", choice["label"].lower()) != name:
                continue
            offer = re.sub(r"^,\s*", "", choice["title"][len(choice["label"]):].strip())
            if choice["phase"]:
                definitions = [metadata[group].get(kind, {}).get(choice["phase"], {}) for group in ("movement_phases", "movement_intervals") for kind in movement_types]
                names = {choice["phase"].replace("_", " "), *(definition["display_name"].lower() for definition in definitions if definition)}
            else:
                names = {word for word in re.findall(r"[a-z]+", offer.lower()) if word not in {"at", "its", "peak", "during", "the"}}
            moments[choice["phase"], choice["reduction"]] = (names, offer)
        named = any(re.search(rf"\b{re.escape(word)}\b", f"{earlier} {question}", re.I) for names, _ in moments.values() for word in names)
        if len(moments) > 1 and not named:
            listed = lambda items: ", ".join(items[:-1]) + f" or {items[-1]}" if len(items) > 1 else items[0]  # noqa: E731
            events = [re.sub(r"^(?:at|of)\s+", "", offer) for (phase, statistic), (_, offer) in moments.items() if phase and not statistic]
            intervals = list(dict.fromkeys(offer.split(" during ", 1)[1] for (phase, statistic), (_, offer) in moments.items() if statistic))
            offers = [offer or "over the whole repetition" for (phase, _), (_, offer) in moments.items() if not phase]
            offers += [f"at {listed(events)}"] if events else []
            offers += [f"its lowest or highest during {listed(intervals)}"] if intervals else []
            return "clarify", f"Which moment do you mean for {name}: {'; '.join(offers)}?"
    # An interval stores only its lowest and highest values; take the direction from the selection or the question.
    statistics = {choice["reduction"] for choice in choices if choice["measurement"] == measurement and (choice["phase"] or "overall") == window}
    # One value per repetition has no lowest or highest of its own: "highest" then compares repetitions.
    if statistic in {"minimum", "maximum"} and statistics == {None}:
        statistic = "value"
    if statistic == "value" and statistics == {"minimum", "maximum"}:
        lower = selection.get("comparison") == "lower" or re.search(LOWER_WORDS, question, re.I)
        higher = selection.get("comparison") == "higher" or re.search(HIGHER_WORDS, question, re.I)
        if bool(lower) == bool(higher):
            return "clarify", f"Do you mean the lowest or the highest value during the {window.replace('_', ' ')}?"
        statistic = "minimum" if lower else "maximum"
    if isinstance(measurement, str) and statistic in {"minimum", "maximum"}:
        # Preserve an interval the user named using the report's own labels.
        definitions = metadata["movement_intervals"]
        interval_names = {name for kind in movement_types for name in definitions.get(kind, {})}
        explicit_windows = [
            name for name in interval_names
            if re.search(rf"\b{re.escape(name.replace('_', ' '))}\b", question, re.I)
        ]
        if len(explicit_windows) == 1:
            window = explicit_windows[0]
    matches = [
        choice for choice in choices
        if choice["measurement"] == measurement
        and (choice["phase"] or "overall") == window
        and (choice["reduction"] or "value") == statistic
    ]
    if not matches:
        return UNAVAILABLE
    scope = matches[0]["scope"]
    if scope and window == "overall":
        # Use the matching scope when the question names a start event.
        definitions = metadata["movement_phases"]
        events = {name for kind in movement_types for name in definitions.get(kind, {})}
        starts = [name for name in events if re.search(rf"\bafter\s+{re.escape(name.replace('_', ' '))}\b", question, re.I)]
        if len(starts) == 1:
            matches = [
                choice for choice in choices
                if choice["scope"] and choice["scope"]["quantity"] == scope["quantity"]
                and choice["scope"]["start"] == starts[0]
            ]

    labels = dict.fromkeys(label for choice in choices for label in choice["repetitions"])
    named = [label for label in labels if re.search(rf"\b{re.escape(label)}\b", question, re.I)]
    repetitions = named or [label for label in repetitions if label in labels]  # the model sometimes lists measurement names
    if repetitions:
        matches = [choice for choice in matches if set(repetitions) <= set(choice["repetitions"])]
    if len(matches) != 1:
        return UNAVAILABLE

    # A side-neutral question gets both sides of the same saved measurement.
    primary = matches[0]
    selected_choices = [primary]
    side, _, name = primary["title"].casefold().partition(" ")
    if side in {"left", "right"}:
        sides = set(re.findall(r"\b(left|right)\b", re.sub(r"\bright\s+(?:at|after|before|when)\b", "", question.casefold())))  # "right at landing" means exactly
        titles = {f"{requested_side} {name}" for requested_side in sides or {"left", "right"}}
        selected_choices = [
            choice for choice in choices
            if choice["title"].casefold() in titles and choice["phase"] == primary["phase"]
            and choice["reduction"] == primary["reduction"]
            and set(choice["repetitions"]) & set(primary["repetitions"])
        ]
        if not selected_choices:
            return UNAVAILABLE
    elif re.search(r"\bleft\b", primary["definition"], re.I) and re.search(r"\bright\b", primary["definition"], re.I):
        # A measurement that compares the sides comes with the side values it is computed from.
        group = primary["measurement"].rpartition(".")[0]
        selected_choices += [
            choice for choice in choices
            if group and choice["measurement"].rpartition(".")[0] == group and choice is not primary
            and choice["title"].split(" ")[0] in {"Left", "Right"}
            and choice["phase"] == primary["phase"] and choice["reduction"] == primary["reduction"]
        ]
    answers = []
    notes = {}
    for choice in selected_choices:
        try:
            result = get_coaching_fact(
                report, choice["measurement"], repetitions or choice["repetitions"], choice["phase"],
                choice["reduction"], prefer_lower=selection.get("comparison") == "lower",
            )
        except ValueError:
            return UNAVAILABLE
        answers.append(f"{result['answer']} Meaning: {result['definition']}")
        if result["comparison_note"]:
            notes[result["comparison_note"]] = None
    return "lookup", "\n\n".join([*answers, *notes])
