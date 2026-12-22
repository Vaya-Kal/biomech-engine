"""Checks on follow-up chat answers: video values against the report, research sentences against their pages."""

import re
from itertools import combinations
from math import isfinite

from agent.coaching.report_facts import DISPLAY_UNITS, measurement_context, measurement_rows
from agent.research.verification import page_chunks, supported


NUMBER = r"\d+(?:\.\d+)?"
UNIT = r"(?:centimet(?:er|re)s?|met(?:er|re)s?|seconds?|degrees?|cm|mm|ms|m|s|°|%)"
CITATION_MARKER = re.compile(r"\[([\w-]+), PDF p\. (\d+)\]")  # [source_id, PDF p. N]
# Citation markers written slightly differently, such as (id, p. 4) or [id, page 4].
CITATION_VARIANT = re.compile(r"[\[(]\s*([0-9][\w-]*?)\s*,\s*(?:PDF\s*)?(?:pp?|pages?)\.?\s*(\d+)\s*[\])]", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\bp\.)(?<!\bpp\.)(?<!\bvs\.)(?<!\bal\.)(?<!\be\.g\.)(?<!\bi\.e\.)\s+(?=[\"'(]?[A-Z0-9])")
COMPARED = re.compile(r"\b(?:than|to|with|versus|vs\.?|from|and)\s*$")
# A number introduced as a gap, or followed by a comparative, is a difference, not a repetition's value.
DIFFERENCE_BEFORE = re.compile(r"\b(?:range|difference|differences|gap|change|variation|spread|decrease|increase|drop)\b[^.;]*$", re.I)
DIFFERENCE_AFTER = re.compile(rf"\s*{UNIT}?\s+(?:higher|lower|longer|shorter|more|less|greater|smaller|larger|bigger|faster|slower|above|below)\b", re.I)
# Words a sentence uses when it draws a conclusion rather than stating a value.
INFERENCE = re.compile(
    r"\b(?:indicat\w*|suggest\w*|reflect\w*|impl(?:y|ies|ied)|mean(?:s|ing)?|because|due to|result\w* in|"
    r"lead\w* to|contribut\w*|demonstrat\w*|show(?:s|ing)? (?:that|better|more|less|greater)|sign of|evidence of|"
    r"(?:may|might|could|can|will|would) (?:increase|reduce|decrease|lower|raise|improve|cause|lead|help|prevent|"
    r"affect|limit|hurt|harm|strain)|"
    r"(?:in order )?to (?:generate|produce|create|enhance|increase|improve|boost|maximi[sz]e|optimi[sz]e|gain|add|reduce|lower|prevent|minimi[sz]e|maintain|support|allow|enable|help|protect|stabili[sz]e|avoid))\b",
    re.I,
)
# Judgments and quantities the report does not measure, which also need support: "within typical ranges",
# "more power", "efficient".
JUDGMENT = re.compile(
    r"\b(?:typical\w*|normal|expected|optimal\w*|ideal\w*|healthy|adequate\w*|sufficient\w*|appropriate\w*|"
    r"efficien\w*|effective\w*|explosive\w*|power(?:ful)?|forces?|momentum|energy|risk|reliabl\w*|accura\w*|"
    r"benchmark\w*|thresholds?)\b",
    re.I,
)
# Retrieved pages, besides cited ones, that a sentence is checked against.
PAGES_TRIED = 4
# A sentence reporting what research or studies say needs a page that supports it.
RESEARCH_WORDS = re.compile(r"\b(?:research|studies|study|literature|evidence|guidelines?|experts?|meta-analys[ie]s|reviews?)\b", re.I)
# Saying what the report cannot show is not a conclusion that needs support.
LIMITATION = re.compile(
    r"\b(?:not|n[’']t|cannot|no|without)\b[^.]*\b(?:indicat\w*|show\w*|determin\w*|provide\w*|establish\w*|tell|"
    r"measure\w*|conclu\w*|define\w*|threshold\w*|criteri\w*)", re.I,
)
# An opening purpose clause such as "To improve your jump," frames advice rather than drawing a conclusion.
LEADING_PURPOSE = re.compile(r"^(?:in order )?to\s+[^,.;]{3,60},\s*", re.I)
VIDEO = re.compile(r"\b(?:this video|the video|the report|your|you)\b", re.I)
COACHING_TOLERANCE = re.compile(r"\b(?:provisional )?coaching tolerances?\b", re.I)
CORRECTIVE_CUE = re.compile(r"\b(?:address|correct|fix|reduce|minimi[sz]e|improve|work on|target|balance)\b", re.I)
SIDE_DIFFERENCE = re.compile(
    r"\b(?:asymmetr\w*|symmetr\w*|imbalance|side.to.side|left.right|between (?:the )?(?:legs|sides|limbs)|"
    r"knee lift (?:differences?|gaps?))\b", re.I,
)


def small_side_correction(claim: str, side_gaps: dict[str, dict[str, bool]]) -> bool:
    """Check corrective advice against the estimated gaps for its measurement and phase."""
    if not CORRECTIVE_CUE.search(claim) or not SIDE_DIFFERENCE.search(claim) or re.search(
        r"\b(?:not|no need to|avoid)\b", claim, re.I,
    ):
        return False
    claim = claim.lower()
    measurements = {}
    for title, gaps in side_gaps.items():
        name, _, phase = title.lower().partition(" at ")
        if re.search(rf"\b{re.escape(name)}\b", claim):
            measurements.setdefault(name, []).append((phase.removeprefix("its peak during "), gaps))
    for pairs in measurements.values():
        scoped = [gaps for phase, gaps in pairs if phase and re.search(rf"\b{re.escape(phase)}\b", claim)]
        candidates = scoped or [gaps for _, gaps in pairs]
        mentioned = [small for gaps in candidates for label, small in gaps.items()
                     if re.search(rf"\b{re.escape(label.lower())}\b", claim)]
        relevant = mentioned or [small for gaps in candidates for small in gaps.values()]
        if relevant and all(relevant):
            return True
    return False


def focused(pieces: list[str], claim: str, count: int) -> str:
    """The pieces of a document that share the most words with the claim, in document order; checking these
    instead of the whole document keeps MiniCheck fast."""
    words = {word for word in re.findall(r"[a-z0-9]+", claim.lower()) if len(word) > 3 or word.isdigit()}
    scores = [len(words & set(re.findall(r"[a-z0-9]+", piece.lower()))) for piece in pieces]
    best = sorted(sorted(range(len(pieces)), key=lambda index: -scores[index])[:count])
    return "\n".join(pieces[index] for index in best)


def report_values(report: dict) -> dict[str, dict[float, set[tuple[str | None, str]]]]:
    """Every displayed value in the report, by repetition label, with the (phase, measurement name) pairs it was
    recorded for; the phase is None for a value that covers the whole repetition."""
    context = measurement_context(report)
    definitions = context["definitions"]
    groups = {}
    for movement in context["movements"]:
        groups.setdefault(movement["type"], []).append(movement)
    values = {movement["label"]: {} for movement in context["movements"]}
    for kind, movements in groups.items():
        # A phase can be written as its key or its display name; a phase without a definition only as its key.
        phase_names = {}
        for phase, definition in {**definitions["movement_phases"].get(kind, {}), **definitions["movement_intervals"].get(kind, {})}.items():
            phase_names[phase] = {phase.replace("_", " "), definition["display_name"].lower().replace("-", " ")}
        rows = measurement_rows(definitions, movements, all_events=True, frames=report["frames"])
        for _, phase, _, _, definition, row in rows:
            scale, _, decimals = DISPLAY_UNITS[definition["unit"]]
            name = definition["display_name"].lower()
            for movement, value in zip(movements, row):
                if isinstance(value, (int, float)) and isfinite(value):
                    recorded = values[movement["label"]].setdefault(round(value * scale, decimals), set())
                    written = phase_names.get(phase, {phase.replace("_", " ")}) if phase else {None}
                    recorded.update((phase_name, name) for phase_name in written)
    if not context["movements"]:
        # A general report has no repetitions: its whole-recording lowest and highest values count as one.
        recording = values.setdefault("the whole recording", {})
        for key, summary in report["summary"].items():
            definition = report["definitions"]["measurements"].get(key)
            if not definition or summary["unit"] not in DISPLAY_UNITS:
                continue
            scale, _, decimals = DISPLAY_UNITS[summary["unit"]]
            for value in (summary.get("minimum"), summary.get("maximum")):
                if isinstance(value, (int, float)) and isfinite(value):
                    recording.setdefault(round(value * scale, decimals), set()).add((None, definition["display_name"].lower()))
    return values


def split_sentences(paragraph: str) -> list[str]:
    """Split prose into sentences, keeping a citation written after a full stop with its sentence."""
    # A citation written after the full stop moves before it.
    paragraph = re.sub(r"([.!?])((?:\s*\[[\w-]+, PDF p\. \d+\])+)", r"\2\1", paragraph.strip())
    return [part for part in SENTENCE_END.split(paragraph) if part.strip()]


def normalize_citations(text: str, pages: dict) -> str:
    """Write every citation in the standard form and drop citations of pages that were not retrieved."""
    text = re.sub(r"\]\([^)]*\)", "]", text)

    def standard(match: re.Match) -> str:
        source, page = match[1], int(match[2])
        return f"[{source}, PDF p. {page}]" if (source, page) in pages else ""

    text = CITATION_MARKER.sub(standard, CITATION_VARIANT.sub(standard, text))

    def paper_only(match: re.Match) -> str:  # "[source]" without a page: its page if only one was retrieved
        found = [page for source, page in pages if source == match[1]]
        return f" [{match[1]}, PDF p. {found[0]}]" if len(found) == 1 else ""

    sources = "|".join(re.escape(source) for source in dict.fromkeys(source for source, _ in pages))
    if sources:
        text = re.sub(rf"\s*\[({sources})\]", paper_only, text)
    text = re.sub(r"\s*\(\s*(?:e\.g\.|i\.e\.|see)?[\s,;]*\)", "", text)  # brackets left empty by a removed citation
    # Placeholders or other bracketed references that are not a retrieved page.
    text = re.sub(r"\s*\[(?![\w-]+, PDF p\. \d+\])[^\]\n]*\b(?:PDF|source_id|p\.|pp\.|N)\b[^\]\n]*\]", "", text)
    return re.sub(r"[ \t]+([.,;!?])(?!\d)", r"\1", text)  # the space a removed citation left before punctuation


def owners(values: dict, number: float) -> list[str]:
    """The repetitions the report records this value for."""
    return [label for label, recorded in values.items() if any(abs(number - value) < 0.006 for value in recorded)]


def recorded_as(values: dict, number: float) -> set[tuple[str | None, str]]:
    """The (phase, measurement) pairs the report records this value for."""
    return {pair for recorded in values.values() for value, pairs in recorded.items() if abs(number - value) < 0.006 for pair in pairs}


def phase_errors(text: str, values: dict, label_pattern: str) -> list[str]:
    """A value with a phase right after it ("<value> at <phase>"), or the nearest phase before it in its clause
    ("during <phase> ... <value>"), must be recorded at that phase."""
    names = sorted({phase for recorded in values.values() for pairs in recorded.values() for phase, _ in pairs if phase}, key=len, reverse=True)
    if not names:
        return []
    alternatives = "|".join(re.escape(name).replace(r"\ ", r"[\s-]+") for name in names)
    phase_pattern = rf"\b(?:at|during|in|on)\s+(?:the\s+)?({alternatives})\b"
    numbers = [match for match in re.finditer(NUMBER, text) if not re.search(rf"(?:{label_pattern.lower()})$", text[:match.end()])]
    errors = []
    for index, number in enumerate(numbers):
        recorded = {phase for phase, _ in recorded_as(values, float(number.group()))}
        if not recorded or None in recorded:  # not a report value, or a whole-repetition value: phase unknown
            continue
        after = re.match(rf"\s*{UNIT}?\s*{phase_pattern}", text[number.end():])
        start = max(numbers[index - 1].end() if index else 0, text.rfind(";", 0, number.start()) + 1)
        before = list(re.finditer(phase_pattern, text[start:number.start()]))
        named = after or (before[-1] if before else None)
        if named and re.sub(r"[\s-]+", " ", named[1]) not in recorded:
            errors.append(f"{number.group()} is not a value at {named[1]} in the report.")
    return errors


def measurement_errors(text: str, values: dict) -> list[str]:
    """A value next to a measurement name ("<value> <measurement>", "<measurement> [at <phase>] was <value>") must be
    recorded for that measurement, unless the name follows a comparison word and so names what is compared."""
    measurements = sorted({name for recorded in values.values() for pairs in recorded.values() for _, name in pairs}, key=len, reverse=True)
    name_pattern = "|".join(re.escape(name).replace(r"\ ", r"[\s-]+") for name in measurements)
    comparison = re.compile(r"\b(?:gap|difference|differences|between|asymmetry|vs\.?|versus|compared)\b[^.;]{0,25}$")
    named_values = [
        (match[2], match[1], match.start(2)) for match in re.finditer(rf"({NUMBER})\s*{UNIT}?\s+(?:of\s+)?(?:the\s+)?({name_pattern})\b", text)
    ] + [
        (match[1], match[2], match.start(1)) for match in re.finditer(
            rf"\b({name_pattern})\b(?:\s+(?:at|during|in)\s+(?:the\s+)?[a-z-]+(?:\s+(?:phase|window))?)?\s*"
            rf"(?:\(|:|,|=|\s(?:was|is|of|measured|reached|at))\s*(?:about\s+|around\s+)?({NUMBER})", text)
    ]
    errors = []
    for name, number, start in named_values:
        found = {recorded_name for _, recorded_name in recorded_as(values, float(number))}
        written = {re.sub(r"[\s-]+", " ", recorded_name) for recorded_name in found}  # hyphens and spaces count as the same
        if found and re.sub(r"[\s-]+", " ", name) not in written and not comparison.search(text[:start]):
            errors.append(f"{number} is not a {name} value in the report; it is {' or '.join(sorted(found))}.")
    return errors


def every_repetition_errors(sentence: str, values: dict, labels: list[str]) -> list[str]:
    """A value given to every repetition ("<value> in both/each/all <repetitions>", "all <repetitions> reached
    <value>") must be recorded for every repetition."""
    nouns = "|".join(dict.fromkeys([*(re.escape(re.sub(r"\s*\d+$", "", label).lower()) for label in labels), "repetition", "rep"]))
    every = rf"(?:both|each|all|every)\s+(?:of\s+the\s+)?(?:{nouns})(?:e?s)?\b"
    claims = [match[1] for match in re.finditer(rf"({NUMBER})\s*{UNIT}?\s+(?:in|for|across)\s+{every}", sentence, re.I)]
    for match in re.finditer(rf"\b{every}((?:[^;.]|\.(?=\d)){{0,60}})", sentence, re.I):  # to the clause end, keeping decimals
        found = re.findall(rf"\b(?:measured|was|were|reached|peaked at|at|of)\s+({NUMBER})", match[1])
        if len(re.findall(NUMBER, match[1])) == 1 and found:
            claims.append(found[0])
    errors = []
    for number in dict.fromkeys(claims):
        found = owners(values, float(number))
        if found and len(found) < len(labels):
            errors.append(f"{number} is not a value of every repetition in the report; it belongs to {' and '.join(found)}.")
    return errors


def repetition_errors(sentence: str, values: dict, label_pattern: str) -> list[str]:
    """Values given to a named repetition that the report records only for another repetition, and comparisons
    whose wording contradicts their own numbers."""
    mentions = list(re.finditer(label_pattern, sentence))
    if not mentions:
        return []

    def check(label: str, number: str) -> str | None:
        found = owners(values, float(number))
        if found and label not in found:
            return f"{number} is not a value of {label} in the report; it belongs to {' and '.join(found)}."
        return None

    errors = []
    # "<repetition> had a higher <measurement> (<value> vs. <value>)": the first value belongs to the subject.
    for pair in re.finditer(rf"({NUMBER})[^\d;()]{{0,15}}?\b(?:vs\.?|versus)\s*({NUMBER})", sentence):
        subjects = [
            mention for mention in mentions
            if mention.end() <= pair.start() and not COMPARED.search(sentence[:mention.start()])
        ]
        if subjects:
            errors.append(check(subjects[-1].group(), pair[1]))
        # "higher <measurement> (<smaller> vs. <larger>)" contradicts its own numbers.
        clause = re.split(r"[,;]|\band\b|\bwhile\b", sentence[:pair.start()])[-1]
        words = re.findall(r"\b(higher|greater|more|larger|longer|bigger|lower|less|smaller|shorter|fewer)\b", clause, re.I)
        first, second = float(pair[1]), float(pair[2])
        if words and first != second:
            says_higher = words[-1].lower() in {"higher", "greater", "more", "larger", "longer", "bigger"}
            if says_higher != (first > second):
                errors.append(f"'{words[-1]}' does not match {pair[1]} vs. {pair[2]}.")
    # "<repetition> (<value>)", "<repetition> measured <value>", "<repetition>: <value>".
    for mention in mentions:
        direct = re.match(
            rf"\s*(?:\(|:|,)?\s*(?:measured|had|reached|showed|was|at|of|with)?\s*({NUMBER})(?![^;()]{{0,15}}?\b(?:vs\.?|versus)\s*\d)",
            sentence[mention.end():],
        )
        # In "10.5° in Jump 1, 8.1° in Jump 2" the label already has its value, so 8.1 belongs to the next label.
        owned = re.search(rf"{NUMBER}\s*{UNIT}?\s+(?:for|in|on|during)\s+$", sentence[:mention.start()])
        if direct and DIFFERENCE_AFTER.match(sentence[mention.end() + direct.end():]):
            direct = None
        if direct and not owned and not COMPARED.search(sentence[:mention.start()]):
            errors.append(check(mention.group(), direct[1]))
    # "In <repetition> and <repetition>, <measurement> measured <value>": the value belongs to every named repetition.
    for group in re.finditer(rf"(?:{label_pattern})(?:\s*(?:,|and|,\s*and)\s*(?:{label_pattern}))*", sentence):
        if COMPARED.search(sentence[:group.start()]):
            continue
        clause = re.split(rf"(?<!\d)\.(?!\d)|;|\bvs\.?|\bversus\b|\bwhile\b|\bwhereas\b|\bbut\b|(?:{label_pattern})", sentence[group.end():])[0]
        value = re.search(rf"\b(?:measured|was|were|reached|of|at)\s+(?:about\s+|around\s+)?({NUMBER})", clause[:90])
        if value and (DIFFERENCE_BEFORE.search(clause[:value.start(1)]) or DIFFERENCE_AFTER.match(clause[value.end():])):
            continue
        if value and re.fullmatch(rf"\s*{UNIT}?\s+(?:for|in|on|during)\s*", clause[value.end():]):
            continue  # "... at 7.2° for Jump 1": the value names its own repetition
        if value and not re.search(NUMBER, clause[:value.start(1)]):
            for label in re.findall(label_pattern, group.group()):
                errors.append(check(label, value[1]))
    # "<value> for <repetition>", "<value> in <repetition>".
    for match in re.finditer(rf"({NUMBER})\s*{UNIT}?\s+(?:for|in|on|during)\s+({label_pattern})", sentence):
        errors.append(check(match[2], match[1]))
    return errors


def comparison_errors(sentence: str, label_pattern: str) -> list[str]:
    """Comparisons whose wording contradicts their own numbers: "<a> (<v1>) was higher than <b> (<v2>)" and
    "higher <measurement> (<v1>) compared to <b> (<v2>)"."""
    sentence = re.sub(label_pattern, lambda label: re.sub(r"\d", "#", label[0]), sentence)  # "Jump 1" is not a value
    higher = r"higher|greater|more|larger|longer|bigger"
    comparative = rf"{higher}|lower|less|smaller|shorter|fewer"
    pairs = [
        # A number right before the word is a difference ("6.6° lower than"), not the first value.
        (match[3], match[1], match[4]) for match in re.finditer(
            rf"({NUMBER})\s*{UNIT}?\)?([^\d;]{{0,40}}?)\b({comparative})\s+than\b[^\d;]{{0,40}}?({NUMBER})", sentence, re.I,
        ) if match[2].strip(" )")
    ] + [
        (match[1], match[2], match[3]) for match in re.finditer(
            rf"\b({comparative})\b[^\d;]{{0,60}}?({NUMBER})\s*{UNIT}?\)?[^\d;]{{0,30}}?\bcompared (?:to|with)\b[^\d;]{{0,40}}?({NUMBER})",
            sentence, re.I,
        )
    ]
    return [
        f"'{word}' does not match {first} vs. {second}." for word, first, second in pairs
        if float(first) != float(second) and bool(re.fullmatch(higher, word, re.I)) != (float(first) > float(second))
    ]


def side_errors(sentence: str, values: dict, label_pattern: str) -> list[str]:
    """A value written right after "left" or "right" must not be recorded only for the other side's measurements."""
    sentence = re.sub(label_pattern, lambda label: re.sub(r"\d", "#", label[0]), sentence)  # "Jump 1" is not a value
    errors = []
    for match in re.finditer(rf"\b(left|right)\b(?![-\s]+(?:and|or|to|vs\.?)\b|-)[^.;\d]{{0,40}}?({NUMBER})", sentence, re.I):
        if re.search(r"\b(?:left|right)[-\s]+(?:and|or|to|vs\.?)\s+$", sentence[:match.start()], re.I):
            continue  # "left and right ... 15.5° and 19.0°" gives the values in order
        if re.search(rf"{NUMBER}\s*{UNIT}?\s+(?:for|on|of|in)\s+(?:the\s+|your\s+)?$", sentence[:match.start()], re.I):
            continue  # "29.4° for the left knee and 29.2° ..." already gave this side its value
        comparison = re.match(rf"\s*{UNIT}?\s*(?:vs\.?|versus)(?!\w)\s*({NUMBER})?", sentence[match.end():], re.I)
        explicit_side = sentence[match.end(1):match.start(2)].rstrip().endswith(":")
        if comparison and not explicit_side:
            continue  # "higher than the left (24.5 vs. 23.3)": the first value is the subject's
        # An explicit side label applies to both values in a comparison between repetitions.
        for number in filter(None, (match[2], comparison[1] if comparison else None)):
            names = {name for _, name in recorded_as(values, float(number))}
            sides = {re.match(r"(left|right) ", name)[1] if re.match(r"(left|right) ", name) else None for name in names}
            if sides and None not in sides and match[1].lower() not in sides:
                errors.append(f"{number} is a {' or '.join(sorted(names))} value, not a {match[1].lower()} one.")
    # A value or range written right before the side: "15.5°–19.0° left".
    for match in re.finditer(rf"({NUMBER})\s*{UNIT}?(?:\s*(?:–|-|to)\s*({NUMBER})\s*{UNIT}?)?\s+(left|right)\b", sentence, re.I):
        for number in filter(None, (match[1], match[2])):
            names = {name for _, name in recorded_as(values, float(number))}
            sides = {re.match(r"(left|right) ", name)[1] if re.match(r"(left|right) ", name) else None for name in names}
            if sides and None not in sides and match[3].lower() not in sides:
                errors.append(f"{number} is a {' or '.join(sorted(names))} value, not a {match[3].lower()} one.")
    return errors


def value_errors(sentence: str, values: dict[str, dict[float, set[tuple[str | None, str]]]]) -> list[str]:
    """Values the sentence gives to a repetition, a phase, a measurement, or every repetition, that the report
    records only for another repetition, phase or measurement."""
    sentence = re.sub(r"\*\*|__", "", sentence)  # bold markers break "(<value> vs. <value>)"
    labels = sorted(values, key=len, reverse=True)
    if not labels:
        return []
    label_pattern = "|".join(re.escape(label) for label in labels)
    text = sentence.lower()
    errors = [
        *phase_errors(text, values, label_pattern), *measurement_errors(text, values),
        *every_repetition_errors(sentence, values, labels), *repetition_errors(sentence, values, label_pattern),
        *comparison_errors(sentence, label_pattern), *side_errors(sentence, values, label_pattern),
    ]
    return list(dict.fromkeys(error for error in errors if error))


def allowed_numbers(values: dict, evidence: str) -> dict[int, set[float]]:
    """Numbers an answer may give, by decimal places: report values and numbers in the evidence, also converted
    from m to cm and from s to ms, and differences and averages of one measurement across repetitions or sides."""
    measurements = {}  # values of one measurement at one phase, both sides together
    for by_value in values.values():
        for value, pairs in by_value.items():
            for phase, name in pairs:
                measurements.setdefault((phase, re.sub(r"\b(?:left|right)\s+", "", name)), set()).add(value)
    stated = {value for by_value in values.values() for value in by_value} | {float(number) for number in re.findall(NUMBER, evidence)}
    candidates = {number * scale for number in stated for scale in (1, 100, 1000)}
    for group in measurements.values():
        candidates.add(sum(group) / len(group))
        candidates |= {result for a, b in combinations(group, 2) for result in (abs(a - b), (a + b) / 2)}
    # Both roundings of a half: an average of 106.29 and 113.66 may be written 109.97 or 109.98.
    return {decimals: {round(number + nudge, decimals) for number in candidates for nudge in (-1e-9, 1e-9)} for decimals in range(4)}


def unknown_numbers(sentence: str, allowed: dict[int, set[float]]) -> list[str]:
    """Measured values (a number with a unit other than %) that are neither in the report nor derived from it."""
    errors = []
    for match in re.finditer(rf"(?<![\w.])({NUMBER})\s*(?:cm|mm|ms|m|s|°|degrees?)(?!\w)", sentence):
        decimals = len(match[1].partition(".")[2])
        if decimals < 4 and float(match[1]) not in allowed[decimals]:
            errors.append(f"{match[1]} is not a value in the report.")
    return errors


def without_citations(sentence: str) -> str:
    return re.sub(r"\s+([.,;!?])", r"\1", CITATION_MARKER.sub("", sentence)).strip()


def about_video(sentence: str, labels: list[str]) -> bool:
    return bool(VIDEO.search(sentence)) or any(label in sentence for label in labels)


def answer_issues(
    paragraphs: list[str], values: dict[str, list[float]], pages: dict, report_evidence: str, *, research_route: bool,
    guidance: str = "", side_gaps: dict[str, dict[str, bool]] | None = None,
) -> tuple[list[list[str]], dict[tuple[int, int], str]]:
    """Check each sentence and return the sentences, with citations corrected where possible, and their issues.

    A cited sentence must be supported by a cited page; a supporting page found among the other retrieved pages
    replaces a wrong citation. On a research route, an uncited general sentence must be supported by a page and
    gets its citation. A sentence about the video that draws a conclusion or makes a judgment must be supported by
    the report or a page, and its measured values must come from the report; off a research route, every uncited
    sentence counts as being about the video.
    """
    labels = list(values)
    allowed = allowed_numbers(values, report_evidence + "\n" + guidance) if values else None
    page_texts = {key: page_chunks(page) or [page["text"][:2400]] for key, page in pages.items()}
    report_lines = [line for line in (report_evidence + "\n" + guidance).splitlines() if line.strip()]
    page_numbers = {number.replace(",", "") for page in pages.values() for number in re.findall(r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?", page["text"])} if pages else None
    sentences = [split_sentences(paragraph) for paragraph in paragraphs]
    issues = {}
    pending = []
    for p, paragraph in enumerate(sentences):
        for s, sentence in enumerate(paragraph):
            cited = [(source, int(page)) for source, page in CITATION_MARKER.findall(sentence)]
            claim = without_citations(sentence)
            video = about_video(claim, labels)
            policy = bool(guidance and COACHING_TOLERANCE.search(claim))
            errors = value_errors(sentence, values)
            if not errors and allowed and (not cited or policy) and (video or not research_route or policy):
                errors = unknown_numbers(claim, allowed)
            if side_gaps and small_side_correction(claim, side_gaps):
                errors.append("The measured side-to-side differences are within the coaching tolerance and do not warrant a corrective cue.")
            # The reply talks to the user, not about the user, the earlier reply or its checks.
            if re.search(r"\bthe user(?:'s|’s)?\b|\b(?:previous|earlier) (?:reply|answer|response)\b", claim, re.I):
                errors.append("Speak to the user directly and do not describe the reply itself.")
            # A figure in a research sentence must appear on a retrieved page ("1,008" matches "1008"); the model
            # often misreads table values.
            if not policy and (cited or not video) and page_numbers is not None:
                errors += [
                    f"{number} is not on any research page." for number in dict.fromkeys(re.findall(r"(?<![\w.,])(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![\d,]*\d)", claim))
                    if number.replace(",", "") not in page_numbers and not owners(values, float(number.replace(",", "")))
                ]
            # "(Smith et al., 2013)" names a paper from memory, not a retrieved page.
            if re.search(r"\bet al\b|\([A-Z][\w-]+(?: (?:and|&) [A-Z][\w-]+)?,? (?:19|20)\d\d[a-z]?\)", claim):
                errors.append("Cite research only with the page markers from the search results, never by author and year.")
            # Report keys and tool names ("pelvis_distance_m") mean nothing to the user.
            errors += [f"Use a plain name instead of {name}." for name in dict.fromkeys(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", claim))]
            if errors:
                issues[p, s] = " ".join(errors)
                continue
            # A general sentence with a figure the report does not have ("start with 30–40 cm boxes") is a research claim too.
            new_figure = any(not owners(values, float(number)) for number in re.findall(rf"(?<![\w.]){NUMBER}", claim))
            if policy:
                pending.append((p, s, claim, None))
            elif cited or (pages and not video and (research_route or RESEARCH_WORDS.search(claim) or new_figure)):
                pending.append((p, s, claim, cited))
            elif (video or not research_route) and (INFERENCE.search(body := LEADING_PURPOSE.sub("", claim)) or JUDGMENT.search(body)) and not LIMITATION.search(claim):
                pending.append((p, s, claim, None))

    # Other candidate pages: those the answer cites anywhere, then the best few retrieved pages.
    cited_anywhere = [key for _, _, _, cited in pending for key in cited or [] if key in page_texts]
    pool = list(dict.fromkeys([*cited_anywhere, *list(page_texts)[:PAGES_TRIED]]))

    # Score every claim against its candidate documents in one batch.
    candidates, pairs = [], []
    for p, s, claim, cited in pending:
        if guidance and COACHING_TOLERANCE.search(claim):
            documents = [("report", focused(report_lines, claim, 12))]
        elif cited is None:
            documents = [("report", focused(report_lines, claim, 12))] + [(key, focused(page_texts[key], claim, 2)) for key in pool]
        else:
            documents = [(key, focused(page_texts[key], claim, 2)) for key in dict.fromkeys([*cited, *pool]) if key in page_texts]
        for key, document in documents:
            if not document.strip() or not claim.strip():
                continue  # MiniCheck fails on empty text
            candidates.append((p, s, key))
            pairs.append((document, claim))
    results = {}
    for (p, s, key), ok in zip(candidates, supported([doc for doc, _ in pairs], [claim for _, claim in pairs])):
        results.setdefault((p, s), []).append((key, ok))

    for p, s, claim, cited in pending:
        supporting = [key for key, ok in results.get((p, s), []) if ok]
        if not supporting:
            issues[p, s] = (
                "This conclusion is not supported by the report facts or the research pages."
                if cited is None else "No research page supports this sentence."
            )
            continue
        if "report" in supporting:
            if guidance and COACHING_TOLERANCE.search(claim):
                sentences[p][s] = claim
            continue
        keep = [key for key in (cited or []) if key in supporting] or supporting[:1]
        sentences[p][s] = re.sub(r"([.!?]?)$", lambda end: "".join(f" [{a}, PDF p. {b}]" for a, b in keep) + end[1], claim, count=1)
    return sentences, issues


def group_citations(sentences: list[str]) -> str:
    """Join sentences, citing a run of sentences from the same pages once, after its last sentence."""
    parts = []
    for index, sentence in enumerate(sentences):
        markers = CITATION_MARKER.findall(sentence)
        following = CITATION_MARKER.findall(sentences[index + 1]) if index + 1 < len(sentences) else None
        if markers and following and set(markers) == set(following):
            sentence = without_citations(sentence)
        parts.append(sentence)
    return " ".join(parts)


def without_conclusion(sentence: str) -> str | None:
    """The sentence without its unsupported concluding clause, if what remains still states something."""
    opening = LEADING_PURPOSE.match(sentence)
    start = opening.end() if opening else 0
    match = INFERENCE.search(sentence, start)
    if not match:
        return None
    # Only a trailing clause can go: "X was higher, indicating Y" or "Do X to gain Y". When the conclusion is the
    # main verb ("Metrics like X suggest Y"), removing it would leave a fragment.
    before = sentence[start:match.start()].rstrip()
    trailing = (
        before.endswith(",") or re.search(r"\b(?:which|that)$", before)
        or match.group().lower().startswith(("to ", "in order")) or match.group().lower().endswith("ing")
    )
    if not trailing:
        return None
    kept = re.sub(r"[\s,;:]*(?:\b(?:which|that|and|thus|so|this|as|possibly|likely)\b[\s,]*)*$", "", sentence[:match.start()])
    # An open bracket or a lone "Since/Because ..." clause would be left without its point.
    if len(kept.split()) < 5 or kept.count("(") != kept.count(")") or re.match(r"(?:Since|Because|Although|While|If|When|As)\b", kept):
        return None
    return kept + "."
