"""Write the final follow-up answer from its evidence, check it, and turn citation markers into links."""

import json
import re
from itertools import groupby

from ollama import Client

from agent.coaching.answer_checks import (
    CITATION_MARKER, RESEARCH_WORDS, about_video, answer_issues, group_citations, normalize_citations, report_values,
    value_errors, without_citations, without_conclusion,
)
from agent.coaching.ollama_calls import ask_json
from agent.coaching.report_facts import coaching_facts, comparison_guidance, measured_list, measurement_context


SYSTEM_PROMPT = """You are a movement coach analyzing estimated biomechanics data.
Base your observations and opinions on the supplied measurements. State the
goal behind any comparison, and acknowledge when the evidence is insufficient.
Do not invent measurements, causes, ideal thresholds, safety claims, or
scientific citations. Single-camera estimates are not definitive.
The UI tables are generated from this same selected report. Movement results
appear in Overall measurements and Phase details tables, with a column for each
repetition. General mode shows grouped minimum, maximum, and range summaries.
Labels come from report definitions; distances display in cm, times in s, and
angles in degrees, rounded for readability. You receive the underlying values,
not rendered HTML or information about which sections are expanded.
Use the report's repetition labels in prose. Use internal IDs
and underscored metric keys only in tool calls. Keep parentheses to a minimum
and put numbers in the sentence.
For repetition comparisons, use the same measurement and phase or interval for
both repetitions. Treat whole-video maxima as whole-video values only. If a
repetition value is unavailable, skip the comparison. If the values are equal at
the displayed precision, state the shared value once and describe them as equal.
The difference between separate left and right peak angles is not the maximum
left-right knee angle difference at the same frame.
Use definitions.measurements and definitions.landmark_scores to interpret values. Whole-video
summary ranges are not repetition-specific ranges of motion. Landmark scores
are an input-quality proxy, not a probability that a 3D measurement is accurate.
When analysis_selection.movement is general, movement detection was not requested.
Do not infer movement labels, repetition counts, or phases from whole-video
extrema. Explain the available measurements and request a movement-specific
analysis if the question requires detected repetitions or phases.
Trunk-thigh bending is a geometric proxy, not anatomical hip flexion.
Event measurements describe one detected frame; interval measurements summarize
available frames between boundaries. A preparation interval is a fixed observation
window before the movement, not a detected phase. Note shortened or incomplete windows when
interpreting interval measurements. Use the corresponding report definitions.
Flag tracking uncertainty for low or missing landmark scores, or at least five
missing pose frames. Do not warn about fewer missing pose frames on their own.
Do not rank a repetition with those tracking issues
as though its measurements were reliable. Scores above the threshold do not
prove that the 3D measurements are accurate."""

ORDINAL = re.compile(r"^(?:First(?:ly)?|Second(?:ly)?|Third(?:ly)?|Fourth|Finally|Lastly|Additionally|Also|Moreover|Furthermore|However|In addition|As a result|Therefore|Thus|Similarly|Likewise|In contrast|Meanwhile|Overall|For example|For instance),?\s+", re.I)
# Issues that only say the research pages do not back a sentence; a general sentence with only these is kept as
# the model's own knowledge, without citations.
PAGE_ISSUES = re.compile(r"(?:No research page supports this sentence\.|\S+ is not on any research page\.)\s*")
# "Research shows that ..." cannot introduce a sentence the pages do not support.
RESEARCH_OPENING = re.compile(
    r"^(?:(?:the|some|most|many)\s+)?(?:research|evidence|studies|literature)(?:\s+pages?)?\s+"
    r"(?:suggests?|shows?|indicates?|recommends?|highlights?|emphasi[sz]es?|finds?|found|supports?)(?:\s+that)?,?\s+",
    re.I,
)
OWN_KNOWLEDGE_LABEL = "*General knowledge (not verified by the local research library):*"
PARAGRAPHS_FORMAT = {
    "type": "object",
    "properties": {"paragraphs": {"type": "array", "minItems": 1, "maxItems": 3, "items": {"type": "string"}}},
    "required": ["paragraphs"],
}
WRITING_RULES = (
    "Write the reply to the user's last message from the evidence below. Start with the direct answer. "
    "Take facts about this video only from 'This video', keeping each number with its measurement, side, "
    "repetition and phase, and use each measurement as its definition describes. An angle from vertical or "
    "upright does not show its direction: do not call it forward, backward or sideways unless the definition says so. "
    "Take research claims only from 'Research pages' and end each research sentence with its marker "
    "[source_id, PDF p. N]; never cite from memory. Use a finding or cue only for the goal and exercise the page "
    "gives it for (a cue for performance is not a cue for injury prevention). Keep research findings separate "
    "from what this video shows. "
    "The report measures only what 'What the report measures' lists. If the question is about anything else, "
    "say plainly that this video's measurements do not show it, and do not infer it from other measurements. "
    "Do not infer force, power, energy, efficiency, muscle activity, joint coordination or the order or timing of "
    "joint movements from movement measurements. If asked what is better, name the criterion. If asked what to "
    "change, give a concrete practice cue or check tied to an observed pattern. "
    "For questions about how many repetitions to do in a future session, use relevant training evidence. "
    "If the exercise, goal or training experience needed for a recommendation is unclear, ask a focused question. "
    "The number of repetitions in this recording cannot determine a recommended training dose. "
    "Briefly explain technical terms and abbreviations in plain language at their first use. "
    "Write one or two short paragraphs of plain prose, without headings, lists, bold labels or URLs. "
    'Return a JSON object with one field, "paragraphs".'
)


def link_citations(text: str, pages: dict[tuple[str, int], dict], *, fallback: bool = False) -> str | None:
    """Validate page citations and build links from this answer's retrieval results. With fallback, an answer
    whose citations fail is shown without them, and as written if that fails too."""
    if fallback:
        return link_citations(text, pages) or link_citations(CITATION_MARKER.sub("", text), {}) or text
    # The model supplies page identifiers; Python supplies every link.
    if re.search(r"(?im)https?://|\bwww\.|\bPMC\d+\b|\b10\.\d{4,9}/|\]\(|^\s*\[[^\]\n]+\]:|<\s*a\b", text):
        return None
    citations = list(CITATION_MARKER.finditer(text))
    if re.search(r"\[[^\]\n]+\]", CITATION_MARKER.sub("", text)):
        return None
    if not citations and re.search(r"(?im)^\s*(?:[-*]\s+)?\**(?:evidence|references|sources)\**\s*:", text):
        return None
    if any((match[1], int(match[2])) not in pages for match in citations):
        return None

    cited_sources = {}

    def link_page(match: re.Match) -> str:
        source_id, pdf_page = match[1], int(match[2])
        page = pages[source_id, pdf_page]
        number, _, page_numbers = cited_sources.setdefault(source_id, (len(cited_sources) + 1, page, set()))
        page_numbers.add(pdf_page)
        return f"[{number}]({page['url']})"

    answer = CITATION_MARKER.sub(link_page, text)
    # Two pages of one paper cited together become one citation.
    answer = re.sub(r"(\[\d+\]\([^)\s]*\))(?:\s*\1)+", r"\1", answer)
    if cited_sources:
        references = "\n\n".join(
            f"[{number}] [{page['title']}]({page['url']}). "
            f"PDF {'p.' if len(page_numbers) == 1 else 'pp.'} {', '.join(map(str, sorted(page_numbers)))}."
            for number, page, page_numbers in cited_sources.values()
        )
        answer += f"\n\n### References\n\n{references}"
    return answer


def write_checked_answer(
    client: Client, model: str, messages: list[dict], report: dict, *, route: str | None, draft: str,
    report_evidence: str, pages: dict, trace: dict,
) -> str:
    """Write the reply from the evidence, check it, revise it once and drop sentences that still fail."""
    research_route = route in {"research", "concept"}
    evidence = [f"This video (verified report facts):\n{report_evidence or 'No values were looked up.'}"]
    if report["analysis_selection"]["movement"] != "general":
        evidence.append(f"Repetitions detected in the selected movement analysis: {len(report['movements'])}.")
    evidence.append(f"What the report measures:\n{measured_list(report)}")
    if pages:
        evidence.append("Research pages:\n" + json.dumps([
            {"citation": f"[{source}, PDF p. {number}]", "title": page["title"], "text": page["text"]}
            for (source, number), page in pages.items()
        ], ensure_ascii=False))
    if route != "interpret":
        evidence.append(f"Earlier draft (unchecked; correct it against the evidence):\n{draft}")
    guidance = comparison_guidance(report)
    context = f"{SYSTEM_PROMPT}\n\n{guidance}\n\n{WRITING_RULES}\n\n" + "\n\n".join(evidence)

    def write(request: str) -> list[str] | None:  # up to three paragraphs, or None if the reply has none
        paragraphs = ask_json(
            client, model, [{"role": "system", "content": context}, *messages[-5:], {"role": "user", "content": request}],
            PARAGRAPHS_FORMAT, think=True, options={"temperature": 0, "num_predict": 4096},  # stops runaway thinking
        ).get("paragraphs")
        if not isinstance(paragraphs, list) or not all(isinstance(part, str) for part in paragraphs):
            return None
        return [part.strip() for part in paragraphs[:3] if part.strip()] or None

    paragraphs = write("Answer my question.") or ([draft] if draft.strip() else [])
    values = report_values(report)
    checked_against = f"{report_evidence}\n{measured_list(report)}"
    side_gaps = {
        fact["title"]: fact["within_tolerance"]
        for fact in coaching_facts(measurement_context(report), include_side_patterns=True, all_events=True)
        if "within_tolerance" in fact
    } if report["movements"] else {}

    def own_knowledge(sentence: str, issue: str) -> bool:  # a general sentence whose only problem is missing page support
        claim = without_citations(sentence)
        return (
            not PAGE_ISSUES.sub("", issue).strip() and not about_video(claim, list(values))
            and not re.search(r"\b(?:observed|measured|recorded|data|video|report)\b", claim, re.I)
        )

    for attempt in range(2):
        paragraphs = [normalize_citations(paragraph, pages) for paragraph in paragraphs]
        sentences, issues = answer_issues(paragraphs, values, pages, checked_against, research_route=research_route,
                                           guidance=guidance, side_gaps=side_gaps)
        trace.setdefault("checks", []).append({"sentences": sentences, "issues": {f"{p}.{s}": issue for (p, s), issue in issues.items()}})
        fixable = {key: issue for key, issue in issues.items() if not own_knowledge(sentences[key[0]][key[1]], issue)}
        if not fixable or attempt == 1:
            break
        problems = "\n".join(f'- "{sentences[p][s]}": {issue}' for (p, s), issue in fixable.items())
        revised = write((
            "Answer my question. A check of your previous reply found these problems:\n"
            f"{problems}\n\nPrevious reply:\n" + "\n\n".join(paragraphs) + "\n\n"
            "Rewrite the reply. Fix each problem: give values to the repetition the report records them for, and remove "
            "or rephrase any claim the evidence does not support. Keep everything else, including general advice."
        ))
        if not revised:
            break
        paragraphs = revised

    def assemble(sentences: list[list[str]], issues: dict) -> str:
        """The sentences that passed, the facts of those whose only problem is their conclusion, and general
        sentences the pages do not back, without their citations."""
        kept = []
        for p, paragraph in enumerate(sentences):
            parts = []
            dropped = False  # the sentence before was removed
            for s, sentence in enumerate(paragraph):
                own = (p, s) in issues and own_knowledge(sentence, issues[p, s])
                if own:
                    sentence = RESEARCH_OPENING.sub("", without_citations(sentence))
                    sentence = sentence[:1].upper() + sentence[1:] if not RESEARCH_WORDS.search(sentence) else None
                elif (p, s) in issues and issues[p, s].startswith("This conclusion"):
                    shorter = without_conclusion(sentence)
                    sentence = shorter if shorter and not value_errors(shorter, values) else None
                elif (p, s) in issues:
                    sentence = None
                if sentence and dropped and re.match(r"(?:This|These|That|Those|It|They)\b", sentence):
                    sentence = None  # "This value ..." would point at the removed sentence
                dropped = not sentence
                if sentence:
                    parts.append((sentence, own))
            if len(parts) < len(paragraph):
                # Linking words may no longer follow the sentence they referred to.
                parts = [(ORDINAL.sub("", part), own) for part, own in parts]
                parts = [(part[0].upper() + part[1:], own) for part, own in parts if part]
            for own, group in groupby(parts, key=lambda part: part[1]):
                text = group_citations([part for part, _ in group])
                kept.append(f"{OWN_KNOWLEDGE_LABEL}\n\n{text}" if own else text)
        return "\n\n".join(part for part in kept if part)

    text = assemble(sentences, issues)
    if not text and not research_route:
        # Nothing passed: ask once more for only the related measured values, which the checks can confirm.
        strict = write(
            "Answer my question using only the measured values from 'This video' that relate to it, each with its "
            "repetition, side and phase. Do not judge, advise or interpret. If the question asks for a judgment the "
            "report cannot make, say so in one sentence."
        )
        if strict:
            sentences, issues = answer_issues([normalize_citations(part, pages) for part in strict], values, pages,
                                               checked_against, research_route=False, guidance=guidance,
                                               side_gaps=side_gaps)
            trace["checks"].append({"sentences": sentences, "issues": {f"{p}.{s}": issue for (p, s), issue in issues.items()}})
            text = assemble(sentences, issues)
    if not text:  # every sentence failed its checks
        return "I couldn't check enough of my answer against the report. Try asking about one measurement or moment."
    return link_citations(text, pages, fallback=True)
