"""Write the coaching notes shown after an analysis, then the research context below them.

With movement measurements, the chat model picks up to three observations and two cues from verified report
patterns, and Python supplies every figure. Without them (general analysis), the model writes the notes from
whole-video summaries. The research context comes from agent.research.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

from ollama import Client

from agent.coaching.answer_checks import small_side_correction
from agent.coaching.answer_writing import SYSTEM_PROMPT, link_citations
from agent.coaching.ollama_calls import ask_json, chat_with_gpu_retry, release_ollama_gpu
from agent.coaching.report_facts import coaching_facts, comparison_guidance, measurement_context, report_highlights, report_topic
from agent.research.writer import ResearchWriter
from settings import config


COACHING_REQUEST = """The interface already displays comparison tables built
directly from the saved movement measurements. Write a short, scannable
interpretation using exactly these headings and layout:
### Key observations
- **Short finding title:** One or two sentences grounded in the measurements.
Write up to three findings, each on its own bullet line.
### Cues for next session
- One practical cue grounded in an observation.
Write up to two cues, each on its own bullet line. Omit this section if no
specific cue is supported.
Use plain text after each bullet title. Do not add other sections or tables.
Use definitions.measurements and definitions.movement_metrics for measurement
names, meaning, and units. The interface displays distances in cm, times in s,
and angles in degrees; convert report values correctly when referring to them.
Never call a knee angle a knee lift. If no movements are detected, explain
the relevant generic measurements and say their ranges span the whole video.

Analyze what the measurements suggest about the motion.
If a movement repeats, compare repetitions and say which
you would choose for a stated goal when the evidence supports a choice. Explain
any tradeoff or uncertainty. Do not invent a comparison when there is only one
movement or a coaching cue when the measurements do not support one."""

# How the model picks observations and cues from the verified patterns.
SELECTION_PROMPT = (
    "Write short coaching notes about the movement observed in this report. Describe measured patterns only. "
            'Return up to three observations with an exact report "title" and one short sentence of "interpretation". '
    "{primary_instruction}"
    "Use the supplied patterns as written. Explain what differs, when it occurs, or what to check in another repetition. "
    "If only one repetition was measured, describe what the metric captures and give a brief check for a future repetition. "
    "For other cards, prefer a repeatability or left-right pattern and a specific observation at a key phase. "
    "Choose observations from different measurement groups. Approximately equal sides are a valid observation; "
    "describe their similarity without suggesting a correction. "
    "Give one takeaway or practical check per card. A difference at a single instant does not establish a "
    "timing or range-of-motion difference. Posture at one frame does not establish control. "
    "For differences across a small number of repetitions, suggest what to check next without claiming statistical significance. "
    "Do not add figures or make causal explanations. An unsigned tilt angle describes how far someone is from upright. "
    "It does not identify whether they leaned forward or to one side. "
            'Also return "cues", up to two short practice cues grounded in the selected observations. '
    "Prefer distinct aspects of the movement, such as timing, range, or posture at key events. "
    "Use plain language in cues, with no numbers, units, technical keys, or repetition IDs. "
    "Limit interpretations to what the video measured: position, angle, timing, and consistency. "
    "Leave out force, power, strength, stability, or assumptions about why a repetition differed. "
    "Practice cues should be checks or experiments tied to the stated observation, with no claimed benefits. "
    "Leave cues empty if the measurements do not support one. "
    "Repetitions with uncertain measurements: {review}. "
    "\n\nVerified movement patterns: {patterns}"
)


def coaching_notes(model: str, report: dict, pose_metadata: dict | None, research_log: Path | None = None) -> Iterator[str]:
    """Yield the coaching notes, then the research context; with research_log, save what the research context was
    built from."""
    context = measurement_context(report)
    facts = coaching_facts(context, include_side_patterns=True, for_notes=True)
    prompt = SYSTEM_PROMPT
    client = Client(host=config.ollama_host)
    options = {"temperature": 0, "seed": config.agent_seed}
    research_notes = {}
    if facts:
        # The model explains the selected observations. Python supplies the measurements.
        highlighted, review_labels = report_highlights(context)
        facts, primary_title, primary_note = highlighted_observation(facts, highlighted, len(context["movements"]))
        if primary_title:
            primary_groups = set(facts[0]["groups"])
            facts = [fact for fact in facts if fact["title"] == primary_title or not primary_groups.intersection(fact["groups"])]
        by_title = {fact["title"]: fact for fact in facts}
        side_gaps = {fact["title"]: fact["within_tolerance"] for fact in facts if "within_tolerance" in fact}
        patterns = [{key: value for key, value in fact.items() if key not in {"sentence", "within_tolerance", "card_summary"}} for fact in facts]
        primary_instruction = (
            f'Include "{primary_title}" first. Explain how its highlighted measurements compare, '
            "including what stayed similar if that helps interpret the difference. "
            if primary_title else ""
        )
        selection_prompt = comparison_guidance(report) + "\n\n" + SELECTION_PROMPT.format(
            primary_instruction=primary_instruction, review=", ".join(review_labels) or "none",
            patterns=json.dumps(patterns, ensure_ascii=False),
        )
        selection = ask_json(
            client, model, [{"role": "system", "content": selection_prompt},
                            {"role": "user", "content": "Choose the most useful coaching observations and cues."}],
            {
                "type": "object",
                "properties": {
                    "observations": {
                        "type": "array", "minItems": 1, "maxItems": 3,
                        "items": {
                            "type": "object",
                            "properties": {"title": {"enum": list(by_title)}, "interpretation": {"type": "string"}},
                            "required": ["title", "interpretation"],
                        },
                    },
                    "cues": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
                },
                "required": ["observations", "cues"],
            },
            think=True, options={**options, "num_predict": 4096},  # stops runaway thinking
        )
        choices = selection.get("observations", [])
        picked = {}
        labels = [re.escape(movement["label"]) for movement in context["movements"]]
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict) or not isinstance(choice.get("title"), str) or choice["title"] not in by_title:
                    continue
                interpretation = choice.get("interpretation")
                interpretation = " ".join(interpretation.split()) if isinstance(interpretation, str) else ""
                prose = re.sub(rf"\b(?:{'|'.join(labels)})\b", "", interpretation, flags=re.I)
                if (re.search(r"[\d_`]", prose) or not link_citations(interpretation, {})
                    or small_side_correction(f"{choice['title']} {interpretation}", side_gaps)):
                    interpretation = ""
                picked.setdefault(choice["title"], interpretation)
        order = diverse_observation_titles(by_title, primary_title, picked)
        observations = []
        for title in order[:3]:
            measured = by_title[title].get("card_summary", by_title[title]["sentence"])
            observation = f"- **{title}:** {measured}"
            interpretation = (primary_note if title == primary_title else "") or picked.get(title)
            research_notes[title] = picked.get(title) or interpretation or ""
            if interpretation:
                observation += f"\n  {interpretation}"
            observations.append(observation)
        research_focuses = order[:3]
        analysis = "### Key observations\n" + "\n".join(observations)
        cues = selection.get("cues")
        if isinstance(cues, list):
            cues = [cue.strip() for cue in cues if isinstance(cue, str) and cue.strip()
                    and not re.search(r"[\d_\n\r]", cue) and not small_side_correction(cue, side_gaps)]
            # Attach each cue to the observation it shares the most words with, for the research search.
            for cue in cues[:2]:
                cue_words = set(re.findall(r"[a-z]+", cue.lower()))
                best = max(research_notes, key=lambda title: len(cue_words & set(
                    re.findall(r"[a-z]+", f"{title} {research_notes[title]}".lower())
                )), default=None)
                if best:
                    research_notes[best] += f" {cue}"
            if cues:
                analysis += "\n\n### Cues for next session\n" + "\n".join(f"- {cue}" for cue in cues[:2])
    else:
        # Use whole-video summaries for general analysis.
        if context["movements"]:
            context.pop("summary")
        prompt += f"\n\nBiomechanics measurement context:\n{json.dumps(context)}"
        if pose_metadata is not None:
            prompt += f"\n\nPose metadata (not raw frame positions):\n{json.dumps(pose_metadata)}"
        response = chat_with_gpu_retry(
            client,
            model=model, messages=[{"role": "system", "content": prompt}, {"role": "user", "content": COACHING_REQUEST}],
            stream=False, options=options,
        )
        analysis = (response.message.content or "").strip()
        if not analysis:
            return
        research_focuses = list(dict.fromkeys(re.findall(r"(?m)^- \*\*([^*\n]+?):?\*\*", analysis)))
    yield analysis

    # Research the observations with the cited, verified research pipeline (agent.research.writer).
    topic = report_topic(report)
    observations = [{"title": title, "note": research_notes.get(title, "")} for title in research_focuses[:3]]
    writer = ResearchWriter(client, options, release_chat_gpu=lambda: release_ollama_gpu(client, model))
    result = writer.run(topic, observations)
    if research_log:
        # Keep what the research context was built from, to check a run afterwards.
        research_log.write_text(json.dumps({
            "topic": topic, "observations": observations, "stage": result.stage, "seconds": round(result.seconds, 1),
            "text": result.text, "log": result.log,
        }, indent=2, ensure_ascii=False))
    yield result.text


def highlighted_observation(facts: list[dict], highlighted: set[str], repetitions: int) -> tuple[list[dict], str | None, str]:
    """Put the report's highlighted measurements first, as one observation when there are two, with a note on how
    they compare."""
    primary = [fact for fact in facts if fact["title"] in highlighted][:2]
    primary_title = None
    primary_note = ""
    if primary:
        primary_title = primary[0]["title"]
        if len(primary) == 2:
            primary_title += f" and {primary[1]['title'].lower()}"
            main = {
                "title": primary_title,
                "sentence": " ".join(f"{fact['title']}: {fact['sentence']}" for fact in primary),
                "definition": " ".join(f"{fact['title']}: {fact['definition']}" for fact in primary),
                "pattern": " ".join(f"{fact['title']}: {fact['pattern']}" for fact in primary),
                "groups": list(dict.fromkeys(group for fact in primary for group in fact["groups"])),
            }
            first, second = primary
            if repetitions == 1:
                primary_note = "Use these measures as a baseline. Check whether each stays similar on your next repetitions."
            elif bool(first.get("highest")) != bool(second.get("highest")):
                steady, varying = (second, first) if first.get("highest") else (first, second)
                primary_note = f"{steady['title']} stayed the same while {varying['title'].lower()} varied. Check whether that pattern repeats."
            elif first.get("highest") != second.get("highest"):
                primary_note = (
                    f"{first['title']} was highest in {first['highest']}, while {second['title'].lower()} "
                    f"was highest in {second['highest']}. Compare both measures when judging consistency."
                )
            elif not first.get("highest"):
                primary_note = "Both measurements stayed the same at the displayed precision. Check whether that consistency holds across more repetitions."
            else:
                primary_note = f"Both measures were highest in {first['highest']}. Check whether they move together across more repetitions."
        else:
            main = primary[0]
        facts = [main, *(fact for fact in facts if fact not in primary)]
    return facts, primary_title, primary_note


def diverse_observation_titles(by_title: dict[str, dict], primary_title: str | None, picked: dict) -> list[str]:
    """Use the selected observations first, filling any remaining slots with distinct measured aspects."""
    order, used_groups = [], set()
    for title in dict.fromkeys([*([primary_title] if primary_title else []), *picked, *by_title]):
        groups = set(by_title[title]["groups"])
        if used_groups.intersection(groups):
            continue
        order.append(title)
        used_groups.update(groups)
        if len(order) == 3:
            break
    return order
