"""The follow-up chat about one analysis report.

A question is routed (agent.coaching.routing) to an exact measurement lookup, an interpretation of this video,
a clarifying question, or, for research and concept questions, the research pipeline (agent.research.writer).
Report questions run a bounded tool-call loop; the reply is then written from the evidence and checked
(agent.coaching.answer_writing).
"""

import json
import re
import sqlite3
from pathlib import Path

from httpx import RequestError
from ollama import Client, ResponseError

from agent.coaching.answer_writing import SYSTEM_PROMPT, link_citations, write_checked_answer
from agent.coaching.chat_tools import (
    FOLLOW_UP_TOOLS, get_coaching_fact, get_measurement_series, get_movement_overview, get_phase_measurements,
)
from agent.coaching.ollama_calls import ask_json, chat_with_gpu_retry, release_ollama_gpu
from agent.coaching.report_facts import (
    DISPLAY_UNITS, coaching_facts, comparison_guidance, measured_list, measurement_choices, measurement_context,
    report_highlights, report_topic,
)
from agent.coaching.routing import names_measurement, plain_words, route_question
from agent.knowledge.retrieval import search_knowledge
from agent.research.writer import ResearchWriter
from settings import config


CHAT_STYLE = """For follow-up chat, lead with a direct answer in short prose.
Explain what the measurements show whenever you use them. For a simple lookup,
give the value and brief context. For a broader analysis, connect the findings,
explain the tradeoffs, and relate them to the user's goal. If there is no stated
goal, explain how the answer changes with the goal. Use numbers in the prose
when they support a point. Do not append a list of measurements.
Use paragraphs by default and expand when the question calls for more detail.
Never mention internal fields or tool names or ask the user to call a tool.
When comparing a combined movement, identify the actual chronological pairs
before judging them. Never combine movements from different repetitions.
Keep units correct, treat tiny differences and rounded zeros cautiously, and
do not infer unmeasured outcomes such as force or efficiency. State important
uncertainty, and expand when the question calls for more detail."""

# When to use each kind of evidence, added to the chat's system prompt.
TOOLS_PROMPT = (
    "The previous coaching analysis is conversation context, not verified evidence. "
    "Answer basic movement definitions directly. For questions about this video's "
    "movements, measurements, or coaching analysis, call a report tool first and "
    "verify claims against its result. For a direct question asking for a saved repetition value, "
    "which repetition measured higher or lower, or how much they differ, call get_coaching_fact. "
    "Pass the exact measurement name, any requested repetition labels, and the event if specified. "
    "Use the overview first if you need to identify the measurement or repetitions. "
    "Use phase measurements for detailed event posture or interval extrema. "
    "For changes over time shown in Charts, use get_measurement_series with a "
    "measurement key from the overview; its values use report units. "
    "Call search_knowledge when published evidence would help explain a finding or support a recommendation. "
    "A simple lookup of this video's values needs no literature search. "
    "Use its returned page text only when relevant. Copy the citation marker "
    "exactly as returned, in the form [source_id, PDF p. N], for each research claim. "
    "Do not write URLs, numbered citations, or a references list. "
    "Unreviewed pages may have extraction errors. "
    "If search is unavailable or returns no relevant evidence, "
    "say so; never cite a paper from memory. Report measurements come from the "
    "report tools, not research papers."
)

# Added for a question that asks to interpret this video, with the report facts filled in.
INTERPRET_PROMPT = (
    "\n\nThe user is asking you to interpret this video. The report facts below are verified inputs. "
    "Explain what the most relevant measurements show together. If there is a left-right question, "
    "use the report's computed side patterns to explain which side measured higher within each repetition "
    "and whether that side stayed the same. "
    "Explain the scope of each measure. An unsigned angle from upright does not identify the direction of lean. "
    "Write your own analysis in ordinary prose, using the verified comparisons where they help. "
    "Keep every figure attached to its measurement, side, repetition, and phase. "
    "If asked what to improve, suggest a concrete check or practice cue tied to an observed pattern. "
    "Make claims about this video only for outcomes the report actually measures. Discuss power or "
    "efficiency when directly measured or when a relevant cited study supports a general explanation. "
    "The report does not measure the order or timing of joint movements, coordination, muscle activity "
    "or forces; if the question is about such a concept, explain it from the cited research and say "
    "plainly that this video's measurements cannot show it. "
    "Keep research findings separate from what this video establishes. "
    "These facts count as a completed report lookup. Use tools only for missing details. "
    "Never mention tool names or ask the user to call a tool. "
    "Repetitions with tracking warnings: {review}.\n"
    "Verified report facts:\n{facts}\n\n"
    "Use the measure that actually matches the goal. Before answering, check which repetition each "
    "value belongs to and whether a different measure starts or ends at a different phase. "
    "The report highlights {highlights}. "
    "Give a short prose answer with the conclusion first, then the observations that support it."
)

RESEARCH_REQUEST = re.compile(
    r"\b(?:research|literature|studies|papers?|citations?|references|(?:scientific|published) (?:evidence|study)|evidence-based)\b",
    re.I,
)
VIDEO_WORDS = re.compile(r"\b(?:my|mine|me|i|this|video|better|worse|best|improve|compare|which|rep|reps|repetitions?)\b", re.I)
DEFINITION_PHRASE = re.compile(
    r"^\s*(?:what(?:'s|’s)?\s+(?:is|are|does|do)|explain|define|describe)\b|\b(?:mean|means|meaning|the term|stand for)\b", re.I,
)
# A request for training advice: what to do, how often or how much, cues, drills, programmes, recovery.
ADVICE = re.compile(
    r"\b(?:should|how (?:often|many|much|long)|cues?|drills?|exercises?|train\w*|program\w*|improve|progress\w*|"
    r"sets?|reps?|recover\w*|warm[- ]?up|prevent\w*|technique)\b", re.I,
)
DEFINITION_WORDS = re.compile(
    r"^\s*(?:what(?:'s|’s)?\s+(?:is|are|does|do)?\s*(?:an?|the)?|explain|define|describe)\b|"
    r"\b(?:mean|means|meaning(?:\s+of)?|the term|stand for)\b|[?.!]", re.I,
)


def follow_up_answer(
    model: str, report: dict, messages: list[dict[str, str]], pose_metadata: dict | None = None,
    coaching_summary: str | None = None, chat_log: Path | None = None,
) -> str:
    """Answer the user's latest chat message; with chat_log, add the answer and how it was found to that file."""
    question = next((message["content"] for message in reversed(messages) if message["role"] == "user"), "")
    trace = {"question": question}
    answer = reply(Client(host=config.ollama_host), model, report, messages, question, pose_metadata, coaching_summary, trace)
    if chat_log:
        entries = json.loads(chat_log.read_text()) if chat_log.is_file() else []
        chat_log.write_text(json.dumps([*entries, {**trace, "answer": answer}], indent=2, ensure_ascii=False))
    return answer


def chart_evidence(report: dict, question: str) -> str | None:
    """Read the chart directly when a question names a single frame measurement."""
    words = plain_words(question)
    if not re.search(r"\b(?:charts?|over time|time series)\b", words):
        return None
    definitions = report["definitions"]
    measurements = [
        key for key, definition in definitions["measurements"].items()
        if any(name and re.search(rf"\b{re.escape(plain_words(name))}\b", words) for name in (
            key, definition.get("display_name", ""), definitions.get("event_measurements", {}).get(key, {}).get("display_name", ""),
        ))
    ]
    if len(measurements) != 1:
        return None
    measurement = measurements[0]
    movements = report["movements"]
    named = [item for item in movements if re.search(rf"\b{re.escape(plain_words(item['label']))}\b", words)]
    scopes = [(item["label"], item["id"]) for item in named or movements] or [("Whole recording", None)]
    facts = []
    for label, movement_id in scopes:
        series = get_measurement_series(report, measurement, movement_id)
        if not series["points"]:
            continue
        scale, unit, decimals = DISPLAY_UNITS[series["unit"]]

        def describe(point: dict) -> str:
            separator = "" if unit == "°" else " "
            return f"{point['value'] * scale:.{decimals}f}{separator}{unit} at {point['time_seconds']:.3f} s"

        facts.append(
            f"{series['display_name']} in {label}: exact minimum {describe(series['minimum'])}; "
            f"exact maximum {describe(series['maximum'])}; "
            f"first sample {describe(series['points'][0])}; last sample {describe(series['points'][-1])}. "
            f"Chart samples (time in seconds, value in {unit}): "
            + ", ".join(f"({point['time_seconds']:.3f}, {point['value'] * scale:.{decimals}f})" for point in series["points"])
        )
    return "\n".join(facts) or None


def reply(
    client: Client, model: str, report: dict, messages: list[dict[str, str]], question: str,
    pose_metadata: dict | None, coaching_summary: str | None, trace: dict,
) -> str:
    """Route the question, gather its evidence, then answer it from the papers or with the report tools."""
    prompt = f"{SYSTEM_PROMPT}\n\n{comparison_guidance(report)}\n\n{CHAT_STYLE}\n\n{TOOLS_PROMPT}"
    if pose_metadata is not None:
        prompt += f"\n\nPose metadata (not raw frame positions):\n{json.dumps(pose_metadata)}"
    # The earlier coaching notes and the chat so far are context.
    conversation = [{"role": "system", "content": prompt}]
    if coaching_summary:
        conversation.append({"role": "assistant", "content": coaching_summary})
    conversation.extend(messages)

    pages = {}
    trace["searches"] = []

    def search(query: str, categories: tuple[str, ...] | None = None, limit: int | None = None) -> dict:
        # Keep link metadata in Python and give the model a marker it can copy.
        result = search_knowledge(
            query, exclude=set(pages), release_chat_gpu=lambda: release_ollama_gpu(client, model), categories=categories, limit=limit,
        )
        found = []
        for page in result["results"]:
            source_id, pdf_page = page["source_id"], page["pdf_page"]
            pages[source_id, pdf_page] = page
            trace["searches"].append({"query": query, "page": f"{source_id} p{pdf_page}"})
            found.append({
                "title": page["title"], "citation": f"[{source_id}, PDF p. {pdf_page}]",
                "review_status": page["review_status"], "text": page["text"],
            })
        return {**result, "results": found}

    research_requested = bool(RESEARCH_REQUEST.search(question))
    if not research_requested and (chart := chart_evidence(report, question)):
        trace["route"] = "interpret"
        return write_checked_answer(
            client, model, messages, report, route="interpret", draft="",
            report_evidence=(
                "Chart evidence: state the measured minimum or maximum with its repetition and time, and describe "
                "how the samples change in chronological order. Do not infer a continuous increase or decrease "
                "from just the first and last sample.\n" + chart
            ),
            pages={}, trace=trace,
        )
    route = "research" if research_requested else None
    if research_requested:
        trace["route"] = "research"
    movement = report["analysis_selection"]["movement"]
    search_query = question if movement == "general" else f"{question} Movement: {movement.replace('_', ' ')}"
    evidence = None  # the first paper search, when one was made
    searches = 0
    term = None
    verified = []  # report evidence the answer is checked against
    missing_moment = None  # "This video has no ...", said before the answer
    # A bare term is a concept only as the first message; later, "And the longest?" continues the conversation.
    first_turn = sum(message["role"] == "user" for message in messages) == 1
    if question and not research_requested and not mentions_video(question, report) and (first_turn or DEFINITION_PHRASE.search(question)):
        # A question about a term the papers explain, not about this video, is answered from the papers.
        try:
            evidence = search(search_query)
            searches = 1
        except (ValueError, sqlite3.Error):
            evidence = {"results": []}
        term = concept_term(question, report, evidence["results"])
        if term:
            route = "concept"
            trace["route"] = route
    if question and route is None:
        route, found = route_question(client, model, report, messages, question)
        refers_back = re.fullmatch(r"(?:that|this|it|these|those|they)(?: \w+)?", plain_words(DEFINITION_WORDS.sub(" ", question)))
        if route == "concept" and (names_measurement(question, report) or refers_back or mentions_video(question, report)):
            route = "interpret"  # a report measurement, "what does that mean" or "do I do it" is about this video
        trace["route"] = route
        if route == "clarify" and found is not None:
            return found
        if route == "other" and found:  # the question names a moment this video does not have
            missing_moment = found
            conversation[0]["content"] += (
                f"\n\n{found} The reply already starts with this sentence; do not repeat it. Answer any remaining "
                "part of the question as general advice from the research pages."
            )
        if route == "lookup" and found:
            verified.append(found)
            conversation[0]["content"] += (
                "\n\nThis lookup already checked the report. Use these exact values and explain what they show. "
                "Answer the user's question directly, using only these values.\n"
                f"Verified measurement:\n{found}"
            )
        elif route == "interpret":
            # Start with comparable report facts; the model can still request more detail.
            context = measurement_context(report)
            broad_advice = bool(ADVICE.search(question)) and not names_measurement(question, report)
            facts = coaching_facts(context, include_side_patterns=True, include_differences=True, for_notes=broad_advice)
            # Interval values such as durations are saved per interval, outside the whole-repetition facts.
            definitions = context["definitions"]
            for phase in {phase for intervals in definitions["movement_intervals"].values() for phase in intervals}:
                for key in (key for key, definition in definitions["interval_measurements"].items() if "source" not in definition):
                    facts += coaching_facts(context, measurement=key, event=phase, include_side_patterns=True, include_differences=True)
            primary, review = report_highlights(context)
            facts.sort(key=lambda fact: fact["title"] not in primary)
            report_facts = "\n".join(
                f"{fact['title']}: {fact['sentence']} {fact.get('side_pattern', '')} "
                f"Meaning: {fact['definition']} {fact['comparison_note']}".strip()
                for fact in facts
            )
            if facts:
                verified.append(report_facts)
            conversation[0]["content"] += INTERPRET_PROMPT.format(
                review=", ".join(review) or "none", facts=report_facts,
                highlights=", ".join(sorted(primary)) or "no primary measures",
            )

    if route in {"research", "concept"}:
        return research_reply(client, model, report, question, route=route, term=term, trace=trace)

    if question and route != "lookup":
        # Search the papers first, so the final answer can use them even when the model would not search.
        if evidence is None:
            try:
                evidence = search(search_query)
                searches = 1
            except (ValueError, sqlite3.Error):
                evidence = None
        # Movement words outrank training papers in a general search, so an advice question searches them again.
        if evidence is not None and config.advice_categories and ADVICE.search(question):
            try:
                extra = search(question, categories=config.advice_categories, limit=3)
                evidence = {**evidence, "results": evidence["results"] + extra["results"]}
                searches += 1
            except (ValueError, sqlite3.Error):
                pass
        # An interpretation gets the pages only when the answer is written, so they do not distract from the facts.
        if evidence and evidence["results"] and route != "interpret":
            conversation[0]["content"] += (
                "\n\nLocal research pages found for this question are below. Use them only where relevant, with "
                "their exact citation markers, and search again if needed.\n\n" + json.dumps(evidence)
            )
    answer = answer_with_tools(client, model, report, messages, conversation, route, search, searches, verified, pages, trace)
    return f"{missing_moment}\n\n{answer}" if missing_moment else answer


def answer_with_tools(
    client: Client, model: str, report: dict, messages: list[dict], conversation: list, route: str | None,
    search, searches: int, verified: list[str], pages: dict, trace: dict,
) -> str:
    """Let the model call report tools and the paper search, at most four rounds, then write the checked answer."""
    handlers = {
        "get_coaching_fact": lambda **arguments: get_coaching_fact(report, **arguments),
        "get_movement_overview": lambda: get_movement_overview(report),
        "get_phase_measurements": lambda movement_id, phase: get_phase_measurements(report, movement_id, phase),
        "get_measurement_series": lambda measurement, movement_id=None: get_measurement_series(report, measurement, movement_id),
        "search_knowledge": search,
    }
    used_tool = False
    calls_made = 0
    lookup_failed = False
    tool_results = []

    def finish(draft: str = "") -> str:
        report_evidence = "\n\n".join([*verified, *([json.dumps(tool_results, ensure_ascii=False)] if tool_results else [])])
        return write_checked_answer(
            client, model, messages, report, route=route, draft=draft,
            report_evidence=report_evidence, pages={} if route == "lookup" else pages, trace=trace,
        )

    for round_index in range(4):
        tools = None if route == "lookup" and verified else FOLLOW_UP_TOOLS  # a verified lookup is answered from its values alone
        response = chat_with_gpu_retry(
            client, model=model, messages=conversation, tools=tools, think=True, stream=False,
            options={"temperature": 0, "num_predict": 4096},  # stops runaway thinking
        )
        if response.done_reason == "length":  # thinking used up the limit: answer without it
            response = chat_with_gpu_retry(
                client, model=model, messages=conversation, tools=tools, think=False, stream=False, options={"temperature": 0},
            )
        calls = response.message.tool_calls or []
        if not calls:
            has_report_evidence = bool(verified or tool_results)
            if lookup_failed and not has_report_evidence:
                return "I couldn’t verify that measurement for the requested repetitions. Try using the measurement name shown in the table."
            # An empty draft (the model only thought) is still written from the evidence.
            if used_tool or round_index == 0 or has_report_evidence:
                return finish(response.message.content or "")
            return "I could not verify the report data, so I cannot answer confidently."
        if round_index == 3:
            break

        # Run each requested tool and return its result to the model.
        conversation.append(response.message)
        for call in calls:
            name = call.function.name
            try:
                calls_made += 1
                if calls_made > 8:
                    raise ValueError("Tool limit reached for this answer.")
                if name == "search_knowledge":
                    searches += 1
                    if searches > 2:
                        raise ValueError("Knowledge search limit reached for this answer.")
                if name not in handlers:
                    raise ValueError(f"Unknown tool: {name}")
                result = handlers[name](**(call.function.arguments or {}))
                used_tool = True
                if name != "search_knowledge":
                    tool_results.append(result)
            except (TypeError, ValueError, sqlite3.Error) as error:
                result = {"error": str(error)}
                if name == "search_knowledge":
                    used_tool = True
                if name == "get_coaching_fact":
                    lookup_failed = True
            conversation.append({"role": "tool", "tool_name": name, "content": json.dumps(result)})

    trace["tool_limit_reached"] = True
    if verified or tool_results or (pages and not lookup_failed and route != "lookup"):
        return finish()
    return "I could not complete the report lookup within the tool-call limit."


def mentions_video(question: str, report: dict) -> bool:
    """Whether the question refers to this video, or to a repetition by a movement name and number."""
    names = "|".join(re.escape(movement["name"]) for movement in report["definitions"]["movement_types"].values())
    return bool(VIDEO_WORDS.search(question) or re.search(rf"\b(?:{names})\s*\d+\b", question, re.I))


def concept_term(question: str, report: dict, pages: list[dict]) -> str | None:
    """Return the term a question asks about when it is not about this video and the papers contain it."""
    if mentions_video(question, report) or names_measurement(question, report):
        return None
    term = plain_words(DEFINITION_WORDS.sub(" ", question))
    if not term or len(term.split()) > 6 or re.fullmatch(r"(?:that|this|it|these|those|they)(?: \w+)?", term):
        return None  # "what does that mean" refers to the conversation
    return term if any(term in plain_words(page["text"]) for page in pages) else None


def research_reply(
    client: Client, model: str, report: dict, question: str, *, route: str, term: str | None, trace: dict,
) -> str:
    """Answer a research or concept question with the research context pipeline, searching every paper."""
    writer = ResearchWriter(
        client, {"temperature": 0, "seed": config.agent_seed},
        release_chat_gpu=lambda: release_ollama_gpu(client, model), categories=list(config.paper_categories),
    )
    # A concept question asks the papers for a definition and why it matters, not only for findings.
    asked = f"What is {term}? Define it, then explain how it works and why it matters." if term else question
    found = writer.answer(report_topic(report), asked, search=term)
    trace["research_log"] = writer.log
    if not found:
        return own_knowledge_reply(client, model, question)
    text, passages = found.text, found.passages
    uncited = re.sub(r"\[[^\]]*\]", " ", text)  # without citation markers
    # A concept answer must explain the term, not only a related finding; one word of a longer term may differ.
    asked_term = term or plain_words(DEFINITION_WORDS.sub(" ", question))
    if route == "concept" and len(asked_term.split()) <= 6:
        words = [word for word in asked_term.split() if len(word) > 2]
        explained = plain_words(uncited)
        missing = [word for word in words if word[:5] not in explained]
        if len(missing) > (len(words) > 2):
            return own_knowledge_reply(client, model, question)
    # The writer answers from the nearest pages even when none are about the question: check the topic matches.
    try:
        verdict = ask_json(
            client, model, [{"role": "user", "content": (
                f"Question: {question}\n\nAnswer: {uncited}\n\n"
                "Name the main topic of the question in a few words. Does the answer give information about that "
                "topic itself, not only about a related topic? Return JSON with fields \"topic\" and \"addressed\"."
            )}],
            {"type": "object", "properties": {"topic": {"type": "string"}, "addressed": {"type": "boolean"}}, "required": ["topic", "addressed"]},
            think=True, options={"temperature": 0, "seed": config.agent_seed, "num_predict": 2048},  # thinking catches a different outcome
        )
    except (ResponseError, RequestError):
        verdict = {}
    if verdict.get("addressed") is False and isinstance(verdict.get("topic"), str) and verdict["topic"].strip():
        return own_knowledge_reply(client, model, question)
    pages = {(item["page"]["source_id"], item["page"]["pdf_page"]): item["page"] for item in passages}
    if route == "concept" and report["movements"]:
        try:
            measured = measured_sentence(client, model, report, question, term)
        except (ResponseError, RequestError):
            measured = None
        if measured:
            text += f"\n\n{measured}"
    return link_citations(text, pages, fallback=True)


def own_knowledge_reply(client: Client, model: str, question: str) -> str:
    """Disclose the verification result before offering a labeled general answer."""
    missing = "I don’t have a verified answer from the local papers."
    try:
        response = chat_with_gpu_retry(
            client, model=model, think=True, stream=False, options={"temperature": 0, "num_predict": 4096},
            messages=[{"role": "user", "content": (
                f"{question}\n\nAnswer from general sports-science knowledge in one short paragraph of plain prose. "
                "Briefly explain technical terms and abbreviations at their first use. "
                "Do not refer to research, studies, evidence, authors or sources, and do not describe any video or "
                "measurement."
            )}],
        )
        answer = (response.message.content or "").strip()
    except (ResponseError, RequestError):
        answer = ""
    if not answer:
        return missing
    return f"{missing}\n\n**General answer, not from the local library and without citations:**\n\n{answer}"


def measured_sentence(client: Client, model: str, report: dict, question: str, term: str | None) -> str | None:
    """Say whether the report measures the concept. The model may only pick from the report's measurements,
    so it cannot claim a measurement the report does not have; the sentence itself is written here."""
    names = list(dict.fromkeys(line[2:].partition(":")[0] for line in measured_list(report).splitlines()))
    if not names:
        return None
    reply = ask_json(
        client, model, [{"role": "user", "content": (
            f"Question: {question}\n\nMeasurements of this video, with definitions:\n{measured_list(report)}\n\n"
            "Which of these measurements directly measure what the question asks about? A measurement only counts "
            "if its definition describes the same thing, not something related. Most concepts are not measured; "
            'then return an empty list. Return JSON with one field, "measured".'
        )}],
        {"type": "object", "properties": {"measured": {"type": "array", "items": {"enum": names}}}, "required": ["measured"]},
        think=False, options={"temperature": 0, "seed": config.agent_seed},
    )
    measured = [name for name in reply.get("measured", []) if name in names]
    subject = term or "this"
    if measured:
        listed = " and ".join(name.lower() for name in dict.fromkeys(measured))
        return f"In this video, the report measures it as {listed}."
    return f"This video's measurements do not show {subject}; it would need measurements the report does not have."
