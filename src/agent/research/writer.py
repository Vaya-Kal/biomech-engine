"""Write the cited research context shown below the coaching notes.

Follows OpenScholar (search, rerank, write with citations), with sentence checks as in MiniCheck. The models
are set in settings.py; scoring and checks are in agent.research.verification, readability fixes and citations in
agent.research.formatting.

1. Search: one search per observation, using the report's definition of its measurement, plus one for coaching,
   over the research categories. Papers tagged for another movement are skipped.
2. Rerank: OpenScholar's reranker scores passage text and keeps at most two per paper for coaching notes,
   or five per paper for chat.
3. Write: OpenScholar-8B answers what research says about the movement and how to coach it, citing passages.
4. Check: MiniCheck tests each sentence against the passages it cites; unsupported sentences are dropped.
5. Readable: findings are ranked by relevance (repeats, off-topic, youth and clinical findings dropped, at most
   seven kept), rewritten by the chat model in plain words, placed research first and coaching second, and
   polished. MiniCheck checks every rewrite against the original; one that changes the meaning is not used.

If nothing passes, the steps run again for the movement in general, then for general coaching research; if
that also fails, a note says no checked finding was found.
"""

import json
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

import nltk
from httpx import RequestError
from ollama import Client, ResponseError

from agent.knowledge.retrieval import CATALOGUE_PATH, STOP_WORDS, search_knowledge
from agent.research.formatting import cited_blocks, fix_abbreviations, format_research_context, without_attribution
from agent.research.verification import checked_examples, keeps_details, page_chunks, relevance, supported
from biomech_engine.biomechanics.definitions import METRIC_DEFINITIONS, POSTURE_DEFINITIONS
from settings import SUPPORTED_MOVEMENTS, config


PASSAGES_PER_OBSERVATION = 3
CHAT_PASSAGES = 10  # a chat question has a single search
CHAT_PASSAGES_PER_PAPER = 5
PASSAGES_PER_PAPER = 2  # so one paper cannot fill the answer
PASSAGES_TOTAL = 10  # OpenScholar's default for multi-paper answers
FINDINGS_SHOWN = 7
RELEVANCE_RANGE = 6.0  # reranker logits below the best finding before one counts as off-topic
MEASUREMENT_WORDS = {  # how the app measures, in its definitions; rare in papers, so the search would weight them
    "compared", "detected", "estimated", "frame", "greatest", "largest", "measured", "relative"}
LLAMA_PROMPT = (  # Ollama applies the wrong chat template to OpenScholar, so the Llama 3 format is built here
    "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
    "You are a helpful AI assistant for scientific literature review.<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n{instruction}References: \n{references}\nQuestion: {question}<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)
ANSWER_INSTRUCTION = (  # OpenScholar's zero-shot instruction, with the app's length and audience
    "Provide a detailed, informative answer to the following research-related question. Your answer should be "
    "one or two paragraphs of about 150 to 250 words, written clearly for an athlete or coach. Use only the "
    "references. Add the citation number of the supporting reference at the end of each sentence, e.g., 'This "
    "work shows the effectiveness of problem X [1].' If multiple references support a sentence, cite all of "
    "them, e.g., [1][2]. Write flowing prose without headings, lists or labels, and do not mention a video, "
    "an athlete's results or observations.\n"
)
CITATION = re.compile(r"\s*\[[\d,\s]+\]")  # OpenScholar's [1][2] markers
CONNECTOR = re.compile(  # openings that only make sense after the previous sentence
    r"^(?:However|In contrast|Additionally|Furthermore|Moreover|Similarly|Also|Therefore|Thus|Conversely|"
    r"On the other hand|In addition|As a result|Consequently|Instead|Nevertheless|Likewise|Specifically|"
    r"Notably|Importantly|In particular|Overall|Finally|Hence|Indeed|Meanwhile|For example|For instance),\s*",
    re.I,
)
YOUTH = re.compile(r"\b(?:child\w*|kids?|youths?|adolescen\w*|pre-?pubert\w*|pubert\w*|pediatric|paediatric|juniors?|"
                   r"teen\w*|schoolchildren|pre-?PHV|maturation)\b", re.I)  # the research context is for adults
CLINICAL = re.compile(r"\b(?:patients?|surgery|surgical|post-?operative|donor site|reconstruction|rehabilitation)\b", re.I)
COACHING_WORDS = re.compile(  # advice on how to instruct, cue, give feedback or practise
    r"\b(?:coach\w*|cue\w*|instruct\w*|feedback|focus of attention|external focus|internal focus|attentional|"
    r"practi[cs]\w*|drills?|trainers?|teach\w*|verbal|learning)\b", re.I,
)
REFERS_BACK = re.compile(  # a sentence that leans on the one before it
    r"^(?:This|These|That|Those|It|Its|They|Their|Such)\b|(?i:\b(?:this|these|that|those|it|them)\s*[.!?]?$)"
)
REPHRASE_INSTRUCTION = (
    "Rewrite this sentence from a research paper so a coach can read it easily. Keep its meaning, numbers and "
    "hedging words such as 'may' or 'suggests'. Keep abbreviations and numbers; if an abbreviation is not "
    "explained in the sentence, add its full form before it in the form 'full form (ABBR)'. Replace jargon "
    "with plain words or briefly explain technical terms using the cited passage. Preserve the finding and add "
    "only explanations of its terminology supported by the passage. Avoid openings such as 'Research suggests that'. "
    "Reply with the rewritten sentence only.\n\nSentence: {sentence}\n\nCited passage: {source}"
)
POLISH_INSTRUCTION = (
    "Polish these paragraphs about the {topic} so they read smoothly for a coach. Edit each numbered sentence "
    "separately and keep every sentence, in the same order. You may add a short transition or vary the "
    "wording, but keep each sentence's meaning and explanations of technical terms, do not add information, and do not claim that one finding "
    "supports, explains or causes another. If a sentence starts with 'This', 'These' or 'It', name what it "
    "refers to. Avoid empty openings such as 'Research indicates that' or 'Coaches may suggest that'.\n\n{sentences}"
)
MODEL_ERRORS = (ResponseError, RequestError, ConnectionError)


@dataclass
class ResearchResult:
    """What ResearchWriter returns: the research context and what it was built from, saved in research.json and
    scored by agent.evaluation.research."""

    text: str  # the section shown to the user; in the chat, text with [source, PDF p. N] citations
    stage: str  # which attempt produced it: observations, movement, general, chat, or note when nothing passed
    paragraphs: list[dict] = field(default_factory=list)  # the shown sentences, each with the passages it cites
    checked_sentences: int = 0  # sentences MiniCheck checked, before ranking
    passages: list[dict] = field(default_factory=list)  # the passages OpenScholar was given
    seconds: float = 0.0
    log: list[dict] = field(default_factory=list)  # every passage choice and step outcome


class ResearchWriter:
    """Runs the research pipeline with an Ollama client and the paper search."""

    def __init__(self, client: Client, options: dict, release_chat_gpu: Callable[[], bool] | None = None,
                 categories: list[str] | None = None):
        self.client = client
        self.options = options
        self.release_chat_gpu = release_chat_gpu
        self.categories = categories or config.research_categories  # the chat searches every category
        self.log = []  # every passage choice and step outcome of the latest run, for evaluation

    def run(self, topic: str, observations: list[dict]) -> ResearchResult:
        """The research context for the coaching notes: research on the observations, else on the movement, else
        general coaching research; never returns nothing."""
        start = time.monotonic()
        self.log = []
        ask = "What does research say about {}, and how can coaches improve it?".format
        # The question stays at the level of the movement: naming aspects the papers do not study makes the model
        # invent findings. Relevance to the observations comes from the passages and the ranking.
        adults = " Focus on findings in adults; leave out measurement methods and reliability."
        technique = ask(f"technique in the {topic}") + adults
        coaching = {"title": "coaching cues and training", "note": f"how to coach and cue {topic} technique"}  # so a coaching finding can be shown
        # Searched by title and measurement definition, not the generated notes, which vary between runs.
        focus = [{"title": item["title"], "note": measurement_meaning(item["title"], topic)} for item in observations]
        attempts = [
            *([("observations", topic, technique, [*focus, coaching], ", ".join(item["title"].lower() for item in focus))] if focus else []),
            ("movement", topic, technique, [{"title": "technique, training and performance", "note": ""}, coaching], "technique"),
            ("general", "sport", ask("coaching instructions, feedback and practice in sport") + adults,
             [{"title": "coaching", "note": "coaching feedback instructions cues motor learning practice technique"}], "technique"),
        ]
        for stage, area, question, searches, aspects in attempts:
            result = self.answer(area, question, searches=searches, ranking=ask(f"{aspects} in the {area}"), stage=stage)
            text = result and format_research_context(result.text, [item["page"] for item in result.passages])
            if text:
                result.text = text
                break
        else:
            result = ResearchResult(stage="note", text=(  # so the section is never blank
                "\n\n**Research Context**\n\nNone of the papers in the research library has a finding about this movement "
                "that could be checked against its source."))
        result.seconds = time.monotonic() - start
        result.log = self.log
        return result

    def answer(self, topic: str, question: str, search: str | None = None, *, searches: list[dict] | None = None,
               ranking: str | None = None, stage: str = "chat") -> ResearchResult | None:
        """Search, write, check and make readable. Without `searches` it answers a chat question, searching for
        `search` or the question. The text has [source_id, PDF p. N] citations; None if no sentence passes."""
        chat = searches is None
        if chat:  # one search with more passages, and a fresh log
            self.log = []
            searches = [{"title": search or question, "note": "", "ranking": question}]
            question, ranking = f"{question} Answer for adults, about {topic} where the references allow.", question
        passages = self.gather(
            topic, searches, CHAT_PASSAGES if chat else PASSAGES_PER_OBSERVATION,
            passages_per_paper=CHAT_PASSAGES_PER_PAPER if chat else PASSAGES_PER_PAPER,
        )
        paragraphs = self.write(question, passages) if passages else []
        checked = sum(len(paragraph["sentences"]) for paragraph in paragraphs)
        passed = sum(sentence["supported"] for paragraph in paragraphs for sentence in paragraph["sentences"])
        self.log.append({"step": "outcome", "stage": stage, "result": f"{passed} of {checked} sentences supported" if passages else "no passages"})
        if chat and passages and not passed:
            paragraphs = self.write(
                f"{question} Give one or two short findings using the wording of the cited passage. "
                "Keep its population and movement unchanged. Omit statistics unless the question asks for them. "
                "Cite each sentence using the passage number.",
                passages,
            )
            checked = sum(len(paragraph["sentences"]) for paragraph in paragraphs)
            passed = sum(sentence["supported"] for paragraph in paragraphs for sentence in paragraph["sentences"])
            self.log.append({"step": "outcome", "stage": stage, "result": f"retry: {passed} of {checked} sentences supported"})
        if not passed:
            return None
        shown = self.readable(topic, paragraphs, ranking)
        blocks = cited_blocks(shown)
        return ResearchResult("\n\n".join(blocks), stage, shown, checked, passages) if blocks else None

    def gather(self, topic: str, observations: list[dict], passages_each: int,
               *, passages_per_paper: int = PASSAGES_PER_PAPER) -> list[dict]:
        """Search and rerank per observation, then take each observation's next best passage in turn, skipping
        repeats and papers that reached their passage limit."""
        movements = {movement for movement in SUPPORTED_MOVEMENTS if movement != "general"}
        topic_words = set(re.findall(r"[a-z]+", topic.casefold()))
        other_movement = {  # papers the catalogue tags with a movement other than this one
            source["id"] for source in json.loads(CATALOGUE_PATH.read_text())["sources"]
            if (tags := movements & {word for topic in source.get("topics", []) for word in topic.split("_")}) and not tags & topic_words
        }
        ranked = []
        for observation in observations:
            title, note = observation["title"], observation.get("note", "")
            used = set(re.findall(r"[a-z]+", f"{topic} {title}".lower()))
            terms = [word for word in dict.fromkeys(re.findall(r"[a-z]+", note.lower())) if len(word) >= 4 and word not in STOP_WORDS | MEASUREMENT_WORDS | used]
            try:
                pages = search_knowledge(  # without punctuation, so 'proximal-to-distal' finds what 'proximal to distal' finds
                    " ".join(re.findall(r"\w+", " ".join([topic, title, *terms[:6]]))), release_chat_gpu=self.release_chat_gpu,
                    categories=self.categories, limit=config.research_search_pages,
                )["results"]
            except (ValueError, sqlite3.Error, OSError, *MODEL_ERRORS):
                pages = []
            passages = [
                {"observation": title, "page": page, "text": chunk}
                for page in pages if page["source_id"] not in other_movement for chunk in page_chunks(page)
            ]
            query = observation.get("ranking") or (
                f"What does research say about {title.lower()} in the {topic}, and how can coaches improve it? {note}"
            ).strip()
            scores = relevance(query, [item["text"] for item in passages])
            ranked.append(iter([item for _, item in sorted(zip(scores, passages), key=lambda pair: -pair[0])]))
        selected, seen, per_paper, remaining = [], set(), Counter(), [passages_each] * len(ranked)
        while any(remaining) and len(selected) < PASSAGES_TOTAL:
            for index, queue in enumerate(ranked):  # one passage per observation per round
                if not remaining[index] or len(selected) >= PASSAGES_TOTAL:
                    continue
                item = next((item for item in queue if (item["page"]["source_id"], item["text"]) not in seen
                             and per_paper[item["page"]["source_id"]] < passages_per_paper), None)
                if item is None:
                    remaining[index] = 0  # nothing usable left for this observation
                    continue
                seen.add((item["page"]["source_id"], item["text"]))
                per_paper[item["page"]["source_id"]] += 1
                selected.append(item)
                remaining[index] -= 1
        self.log += [{"step": "passage", "observation": item["observation"],
                      "paper": f"{item['page']['source_id']} p{item['page']['pdf_page']}"} for item in selected]
        return selected

    def write(self, question: str, passages: list[dict]) -> list[dict]:
        """OpenScholar's cited answer from the numbered passages, split into sentences; each is checked with
        MiniCheck against the passages it cites, and a sentence without a valid citation is dropped."""
        references = "".join(f"[{number}] Title: {item['page']['title']} Text: {item['text']}\n" for number, item in enumerate(passages, 1))
        if self.release_chat_gpu:
            self.release_chat_gpu()  # so OpenScholar fits on the GPU instead of being split with the CPU
        try:
            response = self.client.generate(
                model=config.research_model, raw=True, stream=False,
                prompt=LLAMA_PROMPT.format(instruction=ANSWER_INSTRUCTION, references=references, question=question),
                options={**self.options, "num_predict": config.research_answer_tokens,
                         "num_ctx": config.research_context_tokens, "stop": ["<|eot_id|>"]},
            )
            answer = re.sub(r"\[Response_(?:Start|End)\]", "", response.response or "").strip()
        except MODEL_ERRORS:
            answer = ""
        self.log.append({"step": "answer", "question": question, "text": answer})
        paragraphs = []
        for block in re.split(r"\n\s*\n", answer):
            sentences = []
            for sentence in nltk.sent_tokenize(" ".join(block.split())):
                numbers = dict.fromkeys(int(number) for group in re.findall(r"\[([\d,\s]+)\]", sentence) for number in re.findall(r"\d+", group))
                cited = [passages[number - 1] for number in numbers if 1 <= number <= len(passages)]
                text, support = checked_examples(" ".join(CITATION.sub("", sentence).split()), [*cited, *passages])
                if text and cited:  # the passages behind a kept example are cited too
                    evidence = [*cited, *(item for item in support if item not in cited)]
                    sentences.append({"text": text, "evidence": evidence, "source": " ".join(item["text"] for item in evidence)})
            if sentences:
                paragraphs.append({"sentences": sentences})
        claims = [sentence for paragraph in paragraphs for sentence in paragraph["sentences"]]
        for claim, ok in zip(claims, supported([claim["source"] for claim in claims], [claim["text"] for claim in claims])):
            claim["supported"] = ok
        return paragraphs

    def readable(self, topic: str, paragraphs: list[dict], query: str) -> list[dict]:
        """Rank the supported sentences, rewrite each in plain words, arrange them and polish the paragraphs, then
        fix study labels and abbreviations. A rewrite that fails its checks keeps the earlier text."""
        findings = []
        for position, sentence in enumerate(s for paragraph in paragraphs for s in paragraph["sentences"] if s["supported"]):
            text = CONNECTOR.sub("", sentence["text"])  # sentences are reordered
            findings.append({**sentence, "text": text[:1].upper() + text[1:], "position": position})
        findings = self.prioritize(findings, query)
        try:
            self.client.generate(model=config.research_model, keep_alive=0)  # free OpenScholar's GPU memory
        except MODEL_ERRORS:
            pass
        findings = self.use_rewrites("rephrase", findings, [
            self.ask_chat(REPHRASE_INSTRUCTION.format(sentence=item["text"], source=item["source"])) for item in findings
        ])
        groups = self.arrange(findings)
        numbered = [item for group in groups for item in group]  # polish: all sentences in one call, numbered
        number = iter(range(1, len(numbered) + 1))
        listed = "\n\n".join("\n".join(f"{next(number)}. {item['text']}" for item in group) for group in groups)
        schema = {"type": "object", "required": ["sentences"], "properties": {"sentences": {
            "type": "array", "minItems": len(numbered), "maxItems": len(numbered), "items": {"type": "string"}}}}
        try:
            polished = json.loads(self.ask_chat(POLISH_INSTRUCTION.format(topic=topic, sentences=listed), schema, tokens=1200))["sentences"]
        except (ValueError, KeyError, TypeError):
            polished = []
        if len(polished) == len(numbered):
            numbered = self.use_rewrites("polish", numbered, polished)
        else:
            self.log.append({"step": "polish", "result": "failed"})
        fixed = iter(fix_abbreviations([{**item, "text": without_attribution(item["text"])} for item in numbered]))
        shown = []
        for group in groups:
            sentences = [{**item, "supported": True} for _ in group if (item := next(fixed)) is not None]
            if sentences:
                shown.append({"sentences": sentences})
        return shown

    def prioritize(self, findings: list[dict], query: str) -> list[dict]:
        """Rank the findings by relevance; drop youth and clinical findings, off-topic ones and any a more relevant
        one already states; keep the best few, always with a coaching finding when there is one."""
        for item, score in zip(findings, relevance(query, [item["text"] for item in findings])):
            item["relevance"] = round(score, 2)
        adult = [item for item in findings if not YOUTH.search(item["text"]) and not CLINICAL.search(item["text"])] or findings
        best = max(item["relevance"] for item in adult)
        kept = []
        for item in sorted((item for item in adult if item["relevance"] >= best - RELEVANCE_RANGE), key=lambda item: -item["relevance"]):
            if not kept or not supported([" ".join(other["text"] for other in kept)], [item["text"]])[0]:
                kept.append(item)
        selected = kept[:FINDINGS_SHOWN]
        coaching = [item for item in adult if COACHING_WORDS.search(item["text"])]
        if coaching and not any(COACHING_WORDS.search(item["text"]) for item in selected):
            selected = [*selected[:FINDINGS_SHOWN - 1], max(coaching, key=lambda item: item["relevance"])]
        self.log.append({"step": "prioritize", "result": f"{len(selected)} of {len(findings)} findings kept",
                         "scores": [(item["relevance"], item["text"][:70]) for item in sorted(findings, key=lambda item: -item["relevance"])]})
        return selected

    def arrange(self, findings: list[dict]) -> list[list[dict]]:
        """Research on the movement first, coaching advice second; within each, papers by their most relevant
        finding and each paper's sentences in OpenScholar's order. A sentence that refers back is kept only right
        after the sentence it followed."""
        paragraphs = []
        for coaching in (False, True):
            papers = {}
            for item in findings:
                if bool(COACHING_WORDS.search(item["text"])) == coaching:
                    papers.setdefault(frozenset(part["page"]["source_id"] for part in item["evidence"]), []).append(item)
            ordered = [item for items in sorted(papers.values(), key=lambda items: -max(item["relevance"] for item in items))
                       for item in sorted(items, key=lambda item: item["position"])]
            sentences = [item for index, item in enumerate(ordered) if not REFERS_BACK.search(item["text"])
                         or (index and ordered[index - 1]["position"] == item["position"] - 1)]
            if sentences:
                paragraphs.append(sentences)
        self.log.append({"step": "arrangement", "result": f"{sum(map(len, paragraphs))} of {len(findings)} findings kept"})
        return paragraphs or [findings]

    def use_rewrites(self, step: str, findings: list[dict], rewrites: list[str]) -> list[dict]:
        """Keep the original finding and its details. Rephrasing may explain terminology from its source;
        polishing must preserve the information already stated."""
        rewrites = [" ".join(CITATION.sub("", re.sub(r"^\d+\.\s+", "", text)).split()).strip('"') or item["text"]  # an empty reply keeps the original
                    for item, text in zip(findings, rewrites)]
        originals, count = [item["text"] for item in findings], len(findings)
        checks = supported([*(item["source"] for item in findings), *originals, *rewrites], [*rewrites, *rewrites, *originals])
        keep = [
            checks[index] and (step == "rephrase" or checks[count + index]) and checks[2 * count + index]
            and keeps_details(item["text"], rewrite)
            and checked_examples(rewrite, item["evidence"])[0] == rewrite
            for index, (item, rewrite) in enumerate(zip(findings, rewrites))
        ]
        self.log.append({"step": step, "result": f"{sum(keep)} of {count} rewrites kept", "rewrites": rewrites})
        return [{**item, "text": rewrite if ok else item["text"]} for item, rewrite, ok in zip(findings, rewrites, keep)]

    def ask_chat(self, content: str, schema: dict | None = None, tokens: int = 300) -> str:
        """The chat model's reply, or '' if the model is unavailable."""
        try:
            response = self.client.chat(
                model=config.agent_model, think=False, stream=False, format=schema,
                messages=[{"role": "user", "content": content}], options={**self.options, "num_predict": tokens},
            )
        except MODEL_ERRORS:
            return ""
        return (response.message.content or "").strip()


def measurement_meaning(title: str, topic: str) -> str:
    """Search words for an observation: the first sentence of each measurement definition its title names.
    This finds papers the measurement name alone misses."""
    lowered = title.lower()
    others = {word for movement in SUPPORTED_MOVEMENTS for word in movement.split("_")} - set(topic.lower().split())
    context = set(re.findall(r"[a-z]{4,}", f"{lowered} {topic.lower()}"))
    candidates = {}
    for order, definitions in enumerate((POSTURE_DEFINITIONS, METRIC_DEFINITIONS)):  # event measurements fit any movement
        for definition in definitions.values():
            general = re.sub(r"^(?:left|right) ", "", definition["display_name"].lower())  # 'knee bend' for both sides
            text = definition["definition"].split(". ")[0].rstrip(".") + "."
            words = set(re.findall(r"[a-z]+", text.lower()))
            if general in lowered and not others & words:  # skip definitions about another movement
                candidates.setdefault(general, []).append((-len(context & words), order, text))
    matches = {name: min(options)[2] for name, options in candidates.items()}  # most words shared with the title
    return " ".join(text for name, text in matches.items()  # 'average knee bend' only, not also 'knee bend'
                    if not any(name != other and name in other for other in matches))
