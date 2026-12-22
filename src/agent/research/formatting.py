"""Make research findings readable and cited: remove study labels, correct and explain abbreviations, add
[source, PDF p. N] citations and number them with a reference list."""

import re

from agent.research.verification import ABBREVIATION


REPEAT_OVERLAP = 0.6  # share of words in common for a sentence to repeat an earlier one
PARAGRAPH_WORDS = 70  # start a new paragraph at a complete finding for readability
SMALL_WORDS = {"of", "the", "and", "a", "an", "in", "on", "to", "for"}  # words an abbreviation may skip
ATTRIBUTION = re.compile(  # a study label in front of a finding
    r"^(?:(?:A|An|The|One|This|Another)\s+(?:[\w-]+\s+){0,3}(?:review|study|meta-analysis|analysis|research|trial)"
    r"(?:\s+(?:of|on|in)\s+[^,]{1,60}?)?\s+(?:also\s+)?(?:found|showed|shows|reported|demonstrated|concluded|highlights|"
    r"highlighted|indicates|indicated|suggests|suggested|recommends|recommended)\s+that\s+)",
    re.I,
)


def without_attribution(text: str) -> str:
    """Remove a study label such as 'A systematic review of the squat found that', which can name the wrong kind
    of study; a hedge ('suggests that') becomes 'Research suggests that' unless the finding is hedged itself."""
    text = re.sub(r"^Coaches may suggest (?=\w+ing\b)", "Coaches may try ", text)
    match = ATTRIBUTION.match(text)
    stripped = text[match.end():] if match else ""
    if len(stripped.split()) < 5:
        return text
    if re.search(r"\b(?:suggest\w*|indicat\w*)\b", match.group(), re.I) and not re.search(
        r"\b(?:may|might|can|could|should|likely)\b", stripped
    ):
        return f"Research suggests that {stripped}"
    return stripped[0].upper() + stripped[1:]


def definition_start(text: str, abbreviation: str) -> int | None:
    """Find the preceding definition by matching abbreviation letters backwards, including within compound words."""
    letters = [letter.lower() for letter in abbreviation if letter.isupper()]
    if not letters:
        return None
    phrase = text.lower().rstrip()
    position = len(phrase)
    for index, letter in enumerate(reversed(letters)):
        position = phrase.rfind(letter, 0, position)
        if index == 0 and position >= 0 and " " in phrase[position:]:
            return None  # the abbreviation should end in the last word
        if index == len(letters) - 1:
            while position > 0 and phrase[position - 1].isalpha():
                position = phrase.rfind(letter, 0, position)
        if position < 0:
            return None
    if len(phrase[position:].split()) > len(letters) + 2:
        return None
    return position


def full_form(abbreviation: str, evidence: str, titles: str = "") -> str | None:
    """Resolve explicit definitions in the sources, including compound words; otherwise match source initials."""
    plural = abbreviation.endswith("s")
    base = abbreviation.removesuffix("s") if plural else abbreviation
    for match in re.finditer(rf"([A-Za-z][A-Za-z -]{{2,80}}?)\s*\({re.escape(base)}(s?)\)", evidence):
        phrase = match[1].strip()
        start = definition_start(phrase, base)
        if start is not None:
            full = phrase[start:].lower()
            if plural and not match[2]:
                full += "s"
            elif match[2] and not plural:
                full = full.removesuffix("s")
            return full
    letters = [letter.lower() for letter in abbreviation if letter.isupper()]
    words = re.findall(r"[a-z]+", f"{evidence} {titles}".lower())
    counts = {}
    for start in range(len(words) - len(letters) + 1):
        phrase = words[start:start + len(letters)]
        if [word[0] for word in phrase] == letters and all(len(word) > 2 and word not in SMALL_WORDS for word in phrase):
            counts[" ".join(phrase)] = counts.get(" ".join(phrase), 0) + 1
    common = max(counts, key=counts.get, default=None)
    return common if common and (counts[common] >= 2 or common in " ".join(re.findall(r"[a-z]+", titles.lower()))) else None


def fix_abbreviations(sentences: list[dict]) -> list[dict | None]:
    """Replace abbreviations with source-backed full terms. Omit a finding if its abbreviation cannot be resolved."""
    pages = [part["page"] for item in sentences for part in item["evidence"]]
    everything = " ".join(dict.fromkeys(page["text"] for page in pages))  # papers define an abbreviation once
    titles = " ".join(dict.fromkeys(page["title"] for page in pages))
    result = []
    for item in sentences:
        evidence = f"{item['source']} {everything}"
        text = item["text"]
        for match in reversed(list(re.finditer(rf"\(({ABBREVIATION})\)", text))):
            abbreviation = match[1]
            start = definition_start(text[:match.start()], abbreviation)
            if start is None:
                continue
            stated = text[start:match.start()].strip()
            correct = full_form(abbreviation, evidence, titles)
            if correct and stated.lower() != correct:
                text = f"{text[:start]}{correct} ({abbreviation}){text[match.end():]}"
            elif not correct and " ".join(re.findall(r"[a-z]+", stated.lower())) not in " ".join(re.findall(r"[a-z]+", evidence.lower())):
                text = f"{text[:start]}{abbreviation}{text[match.end():]}"  # a full form no source uses may be wrong
        for abbreviation in dict.fromkeys(re.findall(rf"\b({ABBREVIATION})\b", text)):
            full = full_form(abbreviation, evidence, titles)
            if not full:
                result.append(None)
                break
            text = re.sub(rf"({re.escape(full)})\s*\({re.escape(abbreviation)}\)", r"\1", text, flags=re.I)
            text = re.sub(rf"\b{re.escape(abbreviation)}\b", full, text)
        else:
            result.append({**item, "text": text[:1].upper() + text[1:]})
    return result


def cited_blocks(paragraphs: list[dict]) -> list[str]:
    """Separate paragraphs for runs of sentences from the same papers, with their citations, and break up long runs.
    A sentence that repeats an earlier one, as passages from different papers can, is left out."""
    words = lambda text: set(re.findall(r"[a-z0-9]{3,}", text.lower()))  # noqa: E731
    papers = lambda sentence: {part["page"]["source_id"] for part in sentence["evidence"]}  # noqa: E731
    shown, blocks = [], []
    for paragraph in paragraphs:
        sentences = []
        for sentence in paragraph["sentences"]:
            new = words(sentence["text"])
            if not any(new and old and len(new & old) / len(new | old) >= REPEAT_OVERLAP for old in map(words, shown)):
                sentences.append(sentence)
                shown.append(sentence["text"])
        parts, run = [], []
        for index, sentence in enumerate(sentences):
            run.append(sentence)
            if (index + 1 == len(sentences) or papers(sentences[index + 1]) != papers(sentence)
                or sum(len(item["text"].split()) for item in run) >= PARAGRAPH_WORDS):
                pages = dict.fromkeys((part["page"]["source_id"], part["page"]["pdf_page"]) for item in run for part in item["evidence"])
                parts.append(" ".join(item["text"] for item in run) + "".join(f" [{source}, PDF p. {page}]" for source, page in pages))
                run = []
        blocks.extend(parts)
    return blocks


def format_research_context(text: str, pages: list[dict]) -> str | None:
    """Number the cited papers in the text and list them as references."""
    available = {(page["source_id"], page["pdf_page"]): page for page in pages}
    papers = {}

    def number(match: re.Match) -> str:
        page = available.get((match.group(1), int(match.group(2))))
        if page is None:
            return ""
        papers.setdefault(page["source_id"], {"page": page, "pages": set()})["pages"].add(page["pdf_page"])
        return f" [{list(papers).index(page['source_id']) + 1}]({page['url']})"

    paragraph = re.sub(r" ?\[([\w-]+), PDF p\. (\d+)\]", number, text).strip()
    paragraph = re.sub(r"(\[\d+\]\([^)]+\))(?: \1)+", r"\1", paragraph)  # two pages of one paper: one number
    if not papers:
        return None
    references = "\n\n".join(
        f"[{index}] [{entry['page']['title']}]({entry['page']['url']}). {', '.join(entry['page']['authors'])} "
        f"({entry['page']['year']}), PDF p. {', '.join(map(str, sorted(entry['pages'])))}."
        for index, entry in enumerate(papers.values(), start=1)
    )
    return f"\n\n**Research Context**\n\n{paragraph}\n\n### References\n\n{references}"
