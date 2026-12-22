"""Score and check text against its sources: OpenScholar's reranker, MiniCheck, page passages, and the checks
MiniCheck misses. Used by the research context and the chat's answer checks."""

import re
from functools import lru_cache
from unittest.mock import patch

import nltk
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from settings import config


CHUNK_CHARACTERS = 1200  # passage size
SUPPORT_THRESHOLD = 0.5  # MiniCheck probability for a sentence to count as supported
ABBREVIATION = r"[A-Z][A-Za-z]*[A-Z][A-Za-z0-9]*"
EXAMPLE = re.compile(  # an example or explanation: '(e.g., X)', '(X)' or ', such as X,'
    r"(?P<head>(?:[A-Za-z-]+\s+){0,2}[A-Za-z-]+)(?:\s*\((?:e\.g\.|i\.e\.|such as|for example)?,?\s*(?P<bracket>[^()]{2,80})\)"
    r"|(?P<lead>\s*,)?\s+(?:such as|e\.g\.|for example|for instance),?\s+(?P<inline>(?:[^,.;()]{2,40}?,\s+)*[^,.;()]{2,40}?,?\s+(?:and|or)\s+[^,.;()]{2,40}?|[^,.;()]{3,60}?)"
    r"(?=\s+(?:rather|instead|which|that|to|because|while|whereas|compared|than)\b|[,.;()]|$)(?P<trail>,)?)"
)
EXAMPLE_FILLER = {word.rstrip("s")[:5] for word in (  # word stems; the direction of a change is MiniCheck's job
    "the", "and", "for", "such", "example", "more", "less", "further", "very", "their", "its", "this", "that", "with", "from",
    "away", "improved", "better", "greater", "higher", "lower", "increased", "reduced", "enhanced")}


@lru_cache(maxsize=1)
def load_reranker():
    """OpenScholar's reranker, on the CPU so it does not compete for GPU memory."""
    model = AutoModelForSequenceClassification.from_pretrained(config.reranker_model).eval()
    return AutoTokenizer.from_pretrained(config.reranker_tokenizer), model


@lru_cache(maxsize=1)
def load_checker():
    """MiniCheck, on the CPU: it places the model itself and splits it across devices when the GPU is full."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    from minicheck import inference
    from minicheck.minicheck import MiniCheck

    load = inference.AutoModelForSeq2SeqLM.from_pretrained
    with patch.object(inference.AutoModelForSeq2SeqLM, "from_pretrained",
                      lambda *args, **kwargs: load(*args, **{**kwargs, "device_map": "cpu"})):
        return MiniCheck(model_name=config.checker_model)


def relevance(query: str, texts: list[str]) -> list[float]:
    """Reranker score of each text for the query."""
    tokenizer, model = load_reranker()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch = texts[start:start + 16]
            inputs = tokenizer([query] * len(batch), batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            scores += model(**inputs).logits.squeeze(-1).tolist()
    return scores


def supported(docs: list[str], claims: list[str]) -> list[bool]:
    """Whether MiniCheck finds each claim supported by its document."""
    if not claims:
        return []
    _, probabilities, _, _ = load_checker().score(docs=docs, claims=claims)
    return [probability >= SUPPORT_THRESHOLD for probability in probabilities]


def page_chunks(page: dict) -> list[str]:
    """Split a page into paragraph-sized passages, skipping fragments and reference lists. Each table row
    becomes its cells joined as text ("Volume: about 10 sets ..."), since guidelines are often given in tables."""
    rows = []
    for line in page["text"].splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")] if line.count("|") >= 2 else None
        if cells is None:
            rows.append(line)
        elif not all(re.fullmatch(r":?-*:?", cell) for cell in cells):  # skip the |---|---| divider
            rows.append(re.sub(r"(?<![.!?])$", ".", ": ".join(cell for cell in cells if cell)))
    chunks, current = [], ""
    for piece in (" ".join(piece.split()) for piece in re.split(r"\n\s*\n|\n(?=#)", "\n".join(rows))):
        if len(piece) < 40:
            continue
        if current and len(current) + len(piece) > CHUNK_CHARACTERS:
            chunks.append(current)
            current = ""
        current = f"{current} {piece}".strip()
    sized = []
    for chunk in [*chunks, current] if current else chunks:
        while len(chunk) > CHUNK_CHARACTERS * 1.5:  # split very long paragraphs at a sentence end
            cut = chunk.rfind(". ", 0, CHUNK_CHARACTERS) + 1 or CHUNK_CHARACTERS
            sized.append(chunk[:cut].strip())
            chunk = chunk[cut:].strip()
        sized.append(chunk)
    return [
        chunk for chunk in sized if len(chunk) >= 200 and not (
            len(re.findall(r"\b(?:19|20)\d{2}\b", chunk)) >= 5
            and len(re.findall(r"\bet al\b|\bdoi\b|\b\d+\s*:\s*\d+", chunk, re.I)) >= 3
        )
    ]


def checked_examples(text: str, passages: list[dict]) -> tuple[str, list[dict]]:
    """MiniCheck judges a sentence as a whole and can pass an example the sources never give, such as 'proximal
    segments (e.g., the upper body)'. Each example is kept only if a passage's page has its words near the term
    it explains. An unsupported bracketed example or list item is removed; a sentence whose 'such as' examples are
    all unsupported is dropped (returns ''), since they often carry its meaning. Also returns the passages that
    support kept examples."""
    stems = lambda words: {word.lower().rstrip("s")[:5] for word in re.findall(r"[A-Za-z]{3,}", words)} - EXAMPLE_FILLER  # noqa: E731
    pages = [(passage, [word.lower().rstrip("s")[:5] for word in re.findall(r"[A-Za-z]{3,}", passage["page"]["text"])]) for passage in passages]
    support, dropped = [], []

    def check(match: re.Match) -> str:
        example = match["bracket"] or match["inline"]
        if re.fullmatch(ABBREVIATION, example.strip()) or not stems(example):
            return match[0]  # abbreviations are checked later; numbers need no check
        heads, items, kept = stems(match["head"]), [item for item in re.split(r",\s*|\s+(?:and|or)\s+", example) if item.strip()], []
        for item in items:
            need = stems(item)
            source = next((passage for passage, words in pages if any(  # the item's words within 15 words of the term
                word in heads and need <= set(words[max(0, index - 15):index + 16]) for index, word in enumerate(words))), None)
            if source:
                kept.append(item)
                support.append(source)
        if len(kept) == len(items):
            return match[0]
        if kept:
            joined = ", ".join(kept[:-1]) + f" {'or' if ' or ' in example else 'and'} {kept[-1]}" if len(kept) > 1 else kept[0]
            return match[0].replace(example, joined)
        dropped.extend([] if match["bracket"] else [example])
        return match["head"]

    text = re.sub(r"\s+,", ",", EXAMPLE.sub(check, text))
    return "" if dropped else text, list({id(passage): passage for passage in support}.values())


def keeps_details(original: str, rewrite: str) -> bool:
    """What MiniCheck misses: a rewrite must keep every abbreviation and number and contain no broken words,
    such as 'flex,' for 'flexion'."""
    for pattern in (rf"\b{ABBREVIATION}\b", r"\d+(?:[.,]\d+)?"):
        if not set(re.findall(pattern, original)) <= set(re.findall(pattern, rewrite)):
            return False
    before = set(re.findall(r"[a-z]+", original.lower()))
    return not re.search(r"[a-z],[a-z]", rewrite) and not any(
        word not in before and any(full.startswith(word) and len(full) > len(word) for full in before)
        for word in re.findall(r"([a-z]{3,}),", rewrite.lower())
    )
