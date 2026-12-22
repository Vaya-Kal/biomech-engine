"""Search indexed papers by page image and text, then return cited Docling pages."""

import gc
import json
import logging
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from functools import lru_cache
from threading import RLock

import numpy as np
import torch
from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
from huggingface_hub import snapshot_download

from settings import config


INDEX_PATH = config.project_root / "data/knowledge/index.sqlite"
CATALOGUE_PATH = config.project_root / "data/knowledge/sources.json"
VISUAL_SEARCH_LOCK = RLock()
STOP_WORDS = {
    "about", "and", "are", "between", "both", "can", "does", "during", "for", "from", "how", "into", "same",
    "its", "the", "their", "this", "what", "when", "where", "which", "with", "would",
}


@lru_cache(maxsize=1)
def load_colqwen():
    """Keep the query model in memory across searches in this process."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    model = ColQwen2_5.from_pretrained(config.knowledge_model, torch_dtype=dtype, device_map=device).eval()
    processor_path = snapshot_download(config.knowledge_model, allow_patterns=["*.json", "*.jinja", "*.txt"])
    processor = ColQwen2_5_Processor.from_pretrained(processor_path)
    processor.query_prefix = "Query: "
    return model, processor


def release_knowledge_gpu() -> bool:
    """Unload the cached GPU search model after a memory failure."""
    with VISUAL_SEARCH_LOCK:
        if not torch.cuda.is_initialized() or not load_colqwen.cache_info().currsize:
            return False
        load_colqwen.cache_clear()
        gc.collect()
        torch.cuda.empty_cache()
        return True


def source_filter(sources: list[str] | None) -> tuple[str, list[str]]:
    """SQL condition and parameters that limit pages to the given sources."""
    if sources is None:
        return "", []
    return f" AND pages.source_id IN ({', '.join('?' * len(sources)) or 'NULL'})", list(sources)


def rank_visual_pages(connection: sqlite3.Connection, query: str, sources: list[str] | None = None) -> list[int]:
    """Encode the query and rank the saved page image embeddings."""
    model, processor = load_colqwen()
    with torch.inference_mode():
        inputs = processor.process_queries([query]).to(model.device)
        score_dtype = torch.float16 if model.device.type == "cuda" else torch.float32
        query_vector = model(**inputs)[0].to(dtype=score_dtype, device="cpu")
    visual_scores = []
    condition, parameters = source_filter(sources)
    cursor = connection.execute(
        f"SELECT id, embedding, tokens, dimensions FROM pages WHERE 1 = 1{condition}", parameters,
    )
    while batch := cursor.fetchmany(8):
        vectors = [
            torch.tensor(np.frombuffer(blob, dtype=np.float16).reshape(tokens, dimensions), dtype=score_dtype)
            for _, blob, tokens, dimensions in batch
        ]
        scores = processor.score_multi_vector([query_vector], vectors, batch_size=8, device=model.device)[0]
        visual_scores.extend((row[0], float(score)) for row, score in zip(batch, scores))
    ranked = sorted(visual_scores, key=lambda item: item[1], reverse=True)
    return [row_id for row_id, _ in ranked[:config.retrieval_candidates]]


def visual_search(
    connection: sqlite3.Connection, query: str, release_chat_gpu: Callable[[], bool] | None,
    sources: list[str] | None = None,
) -> list[int]:
    """Retry once if an idle chat model can make room for visual search."""
    with VISUAL_SEARCH_LOCK:
        try:
            return rank_visual_pages(connection, query, sources)
        except torch.cuda.OutOfMemoryError:
            pass

        # Leave the exception handler before retrying so failed tensors can be freed.
        visual_ids = []
        try:
            if release_chat_gpu and release_chat_gpu():
                torch.cuda.empty_cache()
                try:
                    visual_ids = rank_visual_pages(connection, query, sources)
                except torch.cuda.OutOfMemoryError:
                    pass
        finally:
            # The two models did not fit together, so leave room for chat to resume.
            if not release_knowledge_gpu():
                torch.cuda.empty_cache()
        if not visual_ids:
            logging.getLogger(__name__).warning("Insufficient GPU memory for visual retrieval. Using keyword search.")
        return visual_ids


def search_knowledge(
    query: str, exclude: set[tuple[str, int]] | None = None,
    *, release_chat_gpu: Callable[[], bool] | None = None, categories: tuple[str, ...] | None = None,
    limit: int | None = None,
) -> dict:
    """Fuse ColQwen and keyword rankings, with at most two pages per source.

    With categories, only papers whose catalogue category is listed are searched. limit overrides the number
    of pages returned.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query must be non-empty text.")
    if not INDEX_PATH.exists():
        raise ValueError("Knowledge index is unavailable; run agent.knowledge.indexing after extraction and review.")

    with closing(sqlite3.connect(INDEX_PATH.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        status = connection.execute("SELECT value FROM settings WHERE key = 'complete'").fetchone()
        model_id = connection.execute("SELECT value FROM settings WHERE key = 'model'").fetchone()
        if status != ("1",) or model_id != (config.knowledge_model,):
            raise ValueError("Knowledge index is incomplete or uses a different model; finish agent.knowledge.indexing first.")

        # Rank text pages with SQLite's keyword index.
        terms = [
            term for term in dict.fromkeys(re.findall(r"[a-z][a-z0-9]*", query.lower()))
            if len(term) >= 3 and term not in STOP_WORDS
        ]
        # Filter before ranking so excluded papers don't use up the candidate slots.
        sources = None if categories is None else [  # the catalogue's sources in these categories
            source["id"] for source in json.loads(CATALOGUE_PATH.read_text())["sources"] if source.get("category") in categories
        ]
        condition, parameters = source_filter(sources)
        keyword_ids = []
        if terms:
            match = " OR ".join(f'"{term}"' for term in terms)
            keyword_ids = [row[0] for row in connection.execute(
                "SELECT page_search.rowid FROM page_search JOIN pages ON pages.id = page_search.rowid "
                f"WHERE page_search MATCH ?{condition} ORDER BY bm25(page_search) LIMIT ?",
                (match, *parameters, config.retrieval_candidates),
            )]

        visual_ids = visual_search(connection, query, release_chat_gpu, sources)

        # Combine independent ranks so either visual or textual matches can surface.
        ranks = {}
        for ids in (visual_ids, keyword_ids):
            for position, row_id in enumerate(ids, start=1):
                ranks[row_id] = ranks.get(row_id, 0.0) + 1 / (60 + position)

        results = []
        excluded = exclude or set()
        source_counts = {}
        for row_id in sorted(ranks, key=ranks.get, reverse=True):
            source_id, page, review_status, text, raw_metadata = connection.execute(
                "SELECT p.source_id, p.page, p.review_status, p.text, s.metadata "
                "FROM pages p JOIN sources s ON s.source_id = p.source_id WHERE p.id = ?",
                (row_id,),
            ).fetchone()
            if (source_id, page) in excluded or source_counts.get(source_id, 0) >= config.retrieval_per_source:
                continue
            metadata = json.loads(raw_metadata)
            results.append({
                "source_id": source_id,
                "title": metadata["title"],
                "authors": metadata["authors"],
                "year": metadata["year"],
                "doi": metadata["doi"],
                "url": metadata["url"],
                "pdf_page": page,
                "review_status": review_status,
                "citation": f"[{source_id}, PDF p. {page}]({metadata['url']})",
                "text": text,
            })
            source_counts[source_id] = source_counts.get(source_id, 0) + 1
            if len(results) == (limit or config.retrieval_results):
                break
    return {"query": query, "results": results}
