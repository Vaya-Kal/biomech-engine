"""Build a reusable page index from reviewed Docling text and ColQwen PDF embeddings."""

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import torch
from pypdfium2 import PdfDocument

from agent.knowledge.preparation import prepare_knowledge
from agent.knowledge.retrieval import load_colqwen
from settings import config


def build_index(report_path: Path, decisions_path: Path, index_path: Path) -> None:
    """Resume page indexing when inputs match; rebuild when they change."""
    # Apply review holds and passage filters before selecting PDF pages.
    prepared = prepare_knowledge(report_path, decisions_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    catalogue = json.loads(Path(report["catalogue"]).read_text(encoding="utf-8"))
    sources = {source["id"]: source for source in catalogue["sources"]}
    documents = [document for document in prepared["documents"] if document["pages"]]
    page_count = sum(len(document["pages"]) for document in documents)
    if not page_count:
        raise ValueError("No eligible pages to index; check the extraction and review decisions.")

    # Fingerprint the exact text, page decisions, source citations and model.
    citation_fields = ("title", "authors", "year", "doi", "url", "license")
    citations = {
        document["source_id"]: {key: sources[document["source_id"]][key] for key in citation_fields}
        for document in documents
    }
    payload = {"model": config.knowledge_model, "documents": documents, "citations": citations}
    fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(index_path) as connection:
        # Create tables for source details, page embeddings, text search, and build status.
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sources (source_id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pages (
                id INTEGER PRIMARY KEY,
                source_id TEXT NOT NULL,
                page INTEGER NOT NULL,
                review_status TEXT NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB NOT NULL,
                tokens INTEGER NOT NULL,
                dimensions INTEGER NOT NULL,
                UNIQUE(source_id, page)
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS page_search USING fts5(text);
        """)
        previous = connection.execute("SELECT value FROM settings WHERE key = 'fingerprint'").fetchone()
        if previous is None or previous[0] != fingerprint:
            # A changed corpus or model invalidates the saved vectors and text search rows.
            with connection:
                connection.execute("DELETE FROM page_search")
                connection.execute("DELETE FROM pages")
                connection.execute("DELETE FROM sources")
                connection.execute("DELETE FROM settings")
                connection.execute("INSERT INTO settings VALUES ('fingerprint', ?)", (fingerprint,))
                connection.execute("INSERT INTO settings VALUES ('model', ?)", (config.knowledge_model,))
                connection.execute("INSERT INTO settings VALUES ('complete', '0')")
                connection.executemany("INSERT INTO sources VALUES (?, ?)", [
                    (source_id, json.dumps(metadata, ensure_ascii=False)) for source_id, metadata in citations.items()
                ])
        elif connection.execute("SELECT value FROM settings WHERE key = 'complete'").fetchone() == ("1",):
            print(f"Index already complete: {page_count} pages in {index_path}")
            return

        existing = set(connection.execute("SELECT source_id, page FROM pages"))
        remaining = page_count - len(existing)
        print(f"Indexing {remaining} of {page_count} eligible pages into {index_path}", flush=True)
        if remaining:
            # Load the model only when page embeddings still need to be created.
            model, processor = load_colqwen()
            print(f"ColQwen device: {model.device.type}", flush=True)

            # Open each PDF and process only pages missing from the index.
            for document in documents:
                source_id = document["source_id"]
                pending = [page for page in document["pages"] if (source_id, page["page"]) not in existing]
                if not pending:
                    continue
                pdf = config.project_root / document["pdf"]
                with PdfDocument(pdf) as pdf_document:
                    for page in pending:
                        number = page["page"]
                        pdf_page = pdf_document.get_page(number - 1)
                        try:
                            width, height = pdf_page.get_size()
                            bitmap = pdf_page.render(scale=1800 / max(width, height))
                            try:
                                image = bitmap.to_pil().convert("RGB")
                            finally:
                                bitmap.close()
                        finally:
                            pdf_page.close()
                        # Turn the rendered page into ColQwen input and extract its embedding.
                        inputs = processor.process_images([image]).to(model.device)
                        with torch.inference_mode():
                            vectors = model(**inputs)[0].to(dtype=torch.float16, device="cpu").contiguous()
                        # Save the page text and embedding bytes together in the SQLite database.
                        text = "\n\n".join(page["segments"])
                        with connection:
                            cursor = connection.execute(
                                "INSERT INTO pages (source_id, page, review_status, text, embedding, tokens, dimensions) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (source_id, number, page["review_status"], text, vectors.numpy().tobytes(), *vectors.shape),
                            )
                            # Add the same text to SQLite's keyword search table.
                            connection.execute("INSERT INTO page_search (rowid, text) VALUES (?, ?)", (cursor.lastrowid, text))
                print(f"Indexed: {source_id} ({len(pending)} pages)", flush=True)

        # Query-time retrieval must ignore a partial index after an interruption.
        with connection:
            connection.execute("UPDATE settings SET value = '1' WHERE key = 'complete'")
        print(f"Index complete: {page_count} pages in {index_path}")


def main() -> None:
    """Build or resume the page index after knowledge extraction and review."""
    parser = argparse.ArgumentParser(description="Index eligible PDF pages with ColQwen and Docling text.")
    parser.add_argument("--report", type=Path, default=config.project_root / "data/knowledge/text/report.json")
    parser.add_argument("--decisions", type=Path, default=config.project_root / "data/knowledge/review/decisions.json")
    parser.add_argument("--index", type=Path, default=config.project_root / "data/knowledge/index.sqlite")
    args = parser.parse_args()
    build_index(args.report, args.decisions, args.index)


if __name__ == "__main__":
    main()
