"""Queue extracted pages for visual review and keep the manual page decisions in step with the extraction."""

import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

from jinja2 import Environment, FileSystemLoader, select_autoescape
from pypdfium2 import PdfDocument

from agent.knowledge.library import DAMAGED_CHARACTERS, SHORT_PAGE_LENGTH, SUSPECT_GLYPHS
from settings import config


# Shown on the review page for each extraction warning.
WARNING_DESCRIPTIONS = {
    "empty_page": "No text was extracted. Check whether the page is blank or contains visual content.",
    "short_page": "Little text was extracted. Check for a cover, divider, figure or missing body text.",
    "replacement_characters": "An unreadable glyph was replaced. Check whether a scientific symbol was lost.",
    "control_characters": "Non-printable characters were extracted. Check for logos or damaged equations.",
    "suspect_math_glyphs": "Possible PDF font substitution in inline math. Compare symbols with the PDF.",
    "long_formula": "A long equation may contain surrounding text or damaged symbols. Compare it with the PDF.",
    "incomplete_formula": "An equation has unmatched delimiters or environments. Compare it with the PDF.",
}


def pending_pages(document: dict) -> list[dict]:
    """A fresh, undecided review entry for every page of an extracted document."""
    return [{
        "page": page["page"],
        "text_sha256": hashlib.sha256(page["text"].encode("utf-8")).hexdigest(),
        "status": "pending",
        "note": "",
        "exclude": [],
    } for page in document["pages"]]


def update_decisions(report_path: Path, destination: Path) -> None:
    """Create the decisions file, or add new documents and refresh pending pages whose text changed."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    extracted = [
        json.loads(Path(result["file"]).read_text(encoding="utf-8"))
        for result in report["documents"] if result["status"] == "extracted"
    ]
    if not destination.exists():
        documents = [
            {"source_id": document["source_id"], "pdf_sha256": document["pdf_sha256"], "hold": False, "pages": pending_pages(document)}
            for document in extracted
        ]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"schema_version": "1.0.0", "documents": documents}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return

    decisions = json.loads(destination.read_text(encoding="utf-8"))
    existing = {document["source_id"]: document for document in decisions["documents"]}
    if len(existing) != len(decisions["documents"]):
        raise ValueError("Duplicate source IDs in existing decisions.")
    changed = False
    for document in extracted:
        source_id = document["source_id"]
        review = existing.get(source_id)
        if review is None:
            decisions["documents"].append({"source_id": source_id, "pdf_sha256": document["pdf_sha256"], "hold": False, "pages": pending_pages(document)})
            changed = True
            continue
        if review["pdf_sha256"] != document["pdf_sha256"]:
            raise ValueError(f"Stale decisions for {source_id}.")
        if "hold" not in review:
            review["hold"] = False
            changed = True
        pages = {page["page"]: page for page in review["pages"]}
        if len(pages) != len(review["pages"]):
            raise ValueError(f"Duplicate review pages for {source_id}.")
        # Different page numbers: start over, unless that would lose manual decisions.
        if set(pages) != {page["page"] for page in document["pages"]}:
            if any(page["status"] != "pending" or page["note"] or page["exclude"] for page in review["pages"]):
                raise ValueError(f"Review pages differ from the PDF for {source_id}; preserve manual decisions.")
            review["pages"] = pending_pages(document)
            changed = True
            continue
        for page in document["pages"]:
            decision = pages[page["page"]]
            digest = hashlib.sha256(page["text"].encode("utf-8")).hexdigest()
            if decision["text_sha256"] == digest:
                continue
            if decision["status"] != "pending" or (decision["note"] and not decision["exclude"]) or any(page["text"].count(passage) != 1 for passage in decision["exclude"]):
                raise ValueError(f"Reviewed text changed for {source_id}, page {page['page']}; inspect it before replacing its decision.")
            decision["text_sha256"] = digest
            changed = True
    if changed:
        destination.write_text(json.dumps(decisions, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def review_knowledge(report_path: Path, review_dir: Path) -> dict:
    """Build a visual inspection queue without changing extracted text or approving pages."""
    from rapidocr import EngineType, RapidOCR

    # Load extraction results and source metadata without rerunning extraction.
    environment = Environment(loader=FileSystemLoader(Path(__file__).parent / "templates"), autoescape=select_autoescape(["html"]))
    template = environment.get_template("knowledge_review.html")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    catalogue = json.loads(Path(report["catalogue"]).read_text(encoding="utf-8"))
    update_decisions(report_path, review_dir / "decisions.json")
    sources = {source["id"]: source for source in catalogue["sources"]}
    previews = review_dir / "previews"
    previews.mkdir(parents=True, exist_ok=True)
    summary = {"documents": 0, "flagged_pages": 0, "sample_pages": 0, "preview_failures": 0}
    documents = []
    ocr = None

    # Include every flagged page and a substantial unflagged middle-page sample per document.
    for result in report["documents"]:
        source = sources[result["source_id"]]
        review = {"source_id": source["id"], "title": source["title"], "status": result["status"], "pages": []}
        documents.append(review)
        if result["status"] != "extracted":
            review["reason"] = result.get("reason", result["status"])
            continue
        document = json.loads(Path(result["file"]).read_text(encoding="utf-8"))
        pdf = config.project_root / document["pdf"]
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if digest != document["pdf_sha256"] or digest != source["download"]["sha256"]:
            raise ValueError(f"PDF or extraction is stale for {source['id']}; rerun extraction after checking the catalogue.")
        pages = document["pages"]
        selected = [page for page in pages if page["warnings"]]
        candidates = [page for page in pages if not page["warnings"] and len(page["text"]) >= SHORT_PAGE_LENGTH]
        sample = min(candidates, key=lambda page: abs(page["page"] - (len(pages) + 1) / 2)) if candidates else None
        summary["flagged_pages"] += len(selected)
        if sample is not None:
            selected.append(sample)
            summary["sample_pages"] += 1
        summary["documents"] += 1
        review["total_pages"] = len(pages)

        # Render only review pages from the original PDF, at the previous preview size.
        with PdfDocument(pdf) as pdf_document:
            for page in sorted(selected, key=lambda item: item["page"]):
                number = page["page"]
                image_path = previews / f"{source['id']}-page-{number}.png"
                image_url = None
                preview_error = None
                ocr_image_url = None
                ocr_text = None
                ocr_error = None
                try:
                    pdf_page = pdf_document.get_page(number - 1)
                    try:
                        width, height = pdf_page.get_size()
                        scale = 1800 / max(width, height)
                        bitmap = pdf_page.render(scale=scale)
                        try:
                            image = bitmap.to_pil()
                            image.save(image_path)
                        finally:
                            bitmap.close()
                        if "suspect_math_glyphs" in page["warnings"]:
                            # Find the damaged glyph in the PDF text layer and OCR only its line.
                            text_page = pdf_page.get_textpage()
                            try:
                                match = None
                                for glyph in SUSPECT_GLYPHS:
                                    searcher = text_page.search(glyph)
                                    try:
                                        match = searcher.get_next()
                                    finally:
                                        searcher.close()
                                    if match:
                                        break
                                if match:
                                    left, bottom, right, top = text_page.get_charbox(match[0])
                                    crop = image.crop((
                                        max(0, int((left - 180) * scale)),
                                        max(0, int((height - top - 12) * scale)),
                                        min(image.width, int((right + 180) * scale)),
                                        min(image.height, int((height - bottom + 12) * scale)),
                                    ))
                                    crop_path = previews / f"{source['id']}-page-{number}-ocr.png"
                                    crop.save(crop_path)
                                    ocr_image_url = quote(os.path.relpath(crop_path, review_dir))
                                    try:
                                        if ocr is None:
                                            ocr = RapidOCR(params={
                                                "Det.engine_type": EngineType.TORCH,
                                                "Cls.engine_type": EngineType.TORCH,
                                                "Rec.engine_type": EngineType.TORCH,
                                            })
                                        ocr_text = " ".join(ocr(crop).txts or [])
                                    except (ImportError, OSError, RuntimeError, ValueError) as exc:
                                        ocr_error = str(exc)
                                else:
                                    ocr_error = "Could not locate the suspicious glyph on the PDF page."
                            finally:
                                text_page.close()
                    finally:
                        pdf_page.close()
                    image_url = quote(os.path.relpath(image_path, review_dir))
                except (OSError, RuntimeError, ValueError) as exc:
                    summary["preview_failures"] += 1
                    preview_error = str(exc)

                # Highlight damaged glyphs without changing the extracted Markdown.
                parts = [{"text": part, "code": f"U+{ord(part):04X}" if re.fullmatch(DAMAGED_CHARACTERS, part) else None} for part in re.split(f"({DAMAGED_CHARACTERS})", page["text"]) if part]
                review["pages"].append({
                    "page": number,
                    "flagged": bool(page["warnings"]),
                    "warnings": " ".join(WARNING_DESCRIPTIONS[warning] for warning in page["warnings"]),
                    "image_url": image_url,
                    "preview_error": preview_error,
                    "ocr_image_url": ocr_image_url,
                    "ocr_text": ocr_text,
                    "ocr_error": ocr_error,
                    "pdf_url": quote(os.path.relpath(pdf, review_dir)) + f"#page={number}",
                    "text_parts": parts,
                })
        print(f"Review prepared: {source['id']} ({len(selected)} review pages, {len(pages)} total pages)")

    # Write one offline review page; decisions and scientific corrections remain manual.
    content = template.render(summary=summary, documents=documents)
    (review_dir / "index.html").write_text(content, encoding="utf-8")
    return summary
