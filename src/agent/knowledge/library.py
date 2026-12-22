"""Download catalogued PDFs and extract their pages with Docling; the command line also builds the review page
(agent.knowledge.review) and checks the text prepared for search (agent.knowledge.preparation)."""

import argparse
import hashlib
import json
import os
import re
import shutil
from http.client import HTTPException
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from pypdfium2 import PdfDocument

from settings import config


SHORT_PAGE_LENGTH = 100
DAMAGED_CHARACTERS = r"[\ufffd\x00-\x08\x0b\x0e-\x1f]"
SUSPECT_GLYPHS = "¼þ"  # substituted by some PDF fonts for math symbols


def download_knowledge(catalogue: Path) -> int:
    """Download missing PDFs and keep only files that match the catalogue checksum."""
    sources = json.loads(catalogue.read_text(encoding="utf-8"))["sources"]
    raw_dir = (config.project_root / "data/knowledge/raw").resolve()
    downloaded = existing = failed = 0
    for source in sources:
        entry = source["download"]
        if entry["status"] != "downloaded" or not source["license"]["verified"]:
            continue
        try:
            pdf = (config.project_root / entry["file"]).resolve()
            if pdf.suffix.lower() != ".pdf" or not pdf.is_relative_to(raw_dir):
                raise ValueError("Expected a PDF path under data/knowledge/raw.")
            if pdf.exists():
                with pdf.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != entry["sha256"]:
                        raise ValueError("Existing PDF has a different checksum. Move it aside before retrying.")
                existing += 1
                continue

            # Verify the download before placing it at the catalogue path.
            if not entry["url"].startswith("https://"):
                raise ValueError("Expected an HTTPS download URL.")
            pdf.parent.mkdir(parents=True, exist_ok=True)
            print(f"Downloading: {source['id']}", flush=True)
            with TemporaryDirectory(dir=pdf.parent) as temp_dir:
                temporary_pdf = Path(temp_dir) / pdf.name
                with urlopen(entry["url"], timeout=60) as response, temporary_pdf.open("wb") as file:
                    shutil.copyfileobj(response, file)
                with temporary_pdf.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != entry["sha256"]:
                        raise ValueError("Download checksum differs from the catalogue.")
                os.link(temporary_pdf, pdf)
            downloaded += 1
        except (OSError, ValueError, HTTPException) as error:
            print(f"Failed: {source['id']} · {error}")
            failed += 1

    print(f"PDFs: {downloaded} downloaded, {existing} already verified, {failed} failed.")
    return failed


def check_categories(document: dict) -> None:
    """Stop if a paper's category is not one of the names in settings.paper_categories."""
    unknown = {source["id"]: source.get("category") for source in document["sources"]
               if source.get("category") not in config.paper_categories}
    if unknown:
        raise ValueError(
            f"Unknown paper categories {unknown}. Use one of {', '.join(config.paper_categories)} "
            f"(paper_categories in src/settings.py). Only {', '.join(config.research_categories)} "
            "are used for the research context."
        )


def extract_knowledge(catalogue: Path, output_dir: Path) -> dict:
    """Extract approved PDF pages and record processing results separately from the catalogue."""
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import CodeFormulaVlmOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    document = json.loads(catalogue.read_text(encoding="utf-8"))
    check_categories(document)
    extractor = f"Docling {version('docling')}"
    options = PdfPipelineOptions(do_formula_enrichment=True, do_ocr=True, do_table_structure=True)
    # Keep nearby prose out of the image crop used to recognize each formula.
    options.code_formula_options = CodeFormulaVlmOptions.from_preset("codeformulav2", expansion_factor=0.08)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    # Process catalogue entries only; license companions are never extraction inputs.
    for source in document["sources"]:
        result = {"source_id": source["id"], "status": "skipped"}
        if source["download"]["status"] != "downloaded" or not source["license"]["verified"]:
            result["reason"] = "Source is unavailable or its license is not verified."
            results.append(result)
            continue
        try:
            pdf = config.project_root / source["download"]["file"]
            if pdf.suffix.lower() != ".pdf":
                raise ValueError("The catalogue entry is not a PDF.")
            digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
            if digest != source["download"]["sha256"]:
                raise ValueError("PDF checksum differs from the approved catalogue.")

            # Convert each physical page separately so text stays with its PDF page.
            with PdfDocument(pdf) as pdf_document:
                page_count = len(pdf_document)
            pages = []
            for number in range(1, page_count + 1):
                if number == 1 or number % 10 == 0 or number == page_count:
                    print(f"Extracting: {source['id']} · page {number}/{page_count}", flush=True)
                converted = converter.convert(pdf, page_range=(number, number)).document
                if set(converted.pages) != {number}:
                    raise ValueError(f"Docling page number differs from the PDF for {source['id']}, page {number}.")
                # Some PDFs use U+0007 as a tab between table columns; it carries no text.
                text = converted.export_to_markdown(page_no=number).replace("\x07", " ").strip()
                warnings = []
                if not text:
                    warnings.append("empty_page")
                elif len(text) < SHORT_PAGE_LENGTH:
                    warnings.append("short_page")
                if "\ufffd" in text:
                    warnings.append("replacement_characters")
                if re.search(r"[\x00-\x08\x0b\x0e-\x1f]", text):
                    warnings.append("control_characters")
                if re.search(rf"(?<=\s)[{SUSPECT_GLYPHS}](?=\s)", text):
                    warnings.append("suspect_math_glyphs")
                # Queue unusually long or incomplete equations for visual review.
                formulas = re.findall(r"\$\$(.*?)\$\$", text, flags=re.DOTALL)
                if any(len(formula) > 400 for formula in formulas):
                    warnings.append("long_formula")
                if text.count("$$") % 2 or any(formula.count(r"\begin{") != formula.count(r"\end{") for formula in formulas):
                    warnings.append("incomplete_formula")
                pages.append({"page": number, "text": text, "warnings": warnings})
            if not any(page["text"] for page in pages):
                raise ValueError("The PDF has no usable text; inspect it before considering OCR.")

            # Save page text and provenance without duplicating the source definitions.
            destination = output_dir / f"{source['id']}.json"
            text_document = {
                "schema_version": "1.0.0",
                "source_id": source["id"],
                "pdf": source["download"]["file"],
                "pdf_sha256": digest,
                "extractor": extractor,
                "page_reference": "Physical PDF page number, starting at 1; not the printed page label.",
                "pages": pages,
            }
            destination.write_text(json.dumps(text_document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            result.update({
                "status": "extracted",
                "file": str(destination),
                "page_count": len(pages),
                "character_count": sum(len(page["text"]) for page in pages),
                "flagged_pages": [{"page": page["page"], "warnings": page["warnings"]} for page in pages if page["warnings"]],
            })
            print(f"Extracted: {source['id']} ({page_count} pages)", flush=True)
        except (OSError, ValueError, RuntimeError) as exc:
            result.update({"status": "failed", "reason": str(exc)})
        results.append(result)

    # Summarize failures and review flags without treating blank covers as failed documents.
    report = {
        "schema_version": "1.0.0",
        "catalogue": str(catalogue),
        "extractor": extractor,
        "summary": {
            "selected": len(results),
            "extracted": sum(item["status"] == "extracted" for item in results),
            "failed": sum(item["status"] == "failed" for item in results),
            "skipped": sum(item["status"] == "skipped" for item in results),
            "flagged_pages": sum(len(item.get("flagged_pages", [])) for item in results),
        },
        "documents": results,
    }
    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Download, extract, review, or check the knowledge collection."""
    parser = argparse.ArgumentParser(description="Download or extract knowledge PDFs, generate review previews, and summarize eligible text.")
    parser.add_argument("--catalogue", type=Path, default=config.project_root / "data/knowledge/sources.json")
    parser.add_argument("--output-dir", type=Path, default=config.project_root / "data/knowledge/text")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true", help="Download missing catalogue PDFs and verify their checksums.")
    mode.add_argument("--check", action="store_true", help="Check existing extraction and decisions without regenerating files or previews.")
    mode.add_argument("--review", action="store_true", help="Regenerate review previews from existing extraction.")
    parser.add_argument("--review-dir", type=Path, default=config.project_root / "data/knowledge/review")
    args = parser.parse_args()
    # Imported here: both modules use this module's constants.
    from agent.knowledge.preparation import prepare_knowledge
    from agent.knowledge.review import review_knowledge

    if args.download:
        if download_knowledge(args.catalogue):
            raise SystemExit(1)
        return

    # Extract text unless only review or checking was requested.
    if not args.check and not args.review:
        report = extract_knowledge(args.catalogue, args.output_dir)
        print(json.dumps(report["summary"], indent=2))
        print(f"Extraction report: {args.output_dir / 'report.json'}")
        if report["summary"]["failed"]:
            raise SystemExit(1)
    if not args.check:
        review = review_knowledge(args.output_dir / "report.json", args.review_dir)
        print(json.dumps(review, indent=2))
        print(f"Review page: {args.review_dir / 'index.html'}")
        if review["preview_failures"]:
            raise SystemExit(1)

    # Apply decisions and summarize eligible text.
    prepared = prepare_knowledge(args.output_dir / "report.json", args.review_dir / "decisions.json")
    print("Eligible text:")
    print(json.dumps(prepared["summary"], indent=2))


if __name__ == "__main__":
    main()
