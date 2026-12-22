"""Turn reviewed page text into the text the search index uses: apply page decisions and passage exclusions,
and filter reference lists and publication notices from pages nobody reviewed."""

import hashlib
import json
import re
from pathlib import Path

from agent.knowledge.library import DAMAGED_CHARACTERS, SUSPECT_GLYPHS
from settings import config


def filter_content(text: str, title: str) -> dict:
    """Remove clearly identified non-evidence sections while preserving gaps and reasons."""
    if " ".join(re.sub(r"^\s*#{1,6}\s+", "", text).split()).casefold() == " ".join(title.split()).casefold():
        return {"segments": [], "exclusions": [{"start": 0, "end": len(text), "reason": "title_only"}]}
    ranges = []
    section = r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\d+(?:\.\d+)*[.)]?[ \t]+)?(?:abstract|introduction|methods|materials and methods|results|discussion|conclusions?|appendix(?:[ \t]+\w+)?|supplementary (?:material|information)|supporting information)[ \t]*$"

    # Recognize reference headings and dense citation lists, not ordinary in-text citations.
    headings = list(re.finditer(r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\d+[.)]?[ \t]+)?(?:references|bibliography|literature cited)[ \t]*$", text))
    numbered = list(re.finditer(r"(?m)^[ \t]*\d{1,3}\.[ \t]*(?=\n|[A-Z])", text))
    authors = list(re.finditer(r"(?m)^[A-Z][A-Za-z'’ -]+,[ \t]+(?:[A-Z]\.[ \t]*){1,3}", text))
    year_pattern = r"\b(?:19|20)\d{2}[a-z]?[;.,)]"
    marker_pattern = r"(?i)doi\s*:|doi\.org/|PMID:|\d+\s*\(\d+\)\s*:\s*\d+|\b\d+\s*[:,]\s*\d+[–-]\d+"
    years = re.findall(year_pattern, text)
    markers = re.findall(marker_pattern, text)
    if headings:
        starts = [heading.start() for heading in headings]
    elif len(years) >= 3 and len(markers) >= 2 and (len(numbered) >= 3 or len(authors) >= 3):
        entries = numbered if len(numbered) >= 3 else authors
        start = entries[0].start()
        prefix = text[:start].strip()
        if (len(prefix) < 100 and not re.search(r"[.!?:;]", prefix)) or (len(prefix) < 250 and re.search(r"\b(?:19|20)\d{2}\b", prefix) and re.search(marker_pattern, prefix)):
            start = 0
        starts = [start]
    else:
        starts = []
    for start in starts:
        following = re.search(section, text[start:])
        end = start + following.start() if following else len(text)
        ranges.append({"start": start, "end": end, "reason": "bibliography"})

    # Cut explicit publication sections, stopping if a scientific section follows.
    publication = r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:Disclaimer/Publisher[’']s Note:|Publisher[’']s Note:|Conflict of Interest Statement:|Conflict of Interest[ \t]*$|Copyright[ \t]+©|©[ \t]+\d{4})"
    notices = list(re.finditer(publication, text))
    license_page = re.match(re.escape(title) + r"\s+by\s+.{1,150}?\bis licensed under a Creative", text, re.IGNORECASE | re.DOTALL)
    if license_page:
        following = re.search(section, text)
        ranges.append({"start": 0, "end": following.start() if following else len(text), "reason": "publication_notice"})
    for notice in notices:
        following = re.search(section, text[notice.end():])
        end = notice.end() + following.start() if following else len(text)
        ranges.append({"start": notice.start(), "end": end, "reason": "publication_notice"})

    # Keep separate retained spans rather than joining prose across removed content.
    segments = []
    cursor = 0
    for item in sorted(ranges, key=lambda item: item["start"]):
        if text[cursor:item["start"]].strip():
            segments.append(text[cursor:item["start"]].strip())
        cursor = max(cursor, item["end"])
    if text[cursor:].strip():
        segments.append(text[cursor:].strip())
    return {"segments": segments, "exclusions": ranges}


def prepare_knowledge(report_path: Path, decisions_path: Path) -> dict:
    """Return reviewed and filtered page text without saving duplicate collections."""
    # Load extraction results, manual decisions and source metadata.
    report = json.loads(report_path.read_text(encoding="utf-8"))
    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    catalogue = json.loads(Path(report["catalogue"]).read_text(encoding="utf-8"))
    sources = {source["id"]: source for source in catalogue["sources"]}
    reviews = {document["source_id"]: document for document in decisions["documents"]}
    if len(reviews) != len(decisions["documents"]):
        raise ValueError("Duplicate source IDs in decisions.")
    summary = {"documents": 0, "held_documents": 0, "included_pages": 0, "reviewed_pages": 0, "unreviewed_pages": 0, "excluded_pages": 0, "held_pages": 0, "segments": 0, "content_filtered_pages": 0, "auto_excluded_pages": 0, "filter_reasons": {}}
    outputs = []
    content_exclusions = []

    # Validate source checksums and decisions before exposing text to retrieval.
    for result in report["documents"]:
        if result["status"] != "extracted":
            continue
        document = json.loads(Path(result["file"]).read_text(encoding="utf-8"))
        source_id = document["source_id"]
        source = sources[source_id]
        pdf = config.project_root / document["pdf"]
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        if digest != document["pdf_sha256"] or digest != source["download"]["sha256"]:
            raise ValueError(f"PDF or extraction is stale for {source_id}.")
        review = reviews.get(source_id)
        if review is None or review["pdf_sha256"] != digest:
            raise ValueError(f"Missing or stale review for {source_id}.")
        # Match page decisions to this PDF and read its whole-document hold setting.
        hold = review.get("hold", False)
        if not isinstance(hold, bool):
            raise ValueError(f"Document hold must be true or false for {source_id}.")
        summary["held_documents"] += int(hold)
        pages = {page["page"]: page for page in review["pages"]}
        if len(pages) != len(review["pages"]) or set(pages) != {page["page"] for page in document["pages"]}:
            raise ValueError(f"Review page numbers do not match extraction for {source_id}.")
        prepared = []
        for page in document["pages"]:
            decision = pages[page["page"]]
            location = f"{source_id}, page {page['page']}"
            text = page["text"]
            # Reject decisions made against different extracted page text.
            if decision["text_sha256"] != hashlib.sha256(text.encode("utf-8")).hexdigest():
                raise ValueError(f"Reviewed text changed for {location}; inspect it again before updating its checksum.")
            status = decision["status"]
            if status not in {"pending", "usable", "exclude", "needs_review"}:
                raise ValueError(f"Unknown review status for {location}: {status}")
            if not isinstance(decision["note"], str) or not isinstance(decision["exclude"], list):
                raise ValueError(f"Review note must be text and exclude must be a list for {location}.")
            # Skip excluded pages and unresolved holds before applying passage exclusions.
            if status == "exclude":
                summary["excluded_pages"] += 1
                continue
            if hold or status == "needs_review" or (status == "pending" and not text.strip()):
                summary["held_pages"] += 1
                continue

            # Locate exact passage exclusions and keep the remaining text as separate segments.
            ranges = []
            for passage in decision["exclude"]:
                if not isinstance(passage, str) or not passage.strip() or text.count(passage) != 1:
                    raise ValueError(f"Each exclusion must match exactly once in the original text for {location}.")
                start = text.index(passage)
                ranges.append((start, start + len(passage)))
            ranges.sort()
            segments = []
            cursor = 0
            for start, end in ranges:
                if start < cursor:
                    raise ValueError(f"Overlapping exclusions for {location}.")
                if text[cursor:start].strip():
                    segments.append(text[cursor:start].strip())
                cursor = end
            if text[cursor:].strip():
                segments.append(text[cursor:].strip())
            # Keep pending prose when its only warning was removed with an excluded equation.
            if status == "pending" and any(
                warning != "suspect_math_glyphs" or any(re.search(rf"(?<=\s)[{SUSPECT_GLYPHS}](?=\s)", segment) for segment in segments)
                for warning in page["warnings"]
            ):
                summary["held_pages"] += 1
                continue
            # Reject empty usable pages or damaged characters left in retained text.
            if not segments:
                raise ValueError(f"No text remains for usable {location}; mark the page exclude instead.")
            if any(re.search(DAMAGED_CHARACTERS, segment) for segment in segments):
                raise ValueError(f"Damaged characters remain in {location}; exclude their passages or leave the page on hold.")

            # Filter only automatic inclusions; a usable decision overrides content heuristics.
            if status == "pending":
                filtered = []
                reasons = set()
                for index, segment in enumerate(segments):
                    content = filter_content(segment, source["title"])
                    filtered.extend(content["segments"])
                    if content["exclusions"]:
                        content_exclusions.append({"source_id": source_id, "page": page["page"], "segment_index": index, "exclusions": content["exclusions"]})
                        reasons.update(item["reason"] for item in content["exclusions"])
                segments = filtered
                if reasons:
                    summary["content_filtered_pages"] += 1
                    for reason in sorted(reasons):
                        summary["filter_reasons"][reason] = summary["filter_reasons"].get(reason, 0) + 1
                if not segments:
                    summary["auto_excluded_pages"] += 1
                    summary["excluded_pages"] += 1
                    continue

            # Label manual approvals as reviewed and automatic inclusions as unreviewed.
            review_status = "reviewed" if status == "usable" else "unreviewed"
            prepared.append({"page": page["page"], "segments": segments, "review_status": review_status, "review_note": decision["note"], "excluded_passage_count": len(ranges)})
            summary["included_pages"] += 1
            summary[f"{review_status}_pages"] += 1
            summary["segments"] += len(segments)

        # Attach source provenance to the included page segments.
        outputs.append({
            "schema_version": "1.0.0",
            "source_id": source_id,
            "pdf": document["pdf"],
            "pdf_sha256": digest,
            "page_reference": document["page_reference"],
            "pages": prepared,
        })
        summary["documents"] += 1

    # Keep excluded passages separate so retrieval cannot join across them.
    return {"summary": summary, "documents": outputs, "content_exclusions": content_exclusions}
