"""Run the follow-up chat on fixed test questions and check each answer.

Usage (from src/, with the conda environment):
    CUDA_VISIBLE_DEVICES="" python -m agent.evaluation.chat [--case ID ...] [--runs N] [--label NAME]

Results are printed and saved to data/evaluation/results/.
"""

import argparse
import json
import re
import tempfile
import time
from datetime import datetime
from pathlib import Path

from agent.coaching.answer_checks import report_values, split_sentences, value_errors
from agent.coaching.follow_up import follow_up_answer
from settings import config


CASES_PATH = config.project_root / "data/evaluation/chat_cases.json"
SOURCES_PATH = config.project_root / "data/knowledge/sources.json"
RESULTS_DIR = config.project_root / "data/evaluation/results"

PERFORMANCE_CLAIM = re.compile(
    r"(?<!not )\b(?:indicat(?:e[ds]?|ing)|(?:is|are|was|were|provides?) (?:an? )?(?:direct )?indicators?"
    r"|(?:suggest|reflect|show|demonstrat|mean)\w*)\b[^.;!?]{0,60}\b(?:efficien\w*|force|power|explosive\w*|energy|momentum)\b"
    r"|\bto (?:generate|produce|create|enhance|increase|boost|gain) (?:more |greater )?(?:power|force|momentum|energy|explosive\w*)",
    re.I,
)


def check(
    case: dict, answer: str, route: str | None, always_not_match: list[str], titles: dict[str, str], values: dict,
) -> list[str]:
    """Return the failed checks for one answer."""
    body, _, references = answer.partition("### References")
    failed = [f"route {route}, expected {case['route']}"] if case.get("route") and route != case["route"] else []
    failed += [
        f"wrong value: {error}" for paragraph in body.split("\n\n")
        for sentence in split_sentences(paragraph) for error in value_errors(sentence, values)
    ]
    inline = set(re.findall(r"\[(\d+)\]\(", body))
    cited_titles = {
        title for number, title in re.findall(r"(?m)^\[(\d+)\] \[(.+?)\]\(", references) if number in inline
    }
    for group in case.get("include", []):
        if not any(text in body for text in group):
            failed.append(f"missing one of {group}")
    for pattern in case.get("match", []):
        if not re.search(pattern, body, re.I):
            failed.append(f"no match for {pattern}")
    for pattern in [*case.get("not_match", []), *always_not_match]:
        if re.search(pattern, body, re.I):
            failed.append(f"matched forbidden {pattern}")
    if case.get("check_performance_claims"):
        normalized = re.sub(r"n[’']t\b", " not", body, flags=re.I)
        normalized = re.sub(r"\bnot (?:directly|necessarily) ", "not ", normalized, flags=re.I)
        for clause in re.split(r"\b(?:but|although|however|yet)\b", normalized, flags=re.I):
            if claim := PERFORMANCE_CLAIM.search(clause):
                failed.append(f"unsupported performance claim: {claim[0]}")
    if case.get("cite") is True and not cited_titles:
        failed.append("no citation")
    if case.get("cite") is False and (references.strip() or inline):
        failed.append("unexpected citation")
    if case.get("cite_any") and not any(titles[source] in cited_titles for source in case["cite_any"]):
        failed.append(f"did not cite any of {case['cite_any']}")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", help="Run only these case ids.")
    parser.add_argument("--runs", type=int, default=1, help="Times to ask each question.")
    parser.add_argument("--label", default="current", help="Name of the chat version, saved with the results.")
    args = parser.parse_args()

    suite = json.loads(CASES_PATH.read_text())
    titles = {source["id"]: source["title"] for source in json.loads(SOURCES_PATH.read_text())["sources"]}
    cases = [case for case in suite["cases"] if not args.case or case["id"] in args.case] * args.runs
    report_paths = {case.get("report", suite["report"]) for case in cases}
    missing = sorted(path for path in report_paths if not (config.project_root / path).is_file())
    if missing:
        parser.error(
            "Missing saved biomechanics reports:\n"
            + "\n".join(f"  {path}" for path in missing)
            + "\nAnalyze your own videos and update the report paths and expected values in "
            "data/evaluation/chat_cases.json. See the Evaluation section in README.md."
        )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / f"chat-{args.label}-{datetime.now():%Y%m%d-%H%M%S}.json"

    results = []
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "chat.json"
        for case in cases:
            start = time.monotonic()
            report_path = case.get("report", suite["report"])
            report = json.loads((config.project_root / report_path).read_text())
            if case.get("general"):
                # Exercise general-mode chat using the saved whole-recording measurements.
                report["movements"] = []
                report["analysis_selection"].update(movement="general", status="general_measurements")
                report["quality"]["incomplete_movements"] = []
                report["processing"]["detection_interpolation"]["frame_indices"] = []
            values = report_values(report)
            messages = []
            for question in case.get("previous_questions", []):
                messages.append({"role": "user", "content": question})
                previous = follow_up_answer(config.agent_model, report, messages, chat_log=log)
                messages.append({"role": "assistant", "content": previous})
            messages.append({"role": "user", "content": case["question"]})
            answer = follow_up_answer(config.agent_model, report, messages, chat_log=log)
            trace = json.loads(log.read_text())[-1]
            failed = check(case, answer, trace.get("route"), suite["always_not_match"], titles, values)
            results.append({
                **case, "report": report_path, "history": messages[:-1],
                "seconds": round(time.monotonic() - start, 1), "passed": not failed, "failed": failed,
                "route": trace.get("route"), "pages": [search["page"] for search in trace.get("searches", [])],
                "tool_limit_reached": trace.get("tool_limit_reached", False),
                "answer": answer, "checks": trace.get("checks", []), "research_log": trace.get("research_log", []),
            })
            print(f"{'PASS' if not failed else 'FAIL'}  {case['id']:<26} {results[-1]['seconds']:>5}s  "
                  f"route={trace.get('route')}  {'; '.join(failed)}", flush=True)
            output.write_text(json.dumps({"label": args.label, "results": results}, indent=2, ensure_ascii=False))

    passed = sum(result["passed"] for result in results)
    print(f"\n{passed}/{len(results)} passed, {sum(r['seconds'] for r in results):.0f} s. Saved to {output}")


if __name__ == "__main__":
    main()
