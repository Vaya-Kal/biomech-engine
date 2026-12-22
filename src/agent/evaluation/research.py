"""Run the research context on the fixed test cases and report how well it holds up.

Usage (from src/, with the conda environment):
    CUDA_VISIBLE_DEVICES="" python -m agent.evaluation.research [--case ID ...] [--runs N]

Hiding the GPU keeps the paper-search model on the CPU, so it does not compete with Ollama or a
running app for GPU memory. Results are printed and saved to data/evaluation/results/.
"""

import argparse
import json
import re
from datetime import datetime

from ollama import Client

from agent.coaching.ollama_calls import release_ollama_gpu
from agent.research.writer import ResearchWriter
from settings import config


CASES_PATH = config.project_root / "data/evaluation/research_cases.json"
RESULTS_DIR = config.project_root / "data/evaluation/results"


def score_case(case: dict, result) -> dict:
    """Compare one result with the case's expected papers."""
    shown = [
        {**paragraph, "sentences": [sentence for sentence in paragraph["sentences"] if sentence.get("supported")]}
        for paragraph in result.paragraphs
    ]
    shown = [paragraph for paragraph in shown if paragraph["sentences"]]
    # Citations count for the observation their evidence was gathered for.
    cited_by_observation = {}
    for paragraph in shown:
        for sentence in paragraph["sentences"]:
            for item in sentence["evidence"]:
                cited_by_observation.setdefault(item["observation"], set()).add(item["page"]["source_id"])
    cited = set().union(*cited_by_observation.values()) if cited_by_observation else set()
    expected_papers = {source for sources in case["expected"].values() for source in sources}
    known = expected_papers | set(case["acceptable"])
    # A passage's search label describes why it was retrieved, not what the displayed finding claims.
    body = re.sub(r"\[\d+\]\([^)]+\)", "", result.text.split("### References")[0])
    not_covered = [
        observation for observation in case["not_covered"]
        if any(re.search(pattern, body, re.I) for pattern in
               case.get("not_covered_match", {}).get(observation, [re.escape(observation)]))
    ]
    kept = sum(len(paragraph["sentences"]) for paragraph in shown)
    return {
        "stage": result.stage,
        "sentences_checked": result.checked_sentences,
        "sentences_shown": kept,
        "support_rate": round(kept / result.checked_sentences, 2) if result.checked_sentences else None,
        "expected_hits": {
            observation: bool(cited_by_observation.get(observation, set()) & set(sources))
            for observation, sources in case["expected"].items()
        },
        "unexpected_papers": sorted(cited - known),
        "general_context_papers": sorted((cited & set(case["acceptable"])) - expected_papers),
        "not_covered_claims": sorted(not_covered),
        "words": len(result.text.split("### References")[0].split()) - 2,
        "paragraphs": sum(bool(block.strip()) and block.strip() != "**Research Context**" for block in body.split("\n\n")),
        "seconds": round(result.seconds, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", help="Run only these case IDs")
    parser.add_argument("--runs", type=int, default=3, help="Runs per case, averaged (default 3)")
    args = parser.parse_args()
    cases = json.loads(CASES_PATH.read_text())["cases"]
    if args.case:
        cases = [case for case in cases if case["id"] in args.case]

    client = Client(host=config.ollama_host)
    model = config.agent_model
    report = []
    for case in cases:
        observations = [
            {"title": observation["title"], "note": " ".join([observation["note"], *case.get("cues", [])])}
            for observation in case["observations"]
        ]
        runs = []
        for run in range(args.runs):
            # A different seed per run shows how much results vary, so averages reflect real differences.
            writer = ResearchWriter(
                client, {"temperature": 0, "seed": config.agent_seed + run},
                release_chat_gpu=lambda: release_ollama_gpu(client, model),
            )
            result = writer.run(case["movement"], observations)
            runs.append({**score_case(case, result), "text": result.text, "log": result.log})
        summary = {
            "id": case["id"],
            "fallback_runs": sum(run["stage"] != "observations" for run in runs),
            "expected_hits": sum(sum(run["expected_hits"].values()) for run in runs) / len(runs),
            "expected_total": len(case["expected"]),
            "sentences_shown": sum(run["sentences_shown"] for run in runs),
            "sentences_checked": sum(run["sentences_checked"] for run in runs),
            "unexpected_runs": sum(bool(run["unexpected_papers"]) for run in runs),
            "unexpected_papers": sorted({paper for run in runs for paper in run["unexpected_papers"]}),
            "general_context_papers": sorted({paper for run in runs for paper in run["general_context_papers"]}),
            "not_covered_runs": sum(bool(run["not_covered_claims"]) for run in runs),
            "words": round(sum(run["words"] for run in runs) / len(runs)),
            "seconds": round(sum(run["seconds"] for run in runs) / len(runs), 1),
            "runs": runs,
        }
        report.append(summary)
        print(
            f"{case['id']:28} expected={summary['expected_hits']:.1f}/{summary['expected_total']} "
            f"supported={summary['sentences_shown']}/{summary['sentences_checked']} "
            f"fallback={summary['fallback_runs']}/{args.runs} unexpected={summary['unexpected_runs']}/{args.runs} "
            f"{summary['unexpected_papers'] or ''} not_covered={summary['not_covered_runs']}/{args.runs} "
            f"words~{summary['words']} {summary['seconds']}s",
            flush=True,
        )

    runs_total = len(report) * args.runs
    shown = sum(case["sentences_shown"] for case in report)
    checked = sum(case["sentences_checked"] for case in report)
    print(
        f"\nAVERAGE over {args.runs} runs | expected papers cited "
        f"{sum(case['expected_hits'] for case in report):.1f}/{sum(case['expected_total'] for case in report)} | "
        f"supported sentences {shown / checked if checked else 0:.0%} ({shown}/{checked}) | runs citing unexpected papers "
        f"{sum(case['unexpected_runs'] for case in report)}/{runs_total} | runs with not-covered claims "
        f"{sum(case['not_covered_runs'] for case in report)}/{runs_total} | fallback runs "
        f"{sum(case['fallback_runs'] for case in report)}/{runs_total} | words per case "
        f"~{round(sum(case['words'] for case in report) / len(report))}"
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Saved {path.relative_to(config.project_root)}")


if __name__ == "__main__":
    main()
