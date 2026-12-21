"""Report a threshold recommendation from a labelled retrieval manifest.

This tool never changes the configured threshold. It exposes raw candidate
scores, computes candidate-level precision/recall/F1 over the supplied labels,
and makes it harder to claim calibration from a single anecdotal query.

Manifest example:
{
  "cases": [
    {"document_id": "...", "question": "...", "relevant_pages": [5, 6]},
    {"document_id": "...", "question": "...", "relevant_pages": []}
  ]
}
"""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from maintidoc.config import load_settings
from maintidoc.rag import RAGPipeline


def _metrics(records: list[tuple[float, bool]], threshold: float) -> dict[str, float]:
    predicted = [is_relevant for score, is_relevant in records if score >= threshold]
    true_positive = sum(predicted)
    false_positive = len(predicted) - true_positive
    false_negative = sum(1 for score, is_relevant in records if score < threshold and is_relevant)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("The retrieval manifest must contain a non-empty 'cases' list.")

    pipeline = RAGPipeline(settings=load_settings(PROJECT_ROOT))
    records: list[tuple[float, bool]] = []
    case_results = []
    for case in cases:
        pages = {int(page) for page in case.get("relevant_pages", [])}
        candidates = pipeline.retrieve_candidates(
            str(case["question"]),
            document_id=str(case["document_id"]),
        )
        case_results.append(
            {
                "question": case["question"],
                "candidate_scores": [
                    {
                        "page": item["page"],
                        "score": item["score"],
                        "relevant": item["page"] in pages,
                    }
                    for item in candidates
                ],
            }
        )
        records.extend((float(item["score"]), item["page"] in pages) for item in candidates)

    sweep = []
    for step in range(0, 101):
        threshold = step / 100
        sweep.append({"threshold": threshold, **_metrics(records, threshold)})
    best = max(sweep, key=lambda item: (item["f1"], item["precision"], item["recall"]))
    print(json.dumps({"best_threshold": best, "cases": case_results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
