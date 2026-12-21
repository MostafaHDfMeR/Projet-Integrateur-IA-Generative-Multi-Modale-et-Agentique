"""Report CLIP figure-score distributions from a labelled manifest.

This tool is measurement-only. Production figure retrieval keeps the configured
CLIP floor unless a caller explicitly asks for raw candidates with
``min_similarity=None``.
"""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from maintidoc.agent import AgenticRAGPipeline
from maintidoc.config import CLIP_RELEVANCE_THRESHOLD, load_settings


def _metrics(records: list[tuple[float, bool]], threshold: float) -> dict[str, float]:
    predicted = [is_relevant for score, is_relevant in records if score >= threshold]
    true_positive = sum(predicted)
    false_positive = len(predicted) - true_positive
    false_negative = sum(
        1 for score, is_relevant in records if score < threshold and is_relevant
    )
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("The CLIP manifest must contain a non-empty 'cases' list.")

    pipeline = AgenticRAGPipeline(settings=load_settings(PROJECT_ROOT))
    results = []
    records: list[tuple[float, bool]] = []
    for case in cases:
        relevant_pages = {int(page) for page in case.get("relevant_pages", [])}
        candidates = pipeline.search_figures(
            str(case["question"]),
            str(case["document_id"]),
            min_similarity=None,
        )
        results.append(
            {
                "question": case["question"],
                "candidate_scores": [
                    {
                        "page": item["page"],
                        "score": item["score"],
                        "relevant": item["page"] in relevant_pages,
                    }
                    for item in candidates
                ],
            }
        )
        records.extend(
            (float(item["score"]), item["page"] in relevant_pages)
            for item in candidates
        )

    sweep = [
        {"threshold": step / 100, **_metrics(records, step / 100)}
        for step in range(0, 101)
    ]
    best = max(sweep, key=lambda item: (item["f1"], item["precision"], item["recall"]))

    print(
        json.dumps(
            {
                "configured_floor": CLIP_RELEVANCE_THRESHOLD,
                "best_sample_threshold": best,
                "cases": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
