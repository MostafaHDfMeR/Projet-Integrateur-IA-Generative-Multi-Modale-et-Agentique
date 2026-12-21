"""Evaluate a reviewed technician-photo set without changing MaintiDoc indexes."""

import argparse
from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from maintidoc.config import load_settings
from maintidoc.ingestion import inspect_user_photo


def _failed_case(case_id: str, reason: str, **extra: object) -> dict[str, object]:
    return {
        "id": case_id,
        "status": "error",
        "passed": False,
        "error": reason,
        **extra,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("The photo manifest must contain a non-empty 'cases' list.")

    settings = load_settings(PROJECT_ROOT)
    results: list[dict[str, object]] = []
    for case in cases:
        if not isinstance(case, dict):
            results.append(_failed_case("unnamed", "Each photo case must be an object."))
            continue
        case_id = str(case.get("id", "unnamed"))
        path = args.root / str(case.get("path", ""))
        raw_terms = case.get("expected_terms", [])
        if not isinstance(raw_terms, list):
            results.append(
                _failed_case(case_id, "expected_terms must be a list.")
            )
            continue
        expected_terms = [str(term).casefold() for term in raw_terms]
        expected_status = str(case.get("expected_status", "available"))
        if expected_status not in {"available", "unavailable"}:
            results.append(
                _failed_case(
                    case_id,
                    "expected_status must be 'available' or 'unavailable'.",
                    expected_status=expected_status,
                )
            )
            continue
        if not path.is_file():
            results.append(
                {
                    "id": case_id,
                    "status": "missing",
                    "expected_status": expected_status,
                    "path": str(path),
                    "passed": False,
                }
            )
            continue
        try:
            observation = inspect_user_photo(
                path.read_bytes(),
                path.name,
                str(case.get("question", "What visible facts are present?")),
                settings=settings,
            )
        except Exception as error:
            results.append(
                _failed_case(
                    case_id,
                    f"Photo inspection failed: {type(error).__name__}: {error}",
                    path=str(path),
                    expected_status=expected_status,
                )
            )
            continue
        content = observation["content"].casefold()
        missing_terms = [term for term in expected_terms if term not in content]
        results.append(
            {
                "id": case_id,
                "status": observation["observation_status"],
                "expected_status": expected_status,
                "expected_terms_found": [term for term in expected_terms if term in content],
                "expected_terms_missing": missing_terms,
                "passed": (
                    observation["observation_status"] == expected_status
                    and not missing_terms
                ),
            }
        )

    passed = sum(bool(item["passed"]) for item in results)
    print(
        json.dumps(
            {
                "summary": {
                    "total": len(results),
                    "passed": passed,
                    "failed": len(results) - passed,
                },
                "cases": results,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if all(item["passed"] for item in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
