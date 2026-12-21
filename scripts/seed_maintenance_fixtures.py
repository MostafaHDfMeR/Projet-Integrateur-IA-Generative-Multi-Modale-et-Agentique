"""Opt-in loader for clearly labelled local maintenance-history fixtures."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from maintidoc.config import load_settings
from maintidoc.services import load_maintenance_fixtures


def main() -> int:
    fixture_path = PROJECT_ROOT / "tests" / "fixtures" / "maintenance_history.json"
    counts = load_maintenance_fixtures(
        load_settings(PROJECT_ROOT),
        fixture_path,
        apply="--apply" in sys.argv[1:],
    )
    print(
        f"Loaded {counts['interventions']} intervention fixture(s) and "
        f"{counts['tickets']} ticket fixture(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
