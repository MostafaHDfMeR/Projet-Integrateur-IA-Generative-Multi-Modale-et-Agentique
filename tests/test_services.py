from pathlib import Path
import sys
import tempfile
import unittest
import json
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.config import MaintiDocSettings
from maintidoc.services import (
    create_maintenance_ticket,
    load_maintenance_fixtures,
    validate_ticket_draft,
)


class ServiceContractTests(unittest.TestCase):
    def _settings(self) -> MaintiDocSettings:
        return MaintiDocSettings(
            project_root=Path("."),
            db_host="localhost",
            db_port=5432,
            db_name="maintidoc",
            db_user="postgres",
            db_password="",
            ollama_base_url="http://localhost:11434",
            llm_model="qwen:latest",
            agent_model="qwen3:latest",
            vlm_model="qwen3-vl:2b-instruct",
        )

    def test_fixture_loading_requires_an_explicit_opt_in(self) -> None:
        fixture_path = Path(__file__).parent / "fixtures" / "maintenance_history.json"

        with self.assertRaises(PermissionError):
            load_maintenance_fixtures(self._settings(), fixture_path)

    def test_fixture_loading_rejects_non_reserved_ids_before_database_access(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            fixture_path = Path(temporary_directory) / "unsafe.json"
            fixture_path.write_text(
                json.dumps(
                    {
                        "interventions": [
                            {
                                "intervention_id": "INT-REAL-001",
                                "equipment_id": "PANEL-01",
                                "occurred_at": "2026-01-01T00:00:00+00:00",
                                "symptom": "unsafe fixture",
                            }
                        ],
                        "tickets": [],
                    }
                ),
                encoding="utf-8",
            )

            with patch("maintidoc.services.ensure_maintenance_schema") as ensure_schema:
                with self.assertRaises(ValueError):
                    load_maintenance_fixtures(
                        self._settings(), fixture_path, apply=True
                    )

            ensure_schema.assert_not_called()

    def test_ticket_persistence_requires_approval_and_records_approver(self) -> None:
        draft = {
            "equipment_id": "PANEL-01",
            "fault_symptom": "Orange indicator remained lit.",
            "severity": "medium",
            "recommended_action": "Inspect the indicator wiring.",
            "source_references": ["[manual.pdf, p. 2]"],
            "status": "draft",
        }

        with patch("maintidoc.services.psycopg2.connect") as connect:
            with self.assertRaises(PermissionError):
                create_maintenance_ticket(self._settings(), draft, approved_by=" ")
            connect.assert_not_called()

        class FakeCursor:
            def __init__(self) -> None:
                self.statements = []

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, statement, params=None):
                self.statements.append((statement, params))

        class FakeConnection:
            def __init__(self):
                self.cursor_value = FakeCursor()

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def cursor(self):
                return self.cursor_value

            def close(self):
                return None

        schema_connection = FakeConnection()
        insert_connection = FakeConnection()
        with patch(
            "maintidoc.services.psycopg2.connect",
            side_effect=[schema_connection, insert_connection],
        ):
            result = create_maintenance_ticket(
                self._settings(), draft, approved_by="reviewer-7"
            )

        self.assertEqual(result["status"], "created")
        self.assertEqual(result["approved_by"], "reviewer-7")
        self.assertEqual(len(insert_connection.cursor_value.statements), 1)
        self.assertIn("reviewer-7", insert_connection.cursor_value.statements[0][1])

    def test_ticket_draft_is_normalised_to_the_supported_schema(self) -> None:
        draft = validate_ticket_draft(
            {
                "equipment_id": None,
                "fault_symptom": "Orange indicator visible",
                "severity": "not provided",
                "recommended_action": None,
                "source_references": ["[manual.pdf, p. 4]"],
                "status": "draft",
            }
        )

        self.assertEqual(draft["severity"], "unknown")
        self.assertEqual(draft["status"], "draft")
        self.assertEqual(draft["source_references"], ["[manual.pdf, p. 4]"])

    def test_non_draft_status_cannot_be_submitted_for_approval(self) -> None:
        with self.assertRaises(ValueError):
            validate_ticket_draft(
                {
                    "equipment_id": "PANEL-01",
                    "fault_symptom": "Indicator is lit",
                    "severity": "medium",
                    "recommended_action": "Inspect the procedure",
                    "source_references": [],
                    "status": "created",
                }
            )


if __name__ == "__main__":
    unittest.main()
