import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.config import load_settings
from maintidoc.services import (
    create_maintenance_ticket,
    get_equipment_history,
    get_open_tickets,
    load_maintenance_fixtures,
)


@unittest.skipUnless(
    os.getenv("MAINTIDOC_RUN_INTEGRATION") == "1",
    "Set MAINTIDOC_RUN_INTEGRATION=1 to use the configured PostgreSQL database.",
)
class MaintenanceDatabaseIntegrationTests(unittest.TestCase):
    fixture_path = Path(__file__).parent / "fixtures" / "maintenance_history.json"

    def test_fixture_history_and_approved_ticket_round_trip(self) -> None:
        settings = load_settings(Path(__file__).resolve().parents[1])
        created_ticket_id = None
        try:
            counts = load_maintenance_fixtures(settings, self.fixture_path, apply=True)
            self.assertEqual(counts, {"interventions": 2, "tickets": 1})

            history = get_equipment_history(settings, "PANEL-01")
            tickets = get_open_tickets(settings, "PANEL-01")
            self.assertEqual(
                {item["intervention_id"] for item in history},
                {"FIXTURE-INT-001", "FIXTURE-INT-002"},
            )
            self.assertEqual([item["ticket_id"] for item in tickets], ["FIXTURE-TKT-001"])

            created = create_maintenance_ticket(
                settings,
                {
                    "equipment_id": "PANEL-01",
                    "fault_symptom": "Integration-test symptom.",
                    "severity": "unknown",
                    "recommended_action": None,
                    "source_references": ["[integration test]"],
                    "status": "draft",
                },
                approved_by="integration-test-reviewer",
            )
            created_ticket_id = created["ticket_id"]
            self.assertEqual(created["status"], "created")
            self.assertEqual(created["approved_by"], "integration-test-reviewer")
        finally:
            import psycopg2

            connection = psycopg2.connect(**settings.db_config)
            try:
                with connection:
                    with connection.cursor() as cursor:
                        if created_ticket_id:
                            cursor.execute(
                                "DELETE FROM maintidoc_tickets WHERE ticket_id = %s",
                                (created_ticket_id,),
                            )
                        cursor.execute(
                            "DELETE FROM maintidoc_tickets WHERE ticket_id = %s",
                            ("FIXTURE-TKT-001",),
                        )
                        cursor.execute(
                            "DELETE FROM maintidoc_interventions WHERE intervention_id IN (%s, %s)",
                            ("FIXTURE-INT-001", "FIXTURE-INT-002"),
                        )
            finally:
                connection.close()
