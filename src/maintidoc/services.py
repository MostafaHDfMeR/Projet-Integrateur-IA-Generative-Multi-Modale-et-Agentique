from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import ollama
import psycopg2

from .config import MaintiDocSettings


MAINTENANCE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS maintidoc_interventions (
    intervention_id TEXT PRIMARY KEY,
    equipment_id TEXT NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL,
    symptom TEXT NOT NULL,
    diagnosis TEXT,
    action_taken TEXT,
    severity TEXT,
    status TEXT NOT NULL DEFAULT 'closed',
    source_reference TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS maintidoc_interventions_equipment_time_idx
    ON maintidoc_interventions (equipment_id, occurred_at DESC);

CREATE TABLE IF NOT EXISTS maintidoc_tickets (
    ticket_id TEXT PRIMARY KEY,
    equipment_id TEXT,
    fault_symptom TEXT NOT NULL,
    severity TEXT,
    recommended_action TEXT,
    source_references JSONB NOT NULL DEFAULT '[]'::jsonb,
    draft JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'created',
    approved_by TEXT NOT NULL,
    approved_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS maintidoc_tickets_equipment_status_idx
    ON maintidoc_tickets (equipment_id, status);
"""

_SEVERITIES = {"low", "medium", "high", "critical", "unknown"}
_FIXTURE_ID_PREFIX = "FIXTURE-"


def load_maintenance_fixtures(
    settings: MaintiDocSettings,
    fixture_path: str | Path,
    *,
    apply: bool = False,
) -> dict[str, int]:
    """Load explicitly labelled development fixtures into the relational tables.

    This is intentionally opt-in. The fixture file is for controlled local
    evaluation only and is never loaded by application startup or retrieval.
    Existing rows with the same fixture IDs are updated, making repeated test
    runs deterministic without deleting real maintenance history.
    """
    if not apply:
        raise PermissionError(
            "Maintenance fixtures are disabled by default; pass apply=True explicitly."
        )

    path = Path(fixture_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read maintenance fixture file: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError("Maintenance fixture root must be a JSON object.")

    interventions = payload.get("interventions", [])
    tickets = payload.get("tickets", [])
    if not isinstance(interventions, list) or not isinstance(tickets, list):
        raise ValueError("Maintenance fixtures must contain intervention and ticket lists.")

    # Even with explicit opt-in, fixture upserts must not be able to overwrite
    # an operational row through an accidental ID collision.
    for record in interventions:
        if not isinstance(record, dict):
            raise ValueError("Each intervention fixture must be an object.")
        intervention_id = str(record.get("intervention_id", ""))
        if not intervention_id.startswith(_FIXTURE_ID_PREFIX):
            raise ValueError(
                "Intervention fixture IDs must use the reserved FIXTURE- prefix."
            )
    for record in tickets:
        if not isinstance(record, dict):
            raise ValueError("Each ticket fixture must be an object.")
        ticket_id = str(record.get("ticket_id", ""))
        if not ticket_id.startswith(_FIXTURE_ID_PREFIX):
            raise ValueError(
                "Ticket fixture IDs must use the reserved FIXTURE- prefix."
            )

    ensure_maintenance_schema(settings)
    connection = psycopg2.connect(**settings.db_config)
    try:
        with connection:
            with connection.cursor() as cursor:
                for record in interventions:
                    if not isinstance(record, dict):
                        raise ValueError("Each intervention fixture must be an object.")
                    required = {
                        "intervention_id",
                        "equipment_id",
                        "occurred_at",
                        "symptom",
                    }
                    missing = required.difference(record)
                    if missing:
                        raise ValueError(
                            "Intervention fixture is missing: "
                            + ", ".join(sorted(missing))
                        )
                    cursor.execute(
                        """
                        INSERT INTO maintidoc_interventions (
                            intervention_id, equipment_id, occurred_at, symptom,
                            diagnosis, action_taken, severity, status, source_reference
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (intervention_id) DO UPDATE SET
                            equipment_id = EXCLUDED.equipment_id,
                            occurred_at = EXCLUDED.occurred_at,
                            symptom = EXCLUDED.symptom,
                            diagnosis = EXCLUDED.diagnosis,
                            action_taken = EXCLUDED.action_taken,
                            severity = EXCLUDED.severity,
                            status = EXCLUDED.status,
                            source_reference = EXCLUDED.source_reference
                        """,
                        (
                            str(record["intervention_id"]),
                            str(record["equipment_id"]),
                            record["occurred_at"],
                            str(record["symptom"]),
                            record.get("diagnosis"),
                            record.get("action_taken"),
                            record.get("severity"),
                            record.get("status", "closed"),
                            record.get("source_reference", "fixture:review-required"),
                        ),
                    )

                for record in tickets:
                    if not isinstance(record, dict):
                        raise ValueError("Each ticket fixture must be an object.")
                    required = {
                        "ticket_id",
                        "fault_symptom",
                        "draft",
                        "approved_by",
                        "approved_at",
                    }
                    missing = required.difference(record)
                    if missing:
                        raise ValueError(
                            "Ticket fixture is missing: " + ", ".join(sorted(missing))
                        )
                    source_references = record.get("source_references", [])
                    if not isinstance(source_references, list):
                        raise ValueError("Ticket fixture source_references must be a list.")
                    cursor.execute(
                        """
                        INSERT INTO maintidoc_tickets (
                            ticket_id, equipment_id, fault_symptom, severity,
                            recommended_action, source_references, draft, status,
                            approved_by, approved_at
                        ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb,
                                  %s, %s, %s)
                        ON CONFLICT (ticket_id) DO UPDATE SET
                            equipment_id = EXCLUDED.equipment_id,
                            fault_symptom = EXCLUDED.fault_symptom,
                            severity = EXCLUDED.severity,
                            recommended_action = EXCLUDED.recommended_action,
                            source_references = EXCLUDED.source_references,
                            draft = EXCLUDED.draft,
                            status = EXCLUDED.status,
                            approved_by = EXCLUDED.approved_by,
                            approved_at = EXCLUDED.approved_at
                        """,
                        (
                            str(record["ticket_id"]),
                            record.get("equipment_id"),
                            str(record["fault_symptom"]),
                            record.get("severity", "unknown"),
                            record.get("recommended_action"),
                            json.dumps(source_references, ensure_ascii=False),
                            json.dumps(record["draft"], ensure_ascii=False),
                            record.get("status", "created"),
                            str(record["approved_by"]),
                            record["approved_at"],
                        ),
                    )
    finally:
        connection.close()
    return {"interventions": len(interventions), "tickets": len(tickets)}


def ensure_maintenance_schema(settings: MaintiDocSettings) -> None:
    """Create only the relational maintenance tables; PGVector is unaffected."""
    connection = psycopg2.connect(**settings.db_config)
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(MAINTENANCE_SCHEMA_SQL)
    finally:
        connection.close()


def validate_ticket_draft(draft: Mapping[str, Any]) -> dict[str, Any]:
    required = {
        "equipment_id",
        "fault_symptom",
        "severity",
        "recommended_action",
        "source_references",
        "status",
    }
    missing = required.difference(draft)
    if missing:
        raise ValueError(f"Ticket draft is missing fields: {', '.join(sorted(missing))}.")

    severity = str(draft["severity"] or "unknown").strip().casefold()
    if severity not in _SEVERITIES:
        severity = "unknown"
    status = str(draft["status"] or "draft").strip().casefold()
    if status != "draft":
        raise ValueError("Only a draft ticket may be submitted for human approval.")

    references = draft["source_references"]
    if not isinstance(references, list):
        raise ValueError("Ticket source_references must be a list.")
    return {
        "equipment_id": (
            str(draft["equipment_id"]).strip()
            if draft["equipment_id"] is not None
            else None
        ),
        "fault_symptom": (
            str(draft["fault_symptom"]).strip()
            if draft["fault_symptom"] is not None
            else ""
        ),
        "severity": severity,
        "recommended_action": (
            str(draft["recommended_action"]).strip()
            if draft["recommended_action"] is not None
            else None
        ),
        "source_references": [str(reference) for reference in references if str(reference).strip()],
        "status": "draft",
    }


def _row_to_dict(cursor: Any, row: tuple[Any, ...]) -> dict[str, Any]:
    return {description[0]: value for description, value in zip(cursor.description, row)}


def get_equipment_history(
    settings: MaintiDocSettings,
    equipment_id: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    equipment_id = equipment_id.strip()
    if not equipment_id:
        return []
    ensure_maintenance_schema(settings)
    safe_limit = max(1, min(int(limit), 50))
    connection = psycopg2.connect(**settings.db_config)
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT intervention_id, equipment_id, occurred_at, symptom,
                           diagnosis, action_taken, severity, status, source_reference
                    FROM maintidoc_interventions
                    WHERE equipment_id = %s
                    ORDER BY occurred_at DESC
                    LIMIT %s
                    """,
                    (equipment_id, safe_limit),
                )
                return [_row_to_dict(cursor, row) for row in cursor.fetchall()]
    finally:
        connection.close()


def get_open_tickets(
    settings: MaintiDocSettings,
    equipment_id: str,
    limit: int = 10,
) -> list[dict[str, Any]]:
    equipment_id = equipment_id.strip()
    if not equipment_id:
        return []
    ensure_maintenance_schema(settings)
    safe_limit = max(1, min(int(limit), 50))
    connection = psycopg2.connect(**settings.db_config)
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT ticket_id, equipment_id, fault_symptom, severity,
                           recommended_action, status, approved_at, created_at
                    FROM maintidoc_tickets
                    WHERE equipment_id = %s AND status IN ('created', 'open', 'in_progress')
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (equipment_id, safe_limit),
                )
                return [_row_to_dict(cursor, row) for row in cursor.fetchall()]
    finally:
        connection.close()


def create_maintenance_ticket(
    settings: MaintiDocSettings,
    draft: Mapping[str, Any],
    approved_by: str,
) -> dict[str, Any]:
    """Persist a ticket only when the caller supplies an explicit human approver."""
    approver = approved_by.strip()
    if not approver:
        raise PermissionError("A human approver is required before creating a ticket.")
    normalised = validate_ticket_draft(draft)
    if not normalised["fault_symptom"]:
        raise ValueError("A ticket requires a fault or symptom.")
    ensure_maintenance_schema(settings)
    ticket_id = f"MD-{uuid4().hex[:12].upper()}"
    approved_at = datetime.now(timezone.utc)
    connection = psycopg2.connect(**settings.db_config)
    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    INSERT INTO maintidoc_tickets (
                        ticket_id, equipment_id, fault_symptom, severity,
                        recommended_action, source_references, draft,
                        status, approved_by, approved_at
                    ) VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb,
                              'created', %s, %s)
                    """,
                    (
                        ticket_id,
                        normalised["equipment_id"],
                        normalised["fault_symptom"],
                        normalised["severity"],
                        normalised["recommended_action"],
                        json.dumps(normalised["source_references"], ensure_ascii=False),
                        json.dumps(normalised, ensure_ascii=False),
                        approver,
                        approved_at,
                    ),
                )
    finally:
        connection.close()
    return {
        **normalised,
        "ticket_id": ticket_id,
        "status": "created",
        "approved_by": approver,
        "approved_at": approved_at.isoformat(),
    }


def verify_runtime(
    settings: MaintiDocSettings,
    ollama_client: ollama.Client,
    required_models: Iterable[str],
) -> str:
    try:
        connection = psycopg2.connect(**settings.db_config)
    except psycopg2.Error as error:
        raise RuntimeError(
            "PostgreSQL is unavailable. Check DB_* in the project .env and start the database."
        ) from error

    try:
        with connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
                extension = cursor.fetchone()
    finally:
        connection.close()

    if extension is None:
        raise RuntimeError("The pgvector extension is not enabled in the configured database.")

    ensure_maintenance_schema(settings)

    available_models = {model.model for model in ollama_client.list().models}
    missing_models = [
        name for name in required_models
        if name not in available_models and f"{name}:latest" not in available_models
    ]
    if missing_models:
        raise RuntimeError(
            "Required Ollama models are missing: "
            f"{', '.join(missing_models)}. Pull them with `ollama pull <model>`."
        )

    return str(extension[0])
