from collections.abc import Iterable

import ollama
import psycopg2

from .config import MaintiDocSettings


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
