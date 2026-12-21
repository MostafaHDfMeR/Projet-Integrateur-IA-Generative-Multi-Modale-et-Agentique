from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

EMBEDDING_MODEL = "nomic-embed-text"
EMBEDDING_DIM = 768
CLIP_IMAGE_MODEL = "Qdrant/clip-ViT-B-32-vision"
CLIP_TEXT_MODEL = "Qdrant/clip-ViT-B-32-text"
CLIP_VECTOR_DIM = 512
DOCUMENT_ID_METADATA_KEY = "maintidoc_document_id"
TEXT_TABLE_NAME = "maintidoc_documents"
IMAGE_TABLE_NAME = "maintidoc_image_clip"

# Shared retrieval and conversation contracts.
# Conservative starting floor from the labelled sample-paper calibration smoke
# set. Re-run scripts/calibrate_retrieval_thresholds.py with representative
# manuals before changing this value for another corpus.
TEXT_RELEVANCE_THRESHOLD = 0.54
CLIP_RELEVANCE_THRESHOLD = 0.24
MAX_HISTORY_EXCHANGES = 4


@dataclass(frozen=True)
class MaintiDocSettings:
    project_root: Path
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str
    ollama_base_url: str
    llm_model: str
    agent_model: str
    vlm_model: str

    @property
    def db_config(self) -> dict[str, str | int]:
        return {
            "host": self.db_host,
            "port": self.db_port,
            "dbname": self.db_name,
            "user": self.db_user,
            "password": self.db_password,
        }


def load_settings(project_root: Path | None = None) -> MaintiDocSettings:
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    load_dotenv(root / ".env")

    return MaintiDocSettings(
        project_root=root,
        db_host=os.getenv("DB_HOST", "localhost"),
        db_port=int(os.getenv("DB_PORT", "5432")),
        db_name=os.getenv("DB_NAME", "maintidoc"),
        db_user=os.getenv("DB_USER", "postgres"),
        db_password=os.getenv("DB_PASSWORD", ""),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        llm_model=os.getenv("LLM_MODEL", "qwen:latest"),
        agent_model=os.getenv("AGENT_MODEL", "qwen3:latest"),
        vlm_model=os.getenv("VLM_MODEL", "qwen3-vl:2b-instruct"),
    )
