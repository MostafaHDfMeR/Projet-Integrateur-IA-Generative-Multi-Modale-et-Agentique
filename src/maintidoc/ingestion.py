from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import sys
import tempfile
import types
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import ollama
import pymupdf as fitz
from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.vector_stores.postgres import PGVectorStore

from .config import (
    CLIP_IMAGE_MODEL,
    CLIP_TEXT_MODEL,
    CLIP_VECTOR_DIM,
    DOCUMENT_ID_METADATA_KEY,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    IMAGE_TABLE_NAME,
    TEXT_TABLE_NAME,
    MaintiDocSettings,
    load_settings,
)
from .services import verify_runtime

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
TEXT_CHUNK_SIZE = 1024
TEXT_CHUNK_OVERLAP = 200
TEXT_EMBED_BATCH_SIZE = 32
IMAGE_EMBED_BATCH_SIZE = 8
CAPTION_PROMPT = (
    "Describe the visible content of this image in one concise factual sentence. "
    "Do not infer details that are not visible."
)

ProgressCallback = Callable[[str, float], None]


@dataclass(frozen=True)
class IngestionResult:
    document_id: str
    filename: str
    page_count: int
    text_chunks: int
    tables: int
    images: int
    captions: int


def document_id_for(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def _report(progress: ProgressCallback | None, label: str, fraction: float) -> None:
    if progress is not None:
        progress(label, fraction)


def _table_to_markdown(table: Any) -> str:
    rows = table.extract()
    if not rows:
        return ""

    clean_rows = [
        [str(cell).strip() if cell is not None else "" for cell in row]
        for row in rows
    ]
    column_count = max(len(row) for row in clean_rows)
    clean_rows = [row + [""] * (column_count - len(row)) for row in clean_rows]
    widths = [
        max(len(row[index]) for row in clean_rows)
        for index in range(column_count)
    ]

    def format_row(row: list[str]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(row)
        ) + " |"

    header = format_row(clean_rows[0])
    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    body = [format_row(row) for row in clean_rows[1:]]
    return "\n".join([header, separator, *body])


def _extract_pdf(
    pdf_bytes: bytes,
    filename: str,
    document_id: str,
    image_dir: Path,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    try:
        document = fitz.open(stream=pdf_bytes, filetype="pdf")
    except (fitz.FileDataError, RuntimeError) as error:
        raise ValueError("The uploaded file is not a readable PDF.") from error

    if document.needs_pass:
        document.close()
        raise ValueError("Password-protected PDFs are not supported.")

    page_count = document.page_count
    text_documents: list[dict[str, Any]] = []
    table_documents: list[dict[str, Any]] = []
    image_records: list[dict[str, Any]] = []

    try:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            if page_text:
                text_documents.append(
                    {
                        "text": page_text,
                        "metadata": {
                            "source": filename,
                            "page": page_number,
                            "content_type": "text",
                            DOCUMENT_ID_METADATA_KEY: document_id,
                        },
                    }
                )

            for table_index, table in enumerate(page.find_tables().tables, start=1):
                table_text = _table_to_markdown(table)
                if table_text:
                    table_documents.append(
                        {
                            "text": table_text,
                            "metadata": {
                                "source": filename,
                                "page": page_number,
                                "content_type": "table",
                                "table_index": table_index,
                                DOCUMENT_ID_METADATA_KEY: document_id,
                            },
                        }
                    )

            for image_index, image_info in enumerate(page.get_images(full=True), start=1):
                xref = image_info[0]
                extracted = document.extract_image(xref)
                image_bytes = extracted["image"]
                extension = extracted["ext"]
                image_name = (
                    f"page-{page_number:04d}-image-{image_index:04d}-"
                    f"xref-{xref}.{extension}"
                )
                image_path = image_dir / image_name
                image_path.write_bytes(image_bytes)
                image_records.append(
                    {
                        "path": image_path,
                        "image_bytes": image_bytes,
                        "page": page_number,
                        "image_index": image_index,
                        "xref": xref,
                        "source": filename,
                        "image_path": f"{filename}#page={page_number}&image={image_index}",
                        "document_id": document_id,
                    }
                )
    finally:
        document.close()

    return page_count, text_documents, table_documents, image_records


def _make_text_nodes(
    text_documents: list[dict[str, Any]],
    table_documents: list[dict[str, Any]],
    document_id: str,
) -> tuple[list[TextNode], int]:
    splitter = SentenceSplitter(
        chunk_size=TEXT_CHUNK_SIZE,
        chunk_overlap=TEXT_CHUNK_OVERLAP,
    )
    source_documents = [
        Document(text=item["text"], metadata=item["metadata"])
        for item in text_documents
    ]
    text_nodes = splitter.get_nodes_from_documents(source_documents)
    page_chunk_counts: defaultdict[int, int] = defaultdict(int)

    for node in text_nodes:
        page = int(node.metadata["page"])
        chunk_index = page_chunk_counts[page]
        page_chunk_counts[page] += 1
        node.metadata[DOCUMENT_ID_METADATA_KEY] = document_id
        node.id_ = _stable_node_id(
            document_id,
            "text",
            page,
            chunk_index,
            node.get_content(),
        )

    table_nodes = []
    for table_index, item in enumerate(table_documents, start=1):
        page = int(item["metadata"]["page"])
        metadata = {**item["metadata"], "document_id": document_id}
        table_nodes.append(
            TextNode(
                id_=_stable_node_id(document_id, "table", page, table_index, item["text"]),
                text=item["text"],
                metadata=metadata,
            )
        )

    return [*text_nodes, *table_nodes], len(text_nodes)


def _stable_node_id(
    document_id: str,
    kind: str,
    page: int,
    index: int,
    text: str,
) -> str:
    payload = f"{document_id}:{kind}:{page}:{index}:{text[:500]}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _embed_text_nodes(
    nodes: list[TextNode],
    ollama_client: ollama.Client,
) -> None:
    for start in range(0, len(nodes), TEXT_EMBED_BATCH_SIZE):
        batch = nodes[start : start + TEXT_EMBED_BATCH_SIZE]
        contents = [node.get_content(metadata_mode=MetadataMode.EMBED) for node in batch]
        response = ollama_client.embed(model=EMBEDDING_MODEL, input=contents)
        vectors = response.embeddings
        if len(vectors) != len(batch):
            raise RuntimeError("The number of text embeddings does not match the nodes.")
        if any(len(vector) != EMBEDDING_DIM for vector in vectors):
            raise RuntimeError(
                f"Text embeddings must have {EMBEDDING_DIM} dimensions."
            )
        for node, vector in zip(batch, vectors):
            node.embedding = vector


def _prepare_fastembed_import() -> None:
    # Load only FastEmbed's dense modules; its package initializer imports an unused
    # sparse mmh3 extension that is blocked by this Windows machine's policy.
    if "fastembed" not in sys.modules:
        fastembed_spec = find_spec("fastembed")
        if fastembed_spec is None or fastembed_spec.submodule_search_locations is None:
            raise ImportError("FastEmbed is not installed in the active environment.")
        fastembed_package = types.ModuleType("fastembed")
        fastembed_package.__path__ = list(fastembed_spec.submodule_search_locations)
        fastembed_package.__package__ = "fastembed"
        fastembed_package.__spec__ = fastembed_spec
        sys.modules["fastembed"] = fastembed_package


def load_fastembed_image_encoder() -> Any:
    _prepare_fastembed_import()
    from fastembed.image import ImageEmbedding

    return ImageEmbedding(model_name=CLIP_IMAGE_MODEL)


def load_fastembed_text_encoder() -> Any:
    _prepare_fastembed_import()
    import fastembed.image  # Prime shared preprocessing modules before text imports.

    from fastembed.text import TextEmbedding

    return TextEmbedding(model_name=CLIP_TEXT_MODEL)


def _embed_images(image_records: list[dict[str, Any]]) -> list[list[float]]:
    if not image_records:
        return []

    encoder = load_fastembed_image_encoder()
    vectors: list[list[float]] = []
    for start in range(0, len(image_records), IMAGE_EMBED_BATCH_SIZE):
        batch = image_records[start : start + IMAGE_EMBED_BATCH_SIZE]
        batch_vectors = list(encoder.embed([str(record["path"]) for record in batch]))
        if len(batch_vectors) != len(batch):
            raise RuntimeError("The number of CLIP vectors does not match the images.")
        for vector in batch_vectors:
            values = vector.tolist()
            if len(values) != CLIP_VECTOR_DIM:
                raise RuntimeError(
                    f"CLIP image vectors must have {CLIP_VECTOR_DIM} dimensions."
                )
            vectors.append(values)
    return vectors


def _caption_images(
    image_records: list[dict[str, Any]],
    ollama_client: ollama.Client,
    settings: MaintiDocSettings,
) -> None:
    for record in image_records:
        caption = ""
        for attempt in range(2):
            response = ollama_client.chat(
                model=settings.vlm_model,
                messages=[
                    {
                        "role": "user",
                        "content": CAPTION_PROMPT,
                        "images": [record["image_bytes"]],
                    }
                ],
                options={
                    "temperature": 0,
                    "seed": 42,
                    "num_ctx": 8192,
                    "num_predict": 2048,
                },
                think=False,
            )
            caption = response.message.content.strip()
            if caption:
                break
            if attempt == 0:
                continue

        if not caption:
            raise RuntimeError(
                f"Ollama returned no image caption for {record['image_path']} "
                "after one retry."
            )
        record["caption"] = caption


def _make_caption_nodes(
    image_records: list[dict[str, Any]],
    image_vectors: list[list[float]],
    ollama_client: ollama.Client,
) -> tuple[list[TextNode], list[TextNode]]:
    if not image_records:
        return [], []

    response = ollama_client.embed(
        model=EMBEDDING_MODEL,
        input=[record["caption"] for record in image_records],
    )
    caption_vectors = response.embeddings
    if len(caption_vectors) != len(image_records):
        raise RuntimeError("The number of caption embeddings does not match the images.")
    if any(len(vector) != EMBEDDING_DIM for vector in caption_vectors):
        raise RuntimeError(
            f"Caption embeddings must have {EMBEDDING_DIM} dimensions."
        )

    caption_nodes = []
    clip_nodes = []
    for record, caption_vector, clip_vector in zip(
        image_records,
        caption_vectors,
        image_vectors,
    ):
        metadata = {
            "source": record["source"],
            "page": record["page"],
            "image_path": record["image_path"],
            "content_type": "image_caption",
            "clip_model": CLIP_IMAGE_MODEL,
            DOCUMENT_ID_METADATA_KEY: record["document_id"],
        }
        node_id = _stable_node_id(
            record["document_id"],
            "image",
            record["page"],
            record["image_index"],
            record["image_path"],
        )
        caption_node = TextNode(
            id_=node_id,
            text=record["caption"],
            metadata=metadata,
        )
        caption_node.embedding = caption_vector
        caption_nodes.append(caption_node)

        clip_node = TextNode(
            id_=node_id,
            text=record["caption"],
            metadata=metadata,
        )
        clip_node.embedding = clip_vector
        clip_nodes.append(clip_node)

    return caption_nodes, clip_nodes


def _make_vector_store(
    settings: MaintiDocSettings,
    table_name: str,
    embedding_dimension: int,
) -> PGVectorStore:
    return PGVectorStore.from_params(
        host=settings.db_host,
        port=str(settings.db_port),
        database=settings.db_name,
        user=settings.db_user,
        password=settings.db_password,
        table_name=table_name,
        schema_name="public",
        embed_dim=embedding_dimension,
        perform_setup=True,
    )


def index_pdf(
    pdf_bytes: bytes,
    filename: str,
    progress: ProgressCallback | None = None,
    settings: MaintiDocSettings | None = None,
    ollama_client: ollama.Client | None = None,
) -> IngestionResult:
    if not pdf_bytes:
        raise ValueError("The uploaded PDF is empty.")
    if len(pdf_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("The PDF exceeds the 25 MB upload limit.")
    if Path(filename).suffix.lower() != ".pdf":
        raise ValueError("Upload a file with the .pdf extension.")

    safe_filename = Path(filename).name
    active_settings = settings or load_settings()
    client = ollama_client or ollama.Client(host=active_settings.ollama_base_url)
    document_id = document_id_for(pdf_bytes)

    _report(progress, "Checking PostgreSQL, pgvector, and Ollama models", 0.03)
    verify_runtime(
        active_settings,
        client,
        [
            EMBEDDING_MODEL,
            active_settings.vlm_model,
            active_settings.llm_model,
            active_settings.agent_model,
        ],
    )

    with tempfile.TemporaryDirectory(prefix="maintidoc-images-") as image_directory:
        _report(progress, "Extracting PDF text, tables, and images", 0.12)
        page_count, text_documents, table_documents, image_records = _extract_pdf(
            pdf_bytes,
            safe_filename,
            document_id,
            Path(image_directory),
        )
        if not text_documents and not table_documents and not image_records:
            raise ValueError("No searchable text, tables, or images were found in the PDF.")

        text_nodes, text_chunk_count = _make_text_nodes(
            text_documents,
            table_documents,
            document_id,
        )
        _report(progress, "Embedding document text and tables", 0.28)
        _embed_text_nodes(text_nodes, client)

        _report(progress, "Calculating CLIP image vectors", 0.43)
        image_vectors = _embed_images(image_records)

        _report(progress, "Writing image descriptions", 0.60)
        _caption_images(image_records, client, active_settings)
        _report(progress, "Embedding image descriptions", 0.76)
        caption_nodes, clip_nodes = _make_caption_nodes(
            image_records,
            image_vectors,
            client,
        )

        all_text_nodes = [*text_nodes, *caption_nodes]
        if all_text_nodes:
            text_store = _make_vector_store(
                active_settings,
                TEXT_TABLE_NAME,
                EMBEDDING_DIM,
            )
            text_ids = [node.node_id for node in all_text_nodes]
            text_store.delete_nodes(node_ids=text_ids)
            stored_text_ids = text_store.add(all_text_nodes)
            if len(stored_text_ids) != len(all_text_nodes):
                raise RuntimeError("PGVector did not store every text/caption node.")

        if clip_nodes:
            clip_store = _make_vector_store(
                active_settings,
                IMAGE_TABLE_NAME,
                CLIP_VECTOR_DIM,
            )
            clip_ids = [node.node_id for node in clip_nodes]
            clip_store.delete_nodes(node_ids=clip_ids)
            stored_clip_ids = clip_store.add(clip_nodes)
            if len(stored_clip_ids) != len(clip_nodes):
                raise RuntimeError("PGVector did not store every CLIP image vector.")

    _report(progress, "Indexing complete", 1.0)
    return IngestionResult(
        document_id=document_id,
        filename=safe_filename,
        page_count=page_count,
        text_chunks=text_chunk_count,
        tables=len(table_documents),
        images=len(image_records),
        captions=len(caption_nodes),
    )
