from typing import Any

import ollama
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)
from llama_index.vector_stores.postgres import PGVectorStore

from .config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    DOCUMENT_ID_METADATA_KEY,
    TEXT_TABLE_NAME,
    MaintiDocSettings,
    load_settings,
)
from .services import verify_runtime

TOP_K = 5
MIN_SIMILARITY = 0.55
MAX_CONTEXT_CHARS_PER_PASSAGE = 650


class RAGPipeline:
    def __init__(
        self,
        settings: MaintiDocSettings | None = None,
        ollama_client: ollama.Client | None = None,
        vector_store: Any | None = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.ollama_client = ollama_client or ollama.Client(
            host=self.settings.ollama_base_url
        )
        self._vector_store = vector_store

    @property
    def vector_store(self) -> Any:
        if self._vector_store is None:
            self._vector_store = PGVectorStore.from_params(
                host=self.settings.db_host,
                port=str(self.settings.db_port),
                database=self.settings.db_name,
                user=self.settings.db_user,
                password=self.settings.db_password,
                table_name=TEXT_TABLE_NAME,
                schema_name="public",
                embed_dim=EMBEDDING_DIM,
                perform_setup=False,
            )
        return self._vector_store

    def check_services(self) -> str:
        return verify_runtime(
            self.settings,
            self.ollama_client,
            [self.settings.llm_model, EMBEDDING_MODEL],
        )

    def retrieve_evidence(
        self,
        question: str,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        question = question.strip()
        if not question:
            raise ValueError("The question cannot be empty.")

        embedding_response = self.ollama_client.embed(
            model=EMBEDDING_MODEL,
            input=question,
        )
        query_embedding = embedding_response.embeddings[0]
        if len(query_embedding) != EMBEDDING_DIM:
            raise RuntimeError(
                f"Query embeddings must have {EMBEDDING_DIM} dimensions, "
                f"not {len(query_embedding)}."
            )

        filters = None
        if document_id is not None:
            filters = MetadataFilters(
                filters=[
                    MetadataFilter(
                        key=DOCUMENT_ID_METADATA_KEY,
                        value=document_id,
                        operator=FilterOperator.EQ,
                    )
                ]
            )

        result = self.vector_store.query(
            VectorStoreQuery(
                query_embedding=query_embedding,
                similarity_top_k=TOP_K,
                filters=filters,
            )
        )

        unique_evidence: list[dict[str, Any]] = []
        seen_node_ids: set[str] = set()
        for node, score in zip(result.nodes or [], result.similarities or []):
            if score is None or node.node_id in seen_node_ids:
                continue

            source = node.metadata.get("source")
            page = node.metadata.get("page")
            if not source or page is None:
                raise RuntimeError(
                    f"Node {node.node_id} is missing source/page metadata."
                )

            content = node.get_content().strip()
            if not content:
                continue

            seen_node_ids.add(node.node_id)
            unique_evidence.append(
                {
                    "node_id": node.node_id,
                    "score": float(score),
                    "source": str(source),
                    "page": int(page),
                    "content_type": node.metadata.get("content_type", "unknown"),
                    "image_path": node.metadata.get("image_path"),
                    "content": content,
                }
            )

        return [
            item for item in unique_evidence if item["score"] >= MIN_SIMILARITY
        ]

    def answer_question(
        self,
        question: str,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("The question cannot be empty.")

        retrieved_evidence = self.retrieve_evidence(
            question,
            document_id=document_id,
        )
        if not retrieved_evidence:
            return {
                "answer": self._abstention_message(question),
                "evidence": [],
                "sources": [],
                "abstained": True,
            }

        evidence = retrieved_evidence[:1]
        sources = []

        for item in evidence:
            citation = f"[{item['source']}, p. {item['page']}]"
            if citation not in sources:
                sources.append(citation)

        user_prompt = (
            f"Document text:\n{evidence[0]['content'][:MAX_CONTEXT_CHARS_PER_PASSAGE]}\n\n"
            f"Question: {question}\n"
            "Answer the specific question directly in one complete sentence. "
            "Use only directly relevant facts stated in this passage. Do not "
            "summarize the document or discuss related concepts. Do not reproduce "
            "an incomplete fragment. If the passage does not answer, say that "
            "there is not enough information."
        )

        response = self.ollama_client.chat(
            model=self.settings.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Answer the exact question from the provided document passage "
                        "only. Write complete sentences, use the same language as the "
                        "question, and do not add outside facts or unrelated topics."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": 0,
                "seed": 42,
                "num_ctx": 4096,
                "num_predict": 256,
            },
            think=False,
        )
        answer = response.message.content.strip()
        if not answer:
            raise RuntimeError(
                "Ollama returned an empty answer "
                f"(done_reason={response.done_reason}, output_tokens={response.eval_count})."
            )

        if sources:
            answer += "\n\nSources: " + "; ".join(sources)

        return {
            "answer": answer,
            "evidence": evidence,
            "sources": sources,
            "abstained": not bool(evidence),
        }

    @staticmethod
    def _abstention_message(question: str) -> str:
        french_markers = (
            "comment",
            "pourquoi",
            "quand",
            "quelle",
            "quelles",
            "quel",
            "quels",
            "où",
            "est-ce",
            "dans le document",
        )
        if any(marker in question.casefold() for marker in french_markers):
            return (
                "Le document ne fournit pas suffisamment d'informations "
                "pertinentes pour répondre à cette question."
            )
        return "The document does not provide enough relevant information to answer this question."
