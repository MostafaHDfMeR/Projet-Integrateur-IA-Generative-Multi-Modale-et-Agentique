import re
from collections.abc import Sequence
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
MAX_FULL_DOCUMENT_CONTEXT_CHARS = 8000
MAX_OVERVIEW_PASSAGES = 5

_OVERVIEW_REQUEST_PATTERNS = (
    re.compile(r"\b(?:summary|summar(?:ize|ise)|overview)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:purpose|main idea|what is this (?:document|pdf|letter|cv) about)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:résumé|résumer|résume|synthèse|synthese)\b", re.IGNORECASE),
    re.compile(r"\b(?:objectif|but|sujet|objet)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:list|liste|lister|listez)\b.{0,60}"
        r"\b(?:key|important|main|information|informations|infos?|details|"
        r"points|éléments|renseignements)\b",
        re.IGNORECASE,
    ),
)


def is_document_overview_request(question: str) -> bool:
    return any(pattern.search(question) for pattern in _OVERVIEW_REQUEST_PATTERNS)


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
        query_variants: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        question = question.strip()
        if not question:
            raise ValueError("The question cannot be empty.")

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

        query_texts = list(
            dict.fromkeys(
                query_text.strip()
                for query_text in (question, *query_variants)
                if query_text.strip()
            )
        )
        matching_nodes: dict[str, tuple[Any, float]] = {}
        for query_text in query_texts:
            embedding_response = self.ollama_client.embed(
                model=EMBEDDING_MODEL,
                input=query_text,
            )
            query_embedding = embedding_response.embeddings[0]
            if len(query_embedding) != EMBEDDING_DIM:
                raise RuntimeError(
                    f"Query embeddings must have {EMBEDDING_DIM} dimensions, "
                    f"not {len(query_embedding)}."
                )

            result = self.vector_store.query(
                VectorStoreQuery(
                    query_embedding=query_embedding,
                    similarity_top_k=TOP_K,
                    filters=filters,
                )
            )
            for node, score in zip(result.nodes or [], result.similarities or []):
                if score is None:
                    continue
                previous = matching_nodes.get(node.node_id)
                if previous is None or score > previous[1]:
                    matching_nodes[node.node_id] = (node, float(score))

        unique_evidence: list[dict[str, Any]] = []
        for node, score in sorted(
            matching_nodes.values(),
            key=lambda match: match[1],
            reverse=True,
        ):
            source = node.metadata.get("source")
            page = node.metadata.get("page")
            if not source or page is None:
                raise RuntimeError(
                    f"Node {node.node_id} is missing source/page metadata."
                )

            content = node.get_content().strip()
            if not content:
                continue

            unique_evidence.append(
                {
                    "node_id": node.node_id,
                    "score": score,
                    "source": str(source),
                    "page": int(page),
                    "content_type": node.metadata.get("content_type", "unknown"),
                    "image_path": node.metadata.get("image_path"),
                    "content": content,
                }
            )

        return [
            item
            for item in unique_evidence
            if item["score"] >= MIN_SIMILARITY
        ][:TOP_K]

    def retrieve_document_overview(
        self,
        document_id: str,
        full_page: bool = False,
    ) -> list[dict[str, Any]]:
        if not document_id:
            raise ValueError("A document ID is required for overview retrieval.")

        nodes = self.vector_store.get_nodes(
            filters=MetadataFilters(
                filters=[
                    MetadataFilter(
                        key=DOCUMENT_ID_METADATA_KEY,
                        value=document_id,
                        operator=FilterOperator.EQ,
                    )
                ]
            )
        )

        nodes_by_page: dict[int, Any] = {}
        for node in nodes:
            if node.metadata.get(DOCUMENT_ID_METADATA_KEY) != document_id:
                continue
            if node.metadata.get("content_type", "text") not in {"text", "table"}:
                continue

            content = node.get_content().strip()
            if not content:
                continue

            source = node.metadata.get("source")
            page_value = node.metadata.get("page")
            if not source or page_value is None:
                raise RuntimeError(
                    f"Node {node.node_id} is missing source/page metadata."
                )
            try:
                page = int(page_value)
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    f"Node {node.node_id} has an invalid page number."
                ) from error

            current = nodes_by_page.get(page)
            if current is None or (
                node.metadata.get("content_type", "text") == "text"
                and current.metadata.get("content_type", "text") != "text"
            ):
                nodes_by_page[page] = node

        ordered_nodes = [nodes_by_page[page] for page in sorted(nodes_by_page)]
        if len(ordered_nodes) > MAX_OVERVIEW_PASSAGES:
            last_index = len(ordered_nodes) - 1
            selected_indices = {
                round(index * last_index / (MAX_OVERVIEW_PASSAGES - 1))
                for index in range(MAX_OVERVIEW_PASSAGES)
            }
            ordered_nodes = [
                node
                for index, node in enumerate(ordered_nodes)
                if index in selected_indices
            ]

        evidence = []
        for node in ordered_nodes:
            evidence.append(
                {
                    "node_id": node.node_id,
                    "score": None,
                    "retrieval_method": (
                        "full_document" if full_page else "document_overview"
                    ),
                    "source": str(node.metadata["source"]),
                    "page": int(node.metadata["page"]),
                    "content_type": node.metadata.get("content_type", "text"),
                    "image_path": node.metadata.get("image_path"),
                    "content": node.get_content().strip(),
                }
            )
        return evidence

    def answer_question(
        self,
        question: str,
        document_id: str | None = None,
        page_count: int | None = None,
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("The question cannot be empty.")

        use_document_context = (
            document_id is not None
            and is_document_overview_request(question)
        )
        if use_document_context:
            is_overview = True
            retrieved_evidence = self.retrieve_document_overview(
                document_id,
                full_page=page_count == 1,
            )
        else:
            is_overview = False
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

        evidence = (
            retrieved_evidence
            if is_overview
            else retrieved_evidence[:1]
        )
        sources = []

        for item in evidence:
            citation = f"[{item['source']}, p. {item['page']}]"
            if citation not in sources:
                sources.append(citation)

        if is_overview:
            context_limit = (
                MAX_FULL_DOCUMENT_CONTEXT_CHARS
                if page_count == 1
                else MAX_CONTEXT_CHARS_PER_PASSAGE
            )
            excerpts = "\n\n".join(
                f"[{item['source']}, p. {item['page']}]\n"
                f"{item['content'][:context_limit]}"
                for item in evidence
            )
            user_prompt = (
                f"Document excerpts:\n{excerpts}\n\n"
                f"Request: {question}\n"
                "Give a concise overview using only facts in these excerpts. "
                "Do not add outside information. If the excerpts do not cover "
                "part of the request, state that limitation."
            )
            system_content = (
                "Answer the request using only the supplied excerpts. Write in "
                "the same language as the question. Do not add outside facts."
            )
        else:
            user_prompt = (
                f"Document text:\n"
                f"{evidence[0]['content'][:MAX_CONTEXT_CHARS_PER_PASSAGE]}\n\n"
                f"Question: {question}\n"
                "Answer the specific question directly in one complete sentence. "
                "Use only directly relevant facts stated in this passage. Do not "
                "summarize the document or discuss related concepts. Do not reproduce "
                "an incomplete fragment. If the passage does not answer, say that "
                "there is not enough information."
            )
            system_content = (
                "Answer the exact question from the provided document passage "
                "only. Write complete sentences, use the same language as the "
                "question, and do not add outside facts or unrelated topics."
            )

        response = self.ollama_client.chat(
            model=self.settings.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": system_content,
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
