import json
import re
from collections.abc import Callable, Sequence
from typing import Any

import ollama
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)
from llama_index.vector_stores.postgres import PGVectorStore

from .config import (
    CLIP_VECTOR_DIM,
    DOCUMENT_ID_METADATA_KEY,
    IMAGE_TABLE_NAME,
    MaintiDocSettings,
    load_settings,
)
from .ingestion import load_fastembed_text_encoder
from .rag import (
    MAX_FULL_DOCUMENT_CONTEXT_CHARS,
    RAGPipeline,
    is_document_overview_request,
)

MAX_HISTORY_MESSAGES = 8
MAX_FIGURE_RESULTS = 3
MIN_CLIP_SIMILARITY = 0.25
_RELATED_ACTION_PATTERN = re.compile(
    r"\b(?:advice|recommend(?:ation|ations)?|suggest(?:ion|ions)?|"
    r"improv(?:e|ed|ement|ements|ing)|better|should|"
    r"conseil|conseils|recommander|recommandation|suggestion|"
    r"améliorer|amélioration|devrais|devrait)\b",
    re.IGNORECASE,
)
_DOCUMENT_REFERENCE_PATTERN = re.compile(
    r"\b(?:(?:based on|about|for|in) )?(?:this|the|my) "
    r"(?:document|pdf|cv|resume|résumé|letter|cover letter)\b"
    r"|\b(?:ce|cette|mon|ma|le|la) "
    r"(?:document|pdf|cv|resume|résumé|lettre)\b",
    re.IGNORECASE,
)
AgentFactory = Callable[..., Any]


def is_related_context_request(question: str) -> bool:
    return bool(
        _RELATED_ACTION_PATTERN.search(question)
        and _DOCUMENT_REFERENCE_PATTERN.search(question)
    )


def _history_messages(history: Sequence[dict[str, str]]) -> list[HumanMessage | AIMessage]:
    messages: list[HumanMessage | AIMessage] = []
    for item in history:
        role = item.get("role")
        content = item.get("content", "").strip()
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages[-MAX_HISTORY_MESSAGES:]


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            str(block["text"])
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        ).strip()
    return ""


class AgenticRAGPipeline:
    def __init__(
        self,
        settings: MaintiDocSettings | None = None,
        rag_pipeline: RAGPipeline | None = None,
        ollama_client: ollama.Client | None = None,
        image_vector_store: Any | None = None,
        clip_text_encoder: Any | None = None,
        agent_factory: AgentFactory = create_agent,
    ) -> None:
        self.settings = settings or load_settings()
        self.rag_pipeline = rag_pipeline or RAGPipeline(
            settings=self.settings,
            ollama_client=ollama_client,
        )
        self._image_vector_store = image_vector_store
        self._clip_text_encoder = clip_text_encoder
        self.agent_factory = agent_factory
        self.model = ChatOllama(
            model=self.settings.agent_model,
            base_url=self.settings.ollama_base_url,
            temperature=0,
            seed=42,
            num_ctx=8192,
            num_predict=512,
            reasoning=False,
        )

    def check_services(self) -> str:
        vector_version = self.rag_pipeline.check_services()
        available_models = {
            model.model for model in self.rag_pipeline.ollama_client.list().models
        }
        configured_agent_model = self.settings.agent_model
        if (
            configured_agent_model not in available_models
            and f"{configured_agent_model}:latest" not in available_models
        ):
            raise RuntimeError(
                f"LangChain agent model '{configured_agent_model}' is missing. "
                f"Pull it with `ollama pull {configured_agent_model}`."
            )
        return vector_version

    @property
    def image_vector_store(self) -> Any:
        if self._image_vector_store is None:
            self._image_vector_store = PGVectorStore.from_params(
                host=self.settings.db_host,
                port=str(self.settings.db_port),
                database=self.settings.db_name,
                user=self.settings.db_user,
                password=self.settings.db_password,
                table_name=IMAGE_TABLE_NAME,
                schema_name="public",
                embed_dim=CLIP_VECTOR_DIM,
                perform_setup=False,
            )
        return self._image_vector_store

    @property
    def clip_text_encoder(self) -> Any:
        if self._clip_text_encoder is None:
            self._clip_text_encoder = load_fastembed_text_encoder()
        return self._clip_text_encoder

    def search_text(
        self,
        question: str,
        document_id: str,
        query_variants: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        return self.rag_pipeline.retrieve_evidence(
            question,
            document_id=document_id,
            query_variants=query_variants,
        )

    def search_figures(
        self,
        question: str,
        document_id: str,
    ) -> list[dict[str, Any]]:
        if not question.strip():
            raise ValueError("The figure search question cannot be empty.")
        if not document_id:
            raise ValueError("A document ID is required for figure search.")

        vector = list(next(self.clip_text_encoder.query_embed(question)))
        if len(vector) != CLIP_VECTOR_DIM:
            raise RuntimeError(
                f"CLIP query embeddings must have {CLIP_VECTOR_DIM} dimensions, "
                f"not {len(vector)}."
            )

        result = self.image_vector_store.query(
            VectorStoreQuery(
                query_embedding=vector,
                similarity_top_k=MAX_FIGURE_RESULTS,
                filters=MetadataFilters(
                    filters=[
                        MetadataFilter(
                            key=DOCUMENT_ID_METADATA_KEY,
                            value=document_id,
                            operator=FilterOperator.EQ,
                        )
                    ]
                ),
            )
        )

        evidence = []
        seen_node_ids: set[str] = set()
        for node, score in zip(result.nodes or [], result.similarities or []):
            if (
                score is None
                or score < MIN_CLIP_SIMILARITY
                or node.node_id in seen_node_ids
            ):
                continue
            source = node.metadata.get("source")
            page = node.metadata.get("page")
            content = node.get_content().strip()
            if not source or page is None or not content:
                raise RuntimeError(
                    f"Image node {node.node_id} is missing source, page, or caption."
                )
            seen_node_ids.add(node.node_id)
            evidence.append(
                {
                    "node_id": node.node_id,
                    "score": float(score),
                    "source": str(source),
                    "page": int(page),
                    "content_type": "image",
                    "image_path": node.metadata.get("image_path"),
                    "content": content,
                }
            )
        return evidence

    def answer_question(
        self,
        question: str,
        document_id: str,
        history: Sequence[dict[str, str]] | None = None,
        page_count: int | None = None,
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("The question cannot be empty.")
        if not document_id:
            raise ValueError("A document ID is required for agentic retrieval.")

        evidence_by_tool: dict[str, list[dict[str, Any]]] = {}
        tools_used: list[str] = []
        overview_request = is_document_overview_request(question)
        related_context_request = is_related_context_request(question)
        full_page_context = page_count == 1 and (
            overview_request or related_context_request
        )

        @tool
        def search_document_text(query: str) -> str:
            """Search text, tables, and indexed figure descriptions in this PDF."""
            if overview_request or full_page_context:
                evidence = self.rag_pipeline.retrieve_document_overview(
                    document_id,
                    full_page=full_page_context,
                )
            else:
                evidence = self.search_text(
                    query,
                    document_id,
                    query_variants=[question],
                )
            evidence_by_tool["search_document_text"] = evidence
            tools_used.append("search_document_text")
            return self._serialize_evidence(evidence)

        @tool
        def search_document_figures(query: str) -> str:
            """Search this PDF's figures using CLIP text-to-image similarity."""
            evidence = self.search_figures(query, document_id)
            evidence_by_tool["search_document_figures"] = evidence
            tools_used.append("search_document_figures")
            return self._serialize_evidence(evidence)

        agent = self.agent_factory(
            model=self.model,
            tools=(
                [search_document_text]
                if overview_request
                else [search_document_text, search_document_figures]
            ),
            system_prompt=(
                "MANDATORY: For every new user question, first call exactly one "
                "search tool. Never answer before receiving its result. Use "
                "search_document_text for prose, tables, and document questions; "
                "use search_document_figures for questions specifically about "
                "diagrams or images. Preserve the user's important names and "
                "concepts in the search query; do not reduce it to a generic "
                "one-word intent. Use only the active PDF and recent conversation "
                "for document claims. If the PDF does not support a document-specific "
                "answer, begin the response with 'NOT_IN_PDF:' and do not infer. Never "
                "add outside knowledge in this answer. For other unsupported or "
                "unrelated questions, abstain. Answer in the question's language. "
                "Do not write citations; the application adds verified source "
                "references."
            ),
        )
        messages = _history_messages(history or [])
        messages.append(HumanMessage(content=question))
        response = agent.invoke({"messages": messages})
        answer = _message_text(response["messages"][-1].content)
        unsupported_marker = answer.lstrip().upper().startswith("NOT_IN_PDF:")

        evidence = []
        seen_node_ids: set[str] = set()
        for tool_evidence in evidence_by_tool.values():
            for item in tool_evidence:
                if item["node_id"] not in seen_node_ids:
                    seen_node_ids.add(item["node_id"])
                    evidence.append(item)

        if unsupported_marker:
            evidence = []
            answer = self.rag_pipeline._abstention_message(question)
        elif not evidence and related_context_request:
            answer = self.rag_pipeline._abstention_message(question)

        abstained = not tools_used or (
            not evidence and not related_context_request
        )

        if abstained:
            answer = self.rag_pipeline._abstention_message(question)
        elif not answer:
            raise RuntimeError("The LangChain agent returned an empty answer.")
        else:
            answer = re.sub(r"\[[^\]\n]+,\s*p\.\s*\d+\]", "", answer).strip()
            answer = answer.split("Sources:", maxsplit=1)[0].strip()

        if related_context_request and not abstained:
            outside_context = self._generate_outside_context(question, evidence)
            answer = (
                f"From the PDF:\n{answer}\n\n"
                f"Outside the PDF:\n{outside_context}"
            )

        sources = list(
            dict.fromkeys(
                f"[{item['source']}, p. {item['page']}]" for item in evidence
            )
        )
        if sources:
            answer = answer.rstrip() + "\n\nSources: " + "; ".join(sources)

        return {
            "answer": answer,
            "evidence": evidence,
            "sources": sources,
            "tools_used": list(dict.fromkeys(tools_used)),
            "abstained": abstained,
        }

    def _generate_outside_context(
        self,
        question: str,
        evidence: list[dict[str, Any]],
    ) -> str:
        excerpts = "\n\n".join(
            f"[{item['source']}, p. {item['page']}]\n"
            f"{item['content'][:MAX_FULL_DOCUMENT_CONTEXT_CHARS]}"
            for item in evidence
        )
        prompt = (
            f"Related question: {question}\n\n"
            f"Active PDF excerpts for background only:\n"
            f"{excerpts if excerpts else 'No relevant PDF excerpts were retrieved.'}"
        )
        response = self.model.invoke(
            [
                SystemMessage(
                    content=(
                        "Answer only the user's explicitly related request using "
                        "general knowledge. This answer will be labeled Outside "
                        "the PDF. Do not claim that recommendations or facts are "
                        "stated in the PDF, do not add citations, and do not repeat "
                        "personal contact details or identifiers from the excerpts. "
                        "If the request is not meaningfully related to the active "
                        "document, say so briefly."
                    )
                ),
                HumanMessage(content=prompt),
            ]
        )
        answer = _message_text(response.content)
        if not answer:
            raise RuntimeError("The related-context model returned an empty answer.")
        return answer

    @staticmethod
    def _serialize_evidence(evidence: list[dict[str, Any]]) -> str:
        if not evidence:
            return "No relevant evidence was found in the active PDF."
        return json.dumps(
            [
                {
                    "source": item["source"],
                    "page": item["page"],
                    "content_type": item["content_type"],
                    "image_path": item.get("image_path"),
                    "content": item["content"][
                        :(
                            MAX_FULL_DOCUMENT_CONTEXT_CHARS
                            if item.get("retrieval_method") == "full_document"
                            else 1200
                        )
                    ],
                }
                for item in evidence
            ],
            ensure_ascii=False,
        )
