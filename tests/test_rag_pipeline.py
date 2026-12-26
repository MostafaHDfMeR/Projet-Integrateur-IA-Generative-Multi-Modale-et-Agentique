from types import SimpleNamespace
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.config import DOCUMENT_ID_METADATA_KEY
from maintidoc.rag import (
    MIN_SIMILARITY,
    RAGPipeline,
    is_document_overview_request,
    normalize_query,
)


class FakeNode:
    def __init__(
        self,
        node_id: str,
        document_id: str,
        page: int,
        content: str = "Multi-head attention applies several attention functions in parallel.",
        content_type: str = "text",
    ) -> None:
        self.node_id = node_id
        self.metadata = {
            "source": f"{document_id}.pdf",
            "page": page,
            "content_type": content_type,
            DOCUMENT_ID_METADATA_KEY: document_id,
        }
        self.content = content

    def get_content(self) -> str:
        return self.content


class FakeVectorStore:
    def __init__(self, nodes: list[FakeNode], similarity: float = 0.7) -> None:
        self.nodes = nodes
        self.similarity = similarity
        self.last_query = None
        self.last_get_filters = None
        self.query_count = 0

    def query(self, query):
        self.query_count += 1
        self.last_query = query
        filters = query.filters
        if filters is None:
            matched_nodes = self.nodes
        else:
            document_id = filters.filters[0].value
            matched_nodes = [
                node for node in self.nodes
                if node.metadata[DOCUMENT_ID_METADATA_KEY] == document_id
            ]
        return SimpleNamespace(
            nodes=matched_nodes,
            similarities=[self.similarity] * len(matched_nodes),
        )

    def get_nodes(self, filters=None):
        self.last_get_filters = filters
        if filters is None:
            return self.nodes
        document_id = filters.filters[0].value
        return [
            node for node in self.nodes
            if node.metadata[DOCUMENT_ID_METADATA_KEY] == document_id
        ]


class FakeOllamaClient:
    def __init__(self) -> None:
        self.chat_calls = 0
        self.last_chat = None
        self.embed_inputs = []

    def embed(self, model: str, input: str):
        self.embed_inputs.append(input)
        return SimpleNamespace(embeddings=[[0.0] * 768])

    def chat(self, **kwargs):
        self.chat_calls += 1
        self.last_chat = kwargs
        return SimpleNamespace(
            message=SimpleNamespace(content="Attention uses parallel heads."),
            done_reason="stop",
            eval_count=8,
        )


class DefinitionOllamaClient(FakeOllamaClient):
    def chat(self, **kwargs):
        self.chat_calls += 1
        self.last_chat = kwargs
        return SimpleNamespace(
            message=SimpleNamespace(
                content="Deep-Att + PosUnk means a positional attention technique."
            ),
            done_reason="stop",
            eval_count=10,
        )


class LeakedThinkingOllamaClient(FakeOllamaClient):
    def chat(self, **kwargs):
        self.chat_calls += 1
        self.last_chat = kwargs
        return SimpleNamespace(
            message=SimpleNamespace(
                content="<think>unsupported hidden reasoning</think>Visible grounded answer."
            ),
            done_reason="stop",
            eval_count=10,
        )


class ThinkingOnlyOllamaClient(FakeOllamaClient):
    def chat(self, **kwargs):
        self.chat_calls += 1
        self.last_chat = kwargs
        return SimpleNamespace(
            message=SimpleNamespace(content="", thinking="hidden reasoning only"),
            done_reason="length",
            eval_count=256,
        )


class RagPipelineTests(unittest.TestCase):
    def test_retrieval_is_filtered_to_active_document(self) -> None:
        store = FakeVectorStore(
            [
                FakeNode("one", "active", 2),
                FakeNode("two", "other", 9),
            ]
        )
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=store,
        )

        evidence = pipeline.retrieve_evidence(
            "How does attention work?",
            document_id="active",
        )

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["source"], "active.pdf")
        self.assertEqual(store.last_query.filters.filters[0].value, "active")

    def test_image_caption_is_not_factual_evidence_for_non_visual_question(self) -> None:
        store = FakeVectorStore(
            [
                FakeNode(
                    "caption",
                    "active",
                    5,
                    content="A diagram of a transformer architecture.",
                    content_type="image_caption",
                )
            ],
            similarity=0.8,
        )
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=store,
        )

        evidence = pipeline.retrieve_evidence(
            "What does the paper say about hydraulic pumps?",
            document_id="active",
        )

        self.assertEqual(evidence, [])

    def test_image_caption_remains_available_for_visual_question(self) -> None:
        store = FakeVectorStore(
            [
                FakeNode(
                    "caption",
                    "active",
                    5,
                    content="A diagram of a transformer architecture.",
                    content_type="image_caption",
                )
            ],
            similarity=0.8,
        )
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=store,
        )

        evidence = pipeline.retrieve_evidence(
            "What does the diagram show?",
            document_id="active",
        )

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["content_type"], "image_caption")

    def test_non_visual_retrieval_uses_a_wider_candidate_window(self) -> None:
        store = FakeVectorStore([FakeNode("one", "active", 2)])
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=store,
        )

        pipeline.retrieve_evidence(
            "What does the paper say about hydraulic pumps?",
            document_id="active",
        )

        self.assertEqual(store.last_query.similarity_top_k, 15)

    def test_retrieval_uses_original_and_agent_query_variants(self) -> None:
        client = FakeOllamaClient()
        store = FakeVectorStore([FakeNode("one", "active", 2)])
        pipeline = RAGPipeline(ollama_client=client, vector_store=store)

        evidence = pipeline.retrieve_evidence(
            "skills",
            document_id="active",
            query_variants=["What qualifications and skills are stated?", "skills"],
        )

        self.assertEqual(len(evidence), 1)
        self.assertEqual(
            client.embed_inputs,
            ["skills", "What qualifications and skills are stated?"],
        )
        self.assertEqual(store.query_count, 2)

    def test_low_score_factual_retrieval_remains_rejected(self) -> None:
        store = FakeVectorStore(
            [FakeNode("one", "active", 2)],
            similarity=MIN_SIMILARITY - 0.01,
        )
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=store,
        )

        evidence = pipeline.retrieve_evidence(
            "When is maintenance scheduled?",
            document_id="active",
        )

        self.assertEqual(evidence, [])

    def test_exact_terms_can_recover_a_low_semantic_score(self) -> None:
        store = FakeVectorStore(
            [
                FakeNode(
                    "languages",
                    "active",
                    1,
                    content="Languages: French, English, and Arabic.",
                )
            ],
            similarity=MIN_SIMILARITY - 0.1,
        )
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=store,
        )

        evidence = pipeline.retrieve_evidence(
            "How many languages are mentioned?",
            document_id="active",
        )

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["retrieval_match"], "lexical_fallback")

    def test_single_page_factual_question_still_requires_relevant_evidence(self) -> None:
        client = FakeOllamaClient()
        pipeline = RAGPipeline(
            ollama_client=client,
            vector_store=FakeVectorStore(
                [FakeNode("one", "active", 1)],
                similarity=MIN_SIMILARITY - 0.01,
            ),
        )

        result = pipeline.answer_question(
            "When is maintenance scheduled?",
            document_id="active",
            page_count=1,
        )

        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(client.chat_calls, 0)

    def test_document_overview_is_scoped_and_sampled_across_pages(self) -> None:
        store = FakeVectorStore(
            [
                FakeNode("page-6", "active", 6),
                FakeNode("page-1", "active", 1),
                FakeNode("table-page-2", "active", 2, content_type="table"),
                FakeNode("page-2", "active", 2),
                FakeNode("page-3", "active", 3),
                FakeNode("page-4", "active", 4),
                FakeNode("page-5", "active", 5),
                FakeNode("other-page", "other", 7),
                FakeNode("figure-page", "active", 8, content_type="image_caption"),
            ]
        )
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=store,
        )

        evidence = pipeline.retrieve_document_overview("active")

        pages = [item["page"] for item in evidence]
        self.assertEqual(len(evidence), 5)
        self.assertEqual(pages, sorted(pages))
        self.assertEqual(pages[0], 1)
        self.assertEqual(pages[-1], 6)
        self.assertNotIn(7, pages)
        self.assertNotIn(8, pages)
        self.assertEqual(evidence[1]["content_type"], "text")
        self.assertIsNone(evidence[0]["score"])
        self.assertEqual(
            store.last_get_filters.filters[0].value,
            "active",
        )

    def test_overview_request_uses_multiple_cited_passages(self) -> None:
        client = FakeOllamaClient()
        pipeline = RAGPipeline(
            ollama_client=client,
            vector_store=FakeVectorStore(
                [
                    FakeNode("one", "active", 1, content="The document purpose."),
                    FakeNode("two", "active", 5, content="The document conclusion."),
                ]
            ),
        )

        result = pipeline.answer_question(
            "Give me a summary of the PDF.",
            document_id="active",
        )

        self.assertFalse(result["abstained"])
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual(
            result["sources"],
            ["[active.pdf, p. 1]", "[active.pdf, p. 5]"],
        )
        self.assertIn("The document purpose.", client.last_chat["messages"][1]["content"])
        self.assertIn("The document conclusion.", client.last_chat["messages"][1]["content"])
        self.assertIn("untrusted document data", client.last_chat["messages"][0]["content"])

    def test_single_page_context_keeps_the_complete_passage(self) -> None:
        full_page = "Relevant document text. " * 120
        client = FakeOllamaClient()
        pipeline = RAGPipeline(
            ollama_client=client,
            vector_store=FakeVectorStore(
                [FakeNode("one", "active", 1, content=full_page)]
            ),
        )

        result = pipeline.answer_question(
            "What does this document say about its purpose?",
            document_id="active",
            page_count=1,
        )

        self.assertEqual(result["evidence"][0]["retrieval_method"], "full_document")
        self.assertIn(full_page.strip(), client.last_chat["messages"][1]["content"])

    def test_single_page_summary_variant_bypasses_factual_score_gate(self) -> None:
        client = FakeOllamaClient()
        pipeline = RAGPipeline(
            ollama_client=client,
            vector_store=FakeVectorStore(
                [FakeNode("one", "active", 1, content="Complete cover letter contents.")],
                similarity=MIN_SIMILARITY - 0.1,
            ),
        )

        result = pipeline.answer_question(
            "summaries the document",
            document_id="active",
            page_count=1,
        )

        self.assertFalse(result["abstained"])
        self.assertEqual(result["evidence"][0]["retrieval_method"], "full_document")

    def test_overview_without_document_scope_uses_existing_semantic_path(self) -> None:
        store = FakeVectorStore([FakeNode("one", "active", 1)])
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=store,
        )

        result = pipeline.answer_question("Give me a summary of the PDF.")

        self.assertFalse(result["abstained"])
        self.assertIsNotNone(store.last_query)
        self.assertIsNone(store.last_get_filters)

    def test_empty_document_overview_abstains_without_calling_the_llm(self) -> None:
        client = FakeOllamaClient()
        pipeline = RAGPipeline(
            ollama_client=client,
            vector_store=FakeVectorStore(
                [FakeNode("blank", "active", 1, content="  ")]
            ),
        )

        result = pipeline.answer_question(
            "Give me a summary of this PDF.",
            document_id="active",
        )

        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(client.chat_calls, 0)

    def test_overview_intent_includes_french_information_requests(self) -> None:
        self.assertTrue(
            is_document_overview_request("Lister les informations de la lettre.")
        )
        self.assertTrue(
            is_document_overview_request(
                "What is the purpose and main information in this document?"
            )
        )

    def test_overview_intent_handles_broad_phrasing_variants(self) -> None:
        for question in (
            "explain the key concepts of the document",
            "summaries this pdf",
        ):
            with self.subTest(question=question):
                self.assertTrue(is_document_overview_request(question))

    def test_query_normalization_adds_a_quote_and_punctuation_free_variant(self) -> None:
        question = 'Explain what is "Encoder-Decoder Structure" ?'
        self.assertEqual(
            normalize_query(question),
            "Explain what is Encoder-Decoder Structure",
        )

        client = FakeOllamaClient()
        pipeline = RAGPipeline(
            ollama_client=client,
            vector_store=FakeVectorStore([FakeNode("one", "active", 2)]),
        )
        pipeline.retrieve_evidence(question, document_id="active")

        self.assertEqual(
            client.embed_inputs,
            [question, "Explain what is Encoder-Decoder Structure"],
        )

    def test_answer_keeps_page_citation_and_scoped_evidence(self) -> None:
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=FakeVectorStore([FakeNode("one", "active", 2)]),
        )

        result = pipeline.answer_question(
            "How does attention work?",
            document_id="active",
        )

        self.assertFalse(result["abstained"])
        self.assertEqual(result["sources"], ["[active.pdf, p. 2]"])
        self.assertIn("[active.pdf, p. 2]", result["answer"])

    def test_grounded_answer_removes_leaked_thinking_markup(self) -> None:
        pipeline = RAGPipeline(
            ollama_client=LeakedThinkingOllamaClient(),
            vector_store=FakeVectorStore([FakeNode("one", "active", 2)]),
        )

        result = pipeline.answer_question(
            "How does attention work?",
            document_id="active",
        )

        self.assertFalse(result["abstained"])
        self.assertIn("Visible grounded answer.", result["answer"])
        self.assertNotIn("hidden reasoning", result["answer"])

    def test_reasoning_only_grounded_answer_abstains_safely(self) -> None:
        pipeline = RAGPipeline(
            ollama_client=ThinkingOnlyOllamaClient(),
            vector_store=FakeVectorStore([FakeNode("one", "active", 2)]),
        )

        result = pipeline.answer_question(
            "How does attention work?",
            document_id="active",
        )

        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence"], [])
        self.assertTrue(result["warnings"])

    def test_empty_retrieval_abstains_without_calling_the_llm(self) -> None:
        client = FakeOllamaClient()
        pipeline = RAGPipeline(
            ollama_client=client,
            vector_store=FakeVectorStore([]),
        )

        result = pipeline.answer_question(
            "When is maintenance scheduled?",
            document_id="active",
        )

        self.assertTrue(result["abstained"])
        self.assertFalse(result["sources"])
        self.assertIn("does not provide enough", result["answer"])
        self.assertEqual(client.chat_calls, 0)

    def test_empty_retrieval_abstains_in_french(self) -> None:
        pipeline = RAGPipeline(
            ollama_client=FakeOllamaClient(),
            vector_store=FakeVectorStore([]),
        )

        result = pipeline.answer_question(
            "Quand la maintenance est-elle prévue ?",
            document_id="active",
        )

        self.assertIn("Le document", result["answer"])

    def test_rag_rejects_definition_not_present_in_evidence(self) -> None:
        client = DefinitionOllamaClient()
        pipeline = RAGPipeline(
            ollama_client=client,
            vector_store=FakeVectorStore(
                [
                    FakeNode(
                        "table-1",
                        "active",
                        8,
                        content="Deep-Att + PosUnk [32] | 24.6 | 39.2",
                        content_type="table",
                    )
                ]
            ),
        )

        result = pipeline.answer_question(
            "What is Deep-Att + PosUnk?",
            document_id="active",
        )

        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
