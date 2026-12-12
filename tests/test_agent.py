from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.agent import (
    AgenticRAGPipeline,
    is_related_context_request,
)
from maintidoc.config import DOCUMENT_ID_METADATA_KEY, load_settings
from maintidoc.rag import RAGPipeline


class FakeChatModel:
    def __init__(self, answer: str) -> None:
        self.answer = answer

    def invoke(self, messages):
        return AIMessage(content=self.answer)


class FakeNode:
    def __init__(self, node_id: str, document_id: str, page: int) -> None:
        self.node_id = node_id
        self.metadata = {
            "source": f"{document_id}.pdf",
            "page": page,
            "image_path": f"{document_id}.pdf#page={page}&image=1",
            DOCUMENT_ID_METADATA_KEY: document_id,
        }

    def get_content(self) -> str:
        return "A transformer architecture diagram with attention layers."


class FakeImageStore:
    def __init__(self, similarity: float = 0.81) -> None:
        self.similarity = similarity
        self.last_query = None

    def query(self, query):
        self.last_query = query
        return SimpleNamespace(
            nodes=[FakeNode("figure-1", "active", 3)],
            similarities=[self.similarity],
        )


class FakeClipEncoder:
    def query_embed(self, query: str):
        self.query = query
        return iter([[0.0] * 512])


class FakeRagPipeline:
    def __init__(self, evidence=None, overview_evidence=None) -> None:
        self.evidence = evidence or []
        self.overview_evidence = overview_evidence or []
        self.last_document_id = None
        self.last_overview_document_id = None

    def retrieve_evidence(
        self,
        question: str,
        document_id: str,
        query_variants=(),
    ):
        self.last_document_id = document_id
        self.last_query = question
        self.last_query_variants = query_variants
        return self.evidence

    def retrieve_document_overview(self, document_id: str, full_page: bool = False):
        self.last_overview_document_id = document_id
        self.last_full_page = full_page
        return self.overview_evidence

    @staticmethod
    def _abstention_message(question: str) -> str:
        return RAGPipeline._abstention_message(question)


class FakeAgentFactory:
    def __init__(self, tool_query=None, answer="The document supports this answer.") -> None:
        self.messages = None
        self.tool_names = []
        self.tool_query = tool_query
        self.answer = answer

    def __call__(self, model, tools, system_prompt):
        self.tool_names = [item.name for item in tools]

        class FakeAgent:
            def invoke(inner_self, state):
                self.messages = state["messages"]
                query = self.tool_query or state["messages"][-1].content
                tool = tools[0]
                tool.invoke({"query": query})
                return {
                    "messages": [
                        *state["messages"],
                        AIMessage(content=self.answer),
                    ]
                }

        return FakeAgent()


class AgentTests(unittest.TestCase):
    def test_figure_search_uses_active_document_filter(self) -> None:
        store = FakeImageStore()
        encoder = FakeClipEncoder()
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=FakeRagPipeline(),
            image_vector_store=store,
            clip_text_encoder=encoder,
        )

        evidence = pipeline.search_figures(
            "transformer architecture diagram",
            document_id="active",
        )

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["page"], 3)
        self.assertEqual(store.last_query.filters.filters[0].value, "active")
        self.assertEqual(encoder.query, "transformer architecture diagram")

    def test_irrelevant_clip_match_below_threshold_is_discarded(self) -> None:
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=FakeRagPipeline(),
            image_vector_store=FakeImageStore(similarity=0.23),
            clip_text_encoder=FakeClipEncoder(),
        )

        evidence = pipeline.search_figures(
            "industrial air compressor maintenance interval",
            document_id="active",
        )

        self.assertEqual(evidence, [])

    def test_agent_uses_scoped_text_tool_and_caps_history(self) -> None:
        evidence = [
            {
                "node_id": "text-1",
                "score": 0.75,
                "source": "manual.pdf",
                "page": 2,
                "content_type": "text",
                "image_path": None,
                "content": "The unit contains two attention sub-layers.",
            }
        ]
        factory = FakeAgentFactory()
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=FakeRagPipeline(evidence),
            agent_factory=factory,
        )
        history = [
            turn
            for index in range(5)
            for turn in (
                {"role": "user", "content": f"Question {index}"},
                {"role": "assistant", "content": f"Answer {index}"},
            )
        ]

        result = pipeline.answer_question(
            "What sub-layers are present?",
            document_id="active",
            history=history,
        )

        self.assertEqual(result["tools_used"], ["search_document_text"])
        self.assertEqual(result["sources"], ["[manual.pdf, p. 2]"])
        self.assertIn("[manual.pdf, p. 2]", result["answer"])
        self.assertEqual(len(factory.messages), 9)

    def test_overview_request_uses_active_document_overview_retrieval(self) -> None:
        evidence = [
            {
                "node_id": "text-1",
                "score": None,
                "retrieval_method": "document_overview",
                "source": "manual.pdf",
                "page": 1,
                "content_type": "text",
                "image_path": None,
                "content": "The letter requests a maintenance visit.",
            }
        ]
        rag_pipeline = FakeRagPipeline(overview_evidence=evidence)
        factory = FakeAgentFactory()
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=rag_pipeline,
            agent_factory=factory,
        )

        result = pipeline.answer_question(
            "Lister les informations de la lettre.",
            document_id="active",
        )

        self.assertEqual(
            factory.tool_names,
            ["search_document_text"],
        )
        self.assertEqual(rag_pipeline.last_overview_document_id, "active")
        self.assertIsNone(rag_pipeline.last_document_id)
        self.assertEqual(result["tools_used"], ["search_document_text"])
        self.assertEqual(result["sources"], ["[manual.pdf, p. 1]"])
        self.assertFalse(result["abstained"])

    def test_single_page_question_uses_full_text_not_similarity_cutoff(self) -> None:
        evidence = [
            {
                "node_id": "text-1",
                "score": None,
                "retrieval_method": "full_document",
                "source": "CV.pdf",
                "page": 1,
                "content_type": "text",
                "image_path": None,
                "content": "Complete page contents.",
            }
        ]
        rag_pipeline = FakeRagPipeline(overview_evidence=evidence)
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=rag_pipeline,
            agent_factory=FakeAgentFactory(tool_query="purpose"),
        )

        result = pipeline.answer_question(
            "What is the purpose and main information in this document?",
            document_id="active",
            page_count=1,
        )

        self.assertEqual(rag_pipeline.last_overview_document_id, "active")
        self.assertTrue(rag_pipeline.last_full_page)
        self.assertIsNone(rag_pipeline.last_document_id)
        self.assertEqual(result["evidence"], evidence)

    def test_single_page_factual_question_keeps_similarity_threshold(self) -> None:
        rag_pipeline = FakeRagPipeline(
            overview_evidence=[
                {
                    "node_id": "text-1",
                    "score": None,
                    "retrieval_method": "full_document",
                    "source": "CV.pdf",
                    "page": 1,
                    "content_type": "text",
                    "image_path": None,
                    "content": "Complete page contents.",
                }
            ]
        )
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=rag_pipeline,
            agent_factory=FakeAgentFactory(),
        )

        result = pipeline.answer_question(
            "When is maintenance scheduled?",
            document_id="active",
            page_count=1,
        )

        self.assertEqual(rag_pipeline.last_document_id, "active")
        self.assertIsNone(rag_pipeline.last_overview_document_id)
        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence"], [])

    def test_text_tool_keeps_original_question_as_a_query_variant(self) -> None:
        original_question = "What qualifications, skills, and experience are stated?"
        rag_pipeline = FakeRagPipeline(
            evidence=[
                {
                    "node_id": "text-1",
                    "score": 0.7,
                    "source": "CV.pdf",
                    "page": 1,
                    "content_type": "text",
                    "image_path": None,
                    "content": "The document lists relevant experience.",
                }
            ]
        )
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=rag_pipeline,
            agent_factory=FakeAgentFactory(tool_query="skills"),
        )

        pipeline.answer_question(original_question, document_id="active")

        self.assertEqual(rag_pipeline.last_query, "skills")
        self.assertEqual(rag_pipeline.last_query_variants, [original_question])

    def test_related_context_is_labeled_and_not_misrepresented_as_abstention(self) -> None:
        factory = FakeAgentFactory(
            answer="NOT_IN_PDF: The PDF does not state this."
        )
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=FakeRagPipeline(),
            agent_factory=factory,
        )
        pipeline.model = FakeChatModel("General guidance can help.")

        result = pipeline.answer_question(
            "Based on this document, what could be improved?",
            document_id="active",
        )

        self.assertFalse(result["abstained"])
        self.assertEqual(result["sources"], [])
        self.assertIn("From the PDF:", result["answer"])
        self.assertIn("Outside the PDF:", result["answer"])
        self.assertIn("General guidance can help.", result["answer"])

    def test_related_context_detection_requires_document_and_advice_reference(self) -> None:
        self.assertTrue(
            is_related_context_request(
                "How can I improve my CV?"
            )
        )
        self.assertFalse(is_related_context_request("How can I improve?"))

    def test_empty_tool_results_force_deterministic_abstention(self) -> None:
        pipeline = AgenticRAGPipeline(
            settings=load_settings(),
            rag_pipeline=FakeRagPipeline(),
            agent_factory=FakeAgentFactory(),
        )

        result = pipeline.answer_question(
            "What is the maintenance interval?",
            document_id="active",
        )

        self.assertTrue(result["abstained"])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["sources"], [])
        self.assertIn("does not provide enough", result["answer"])


if __name__ == "__main__":
    unittest.main()
