from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.agent import AgenticRAGPipeline
from maintidoc.config import DOCUMENT_ID_METADATA_KEY, load_settings
from maintidoc.rag import RAGPipeline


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
    def __init__(self, evidence=None) -> None:
        self.evidence = evidence or []

    def retrieve_evidence(self, question: str, document_id: str):
        self.last_document_id = document_id
        return self.evidence

    @staticmethod
    def _abstention_message(question: str) -> str:
        return RAGPipeline._abstention_message(question)


class FakeAgentFactory:
    def __init__(self) -> None:
        self.messages = None

    def __call__(self, model, tools, system_prompt):
        class FakeAgent:
            def invoke(inner_self, state):
                self.messages = state["messages"]
                query = state["messages"][-1].content
                tool = tools[0]
                tool.invoke({"query": query})
                return {
                    "messages": [
                        *state["messages"],
                        AIMessage(content="The document supports this answer."),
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
