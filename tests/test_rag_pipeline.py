from types import SimpleNamespace
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.config import DOCUMENT_ID_METADATA_KEY
from maintidoc.rag import RAGPipeline


class FakeNode:
    def __init__(self, node_id: str, document_id: str, page: int) -> None:
        self.node_id = node_id
        self.metadata = {
            "source": f"{document_id}.pdf",
            "page": page,
            "content_type": "text",
            DOCUMENT_ID_METADATA_KEY: document_id,
        }

    def get_content(self) -> str:
        return "Multi-head attention applies several attention functions in parallel."


class FakeVectorStore:
    def __init__(self, nodes: list[FakeNode]) -> None:
        self.nodes = nodes
        self.last_query = None

    def query(self, query):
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
            similarities=[0.7] * len(matched_nodes),
        )


class FakeOllamaClient:
    def __init__(self) -> None:
        self.chat_calls = 0

    def embed(self, model: str, input: str):
        return SimpleNamespace(embeddings=[[0.0] * 768])

    def chat(self, **kwargs):
        self.chat_calls += 1
        return SimpleNamespace(
            message=SimpleNamespace(content="Attention uses parallel heads."),
            done_reason="stop",
            eval_count=8,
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


if __name__ == "__main__":
    unittest.main()
