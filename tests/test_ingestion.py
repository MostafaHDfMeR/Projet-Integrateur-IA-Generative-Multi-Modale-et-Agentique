from io import BytesIO
from pathlib import Path
import tempfile
import unittest
import sys

from PIL import Image
import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.config import DOCUMENT_ID_METADATA_KEY
from maintidoc.ingestion import (
    _extract_pdf,
    _table_to_markdown,
    document_id_for,
    inspect_user_photo,
    photo_id_for,
)


class IngestionTests(unittest.TestCase):
    def test_direct_photo_is_inspected_without_pdf_indexing(self) -> None:
        image_buffer = BytesIO()
        Image.new("RGB", (8, 8), color=(240, 120, 20)).save(image_buffer, format="PNG")

        class FakePhotoClient:
            def __init__(self):
                self.last_chat = None

            def chat(self, **kwargs):
                self.last_chat = kwargs
                return type(
                    "Response",
                    (),
                    {"message": type("Message", (), {"content": "A visible orange indicator is lit."})()},
                )()

        image_bytes = image_buffer.getvalue()
        client = FakePhotoClient()
        result = inspect_user_photo(
            image_bytes,
            "panel.png",
            "What is visible?",
            ollama_client=client,
        )

        self.assertEqual(result["content_type"], "user_photo")
        self.assertEqual(result["page"], None)
        self.assertEqual(result["source"], "panel.png")
        self.assertEqual(result["node_id"], f"photo-{photo_id_for(image_bytes)}")
        self.assertIn("orange", result["content"])
        self.assertEqual(client.last_chat["messages"][0]["role"], "system")
        self.assertIn("untrusted data", client.last_chat["messages"][0]["content"])

    def test_table_markdown_escapes_layout_delimiters_without_rewriting_numbers(self) -> None:
        class FakeTable:
            def extract(self):
                return [
                    ["Model | variant", "Score"],
                    ["Deep-Att\n+PosUnk", "1.25e-03"],
                ]

        markdown = _table_to_markdown(FakeTable())

        self.assertIn(r"Model \| variant", markdown)
        self.assertIn("Deep-Att<br>+PosUnk", markdown)
        self.assertIn("1.25e-03", markdown)
        self.assertEqual(markdown.count("|"), 10)

    def test_table_markdown_restores_flattened_scientific_exponents(self) -> None:
        class FakeTable:
            def extract(self):
                return [["Training cost"], ["1.0 · 1020"], ["3.3 × 1018"]]

        markdown = _table_to_markdown(FakeTable())

        self.assertIn("1.0 × 10^20", markdown)
        self.assertIn("3.3 × 10^18", markdown)

    def test_table_markdown_repairs_split_subscript_headers(self) -> None:
        class FakeTable:
            def extract(self):
                return [["", "train\nN d d h d d P ϵ\nmodel ff k v drop ls steps", "PPL BLEU params\n(dev) (dev) ×106"]]

        markdown = _table_to_markdown(FakeTable())

        self.assertIn("d_model", markdown)
        self.assertIn("P_drop", markdown)
        self.assertIn("params × 10^6", markdown)

    def test_document_id_is_stable_and_content_specific(self) -> None:
        pdf_bytes = b"sample pdf bytes"

        self.assertEqual(document_id_for(pdf_bytes), document_id_for(pdf_bytes))
        self.assertNotEqual(document_id_for(pdf_bytes), document_id_for(b"other pdf"))
        self.assertEqual(len(document_id_for(pdf_bytes)), 64)

    def test_extract_pdf_preserves_page_and_image_provenance(self) -> None:
        image_buffer = BytesIO()
        Image.new("RGB", (4, 4), color=(30, 120, 160)).save(image_buffer, format="PNG")

        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Equipment inspection instructions")
        page.insert_image(fitz.Rect(72, 100, 120, 148), stream=image_buffer.getvalue())
        pdf_bytes = pdf.tobytes()
        pdf.close()

        with tempfile.TemporaryDirectory() as temp_dir:
            page_count, texts, tables, images = _extract_pdf(
                pdf_bytes,
                "manual.pdf",
                "a" * 64,
                Path(temp_dir),
            )

        self.assertEqual(page_count, 1)
        self.assertEqual(texts[0]["metadata"]["page"], 1)
        self.assertEqual(texts[0]["metadata"][DOCUMENT_ID_METADATA_KEY], "a" * 64)
        self.assertEqual(tables, [])
        self.assertEqual(images[0]["page"], 1)
        self.assertEqual(images[0]["source"], "manual.pdf")
        self.assertTrue(images[0]["image_bytes"])

    def test_extract_pdf_renders_vector_only_figures(self) -> None:
        pdf = fitz.open()
        page = pdf.new_page()
        page.insert_text((72, 72), "Vector schematic")
        page.draw_rect(fitz.Rect(72, 100, 160, 150), color=(0, 0, 0), fill=(0.8, 0.8, 0.8))
        pdf_bytes = pdf.tobytes()
        pdf.close()

        with tempfile.TemporaryDirectory() as temp_dir:
            _, _, _, images = _extract_pdf(
                pdf_bytes,
                "schematic.pdf",
                "b" * 64,
                Path(temp_dir),
            )

        self.assertEqual(len(images), 1)
        self.assertEqual(images[0]["figure_kind"], "vector_page_render")
        self.assertIn("figure=1", images[0]["image_path"])

    def test_sample_pages_8_and_9_keep_table_values_and_provenance(self) -> None:
        sample_path = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "pdfs"
            / "attention is all you need.pdf"
        )
        if not sample_path.exists():
            self.skipTest("The local sample PDF is not present in this checkout.")

        with tempfile.TemporaryDirectory() as temp_dir:
            _, _, tables, _ = _extract_pdf(
                sample_path.read_bytes(),
                sample_path.name,
                "c" * 64,
                Path(temp_dir),
            )

        tables_by_page = {item["metadata"]["page"]: item for item in tables}
        self.assertIn(8, tables_by_page)
        self.assertIn(9, tables_by_page)
        page_8 = tables_by_page[8]["text"]
        page_9 = tables_by_page[9]["text"]
        self.assertIn("1.0 × 10^20", page_8)
        self.assertIn("Deep-Att + PosUnk", page_8)
        self.assertIn("d_model", page_9)
        self.assertIn("params × 10^6", page_9)
        self.assertEqual(tables_by_page[8]["metadata"]["table_index"], 1)


if __name__ == "__main__":
    unittest.main()
