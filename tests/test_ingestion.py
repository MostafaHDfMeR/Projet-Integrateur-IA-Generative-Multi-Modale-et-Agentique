from io import BytesIO
from pathlib import Path
import tempfile
import unittest
import sys

from PIL import Image
import pymupdf as fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.config import DOCUMENT_ID_METADATA_KEY
from maintidoc.ingestion import _extract_pdf, document_id_for


class IngestionTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
