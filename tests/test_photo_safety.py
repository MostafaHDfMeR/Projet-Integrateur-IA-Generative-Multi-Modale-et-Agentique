from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.config import MaintiDocSettings
from maintidoc.ingestion import (
    _caption_images,
    embed_user_photo,
    inspect_user_photo,
)


class PhotoSafetyTests(unittest.TestCase):
    def _photo_bytes(self) -> bytes:
        output = BytesIO()
        Image.new("RGB", (12, 12), color=(20, 80, 160)).save(output, format="PNG")
        return output.getvalue()

    def test_vlm_exception_becomes_explicit_unavailable_observation(self) -> None:
        class FailingPhotoClient:
            def chat(self, **kwargs):
                raise RuntimeError("simulated unavailable VLM")

        result = inspect_user_photo(
            self._photo_bytes(),
            "panel.png",
            "What is visible?",
            ollama_client=FailingPhotoClient(),
        )

        self.assertEqual(result["observation_status"], "unavailable")
        self.assertIn("unavailable", result["content"])

    def test_transient_vlm_exception_is_retried(self) -> None:
        class TransientPhotoClient:
            calls = 0

            def chat(self, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary VLM failure")
                return type(
                    "Response",
                    (),
                    {"message": type("Message", (), {"content": "Visible label."})()},
                )()

        client = TransientPhotoClient()
        result = inspect_user_photo(
            self._photo_bytes(),
            "panel.png",
            "What is visible?",
            ollama_client=client,
        )

        self.assertEqual(client.calls, 2)
        self.assertEqual(result["observation_status"], "available")
        self.assertEqual(result["content"], "Visible label.")

    def test_photo_pixel_limit_is_checked_before_vlm_access(self) -> None:
        class UnexpectedPhotoClient:
            def chat(self, **kwargs):
                raise AssertionError("The VLM must not receive an oversized image.")

        class HugeImage:
            format = "PNG"
            width = 10_000
            height = 10_000

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def verify(self):
                return None

        with patch("maintidoc.ingestion.Image.open", return_value=HugeImage()):
            with self.assertRaises(ValueError):
                inspect_user_photo(
                    self._photo_bytes(),
                    "panel.png",
                    "What is visible?",
                    ollama_client=UnexpectedPhotoClient(),
                )

        with patch("maintidoc.ingestion.Image.open", return_value=HugeImage()):
            with patch("maintidoc.ingestion.load_fastembed_image_encoder") as encoder:
                with self.assertRaises(ValueError):
                    embed_user_photo(self._photo_bytes())
                encoder.assert_not_called()

    def test_photo_format_is_limited_to_supported_upload_types(self) -> None:
        output = BytesIO()
        Image.new("RGB", (12, 12), color=(20, 80, 160)).save(output, format="GIF")

        with self.assertRaises(ValueError):
            inspect_user_photo(
                output.getvalue(),
                "panel.gif",
                "What is visible?",
                ollama_client=object(),
            )

    def test_thinking_only_response_is_not_promoted_to_photo_evidence(self) -> None:
        class ThinkingOnlyPhotoClient:
            def chat(self, **kwargs):
                return type(
                    "Response",
                    (),
                    {
                        "message": type(
                            "Message",
                            (),
                            {
                                "content": "",
                                "thinking": "The image appears to show an orange light.",
                            },
                        )()
                    },
                )()

        result = inspect_user_photo(
            self._photo_bytes(),
            "panel.png",
            "What is visible?",
            ollama_client=ThinkingOnlyPhotoClient(),
        )

        self.assertEqual(result["observation_status"], "unavailable")
        self.assertNotIn("orange light", result["content"])

    def test_leaked_thinking_markup_is_not_promoted_to_photo_evidence(self) -> None:
        class LeakedThinkingPhotoClient:
            def chat(self, **kwargs):
                return type(
                    "Response",
                    (),
                    {
                        "message": type(
                            "Message",
                            (),
                            {"content": "<think>orange light</think>"},
                        )()
                    },
                )()

        result = inspect_user_photo(
            self._photo_bytes(),
            "panel.png",
            "What is visible?",
            ollama_client=LeakedThinkingPhotoClient(),
        )

        self.assertEqual(result["observation_status"], "unavailable")
        self.assertNotIn("orange light", result["content"])

    def test_pdf_caption_does_not_index_leaked_thinking_markup(self) -> None:
        class LeakedThinkingCaptionClient:
            def chat(self, **kwargs):
                return type(
                    "Response",
                    (),
                    {
                        "message": type(
                            "Message",
                            (),
                            {"content": "<think>orange light</think>"},
                        )()
                    },
                )()

        settings = MaintiDocSettings(
            project_root=Path("."),
            db_host="localhost",
            db_port=5432,
            db_name="maintidoc",
            db_user="postgres",
            db_password="",
            ollama_base_url="http://localhost:11434",
            llm_model="qwen:latest",
            agent_model="qwen3:latest",
            vlm_model="qwen3-vl:2b",
        )
        records = [{
            "image_bytes": self._photo_bytes(),
            "image_path": "manual.pdf#page=1&figure=1",
            "page": 1,
            "figure_kind": "embedded_image",
        }]

        with self.assertRaises(RuntimeError):
            _caption_images(records, LeakedThinkingCaptionClient(), settings)


if __name__ == "__main__":
    unittest.main()
