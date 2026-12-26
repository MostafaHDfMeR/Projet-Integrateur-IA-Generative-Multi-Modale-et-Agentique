import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maintidoc.ui_safety import escape_ui_text


class UiSafetyTests(unittest.TestCase):
    def test_dynamic_metadata_is_html_escaped_before_markup_interpolation(self) -> None:
        malicious_filename = '<img src=x onerror="alert(1)">.pdf'
        escaped = escape_ui_text(malicious_filename)

        self.assertNotIn("<img", escaped)
        self.assertIn("&lt;img", escaped)
        self.assertIn("&quot;", escaped)


if __name__ == "__main__":
    unittest.main()
