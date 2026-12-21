"""Check that both configured FastEmbed CLIP models are locally usable.

The default is offline and fails fast when a model is not already cached.
Pass ``--download`` explicitly to allow FastEmbed to fetch missing models.
"""

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--download",
        action="store_true",
        help="Allow FastEmbed to download missing models.",
    )
    args = parser.parse_args()
    if not args.download:
        os.environ["HF_HUB_OFFLINE"] = "1"

    from maintidoc.ingestion import load_fastembed_image_encoder, load_fastembed_text_encoder

    failures = []
    for label, loader in (
        ("text", load_fastembed_text_encoder),
        ("image", load_fastembed_image_encoder),
    ):
        try:
            loader()
        except Exception as error:
            failures.append(label)
            print(f"FastEmbed CLIP {label} model unavailable: {error}")
        else:
            print(f"FastEmbed CLIP {label} model is ready.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
