"""Download PLC-Bench JSONL datasets and MANIFEST.json from HuggingFace Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DATASET_REPO_ID = "Multilingual-Multimodal-NLP/PLC-Bench"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PLC-Bench data files into --local-dir.")
    parser.add_argument("--local-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    local_dir = args.local_dir.resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=DATASET_REPO_ID,
        repo_type="dataset",
        allow_patterns=["data/*", "MANIFEST.json"],
        local_dir=local_dir,
    )
    print(f"Downloaded PLC-Bench data files to {path}")


if __name__ == "__main__":
    main()
