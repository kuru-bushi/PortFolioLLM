#!/usr/bin/env python3
"""Download datasets (MMLU + optional generation benchmark) to local storage."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data.downloader import download_cnn_dailymail, download_mmlu


def main() -> None:
    parser = argparse.ArgumentParser(description="Download datasets locally")
    parser.add_argument("--config", default="config/config.yaml", help="Path to YAML config")
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Specific MMLU subjects to download (default: all)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = cfg.data.raw_dir
    subjects = args.subjects or cfg.data.mmlu_subjects

    print(f"[1/2] Downloading MMLU (subjects={subjects}) → {raw_dir}/mmlu/")
    download_mmlu(raw_dir, subjects=subjects)

    gen_dataset = cfg.data.get("generation_dataset")
    if gen_dataset == "cnn_dailymail":
        print(f"[2/2] Downloading CNN/DailyMail subset → {raw_dir}/generation/")
        download_cnn_dailymail(raw_dir)
    elif gen_dataset:
        print(
            f"[2/2] Custom generation dataset: '{gen_dataset}'\n"
            "      Place your JSONL file (fields: 'input', 'reference') at that path."
        )
    else:
        print("[2/2] No generation dataset configured — skipping.")

    print("\nDownload complete.")


if __name__ == "__main__":
    main()
