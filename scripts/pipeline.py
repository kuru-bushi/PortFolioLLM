#!/usr/bin/env python3
"""Python pipeline orchestrator: download → [train] → evaluate.

Equivalent to run_pipeline.sh but provides richer status reporting and
cross-platform compatibility.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], step: str) -> None:
    print(f"\n{'='*65}")
    print(f"  {step}")
    print(f"{'='*65}")
    print(f"  $ {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\nERROR: step '{step}' exited with code {result.returncode}")
        sys.exit(result.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full pipeline: download → [train] → evaluate"
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--dataset", default=None, help="Fine-tuning JSONL path")
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume training from checkpoint (継続学習)",
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-evaluate", action="store_true")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL[:ADAPTER]",
        help="Models to evaluate (forwarded to evaluate.py)",
    )
    args = parser.parse_args()

    py = sys.executable

    if not args.skip_download:
        _run([py, "scripts/download_data.py", "--config", args.config], "1/3  Download Data")

    if not args.skip_train:
        if not args.dataset:
            print(
                "\nSkipping training: --dataset not specified and --skip-train not set.\n"
                "Pass --dataset <path> to enable fine-tuning, or --skip-train to suppress this message."
            )
        else:
            cmd = [py, "scripts/train.py", "--config", args.config, "--dataset", args.dataset]
            if args.resume:
                cmd += ["--resume", args.resume]
            _run(cmd, "2/3  Train (LoRA / QLoRA)")

    if not args.skip_evaluate:
        cmd = [py, "scripts/evaluate.py", "--config", args.config]
        if args.models:
            cmd += ["--models"] + args.models
        _run(cmd, "3/3  Evaluate")

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
