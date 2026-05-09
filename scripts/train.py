#!/usr/bin/env python3
"""Fine-tune an LLM with LoRA or QLoRA.

継続学習（チェックポイント再開）:
  --resume checkpoints/checkpoint-500
  または config の training.resume_from_checkpoint を設定する。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.models.loader import get_device, load_base_model, load_tokenizer
from src.training.trainer import load_jsonl_dataset, run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune LLM with LoRA / QLoRA")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to fine-tuning JSONL (overrides config data.finetune_dataset)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint directory (overrides config training.resume_from_checkpoint)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    # CLI overrides
    dataset_path = args.dataset or cfg.data.get("finetune_dataset")
    if not dataset_path:
        print(
            "Error: No fine-tuning dataset specified.\n"
            "  Set data.finetune_dataset in config.yaml or use --dataset <path>.\n"
            "  Expected format: JSONL with 'text' OR 'input'+'output' fields."
        )
        sys.exit(1)

    resume_path = args.resume or cfg.training.get("resume_from_checkpoint")

    device = get_device()
    print(f"Device : {device}")
    print(f"Model  : {cfg.model.name}")
    print(f"Method : {cfg.training.method}")
    if resume_path:
        print(f"Resume : {resume_path}")

    tokenizer = load_tokenizer(cfg.model.name, cfg.model.cache_dir)
    model, device = load_base_model(
        cfg.model.name, cfg.model.cache_dir, method=cfg.training.method, device=device
    )

    dataset = load_jsonl_dataset(dataset_path)
    print(f"Dataset: {dataset_path} ({len(dataset)} examples)")

    # Patch resume into config dict so run_training can see it
    cfg.to_dict()["training"]["resume_from_checkpoint"] = resume_path

    run_training(model, tokenizer, dataset, cfg)
    print("Training complete.")


if __name__ == "__main__":
    main()
