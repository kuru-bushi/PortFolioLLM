#!/usr/bin/env python3
"""Compare BitFit, IA³, and LoRA on the same dataset.

Metrics reported per method:
  - Trainable parameters (count and %)
  - Training time (seconds)
  - Final training loss
  - Perplexity on a held-out validation split

Usage:
  python scripts/train_peft_compare.py \\
    --config config/config.yaml \\
    --dataset data/my_finetune_data.jsonl \\
    --methods bitfit ia3 lora
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import TrainingArguments
from trl import SFTTrainer

from src.config import load_config
from src.evaluation.perplexity import compute_perplexity
from src.models.loader import get_device, load_base_model, load_tokenizer
from src.training.peft_methods import apply_bitfit, apply_ia3
from src.training.trainer import _resolve_target_modules, load_jsonl_dataset


def apply_lora(model, cfg) -> tuple:
    target_modules = _resolve_target_modules(cfg.model.name, cfg.training.get("lora_target_modules"))
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.training.lora_r,
        lora_alpha=cfg.training.lora_alpha,
        lora_dropout=cfg.training.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return model, trainable, total


METHOD_SETUP = {
    "bitfit": lambda model, cfg: apply_bitfit(model),
    "ia3":    lambda model, cfg: apply_ia3(model, cfg.model.name),
    "lora":   lambda model, cfg: apply_lora(model, cfg),
}


def run_one_method(method: str, cfg, train_ds, val_ds, device: str) -> Dict:
    print(f"\n  [{method.upper()}]")

    tokenizer = load_tokenizer(cfg.model.name, cfg.model.cache_dir)
    model, device = load_base_model(cfg.model.name, cfg.model.cache_dir, device=device)

    setup_fn = METHOD_SETUP[method]
    model, trainable, total = setup_fn(model, cfg)
    pct = 100 * trainable / total if total else 0.0
    print(f"  Trainable params: {trainable:,} / {total:,} ({pct:.3f}%)")

    output_dir = str(Path(cfg.training.output_dir) / f"peft_compare_{method}")
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        warmup_ratio=cfg.training.warmup_ratio,
        logging_steps=cfg.training.logging_steps,
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        report_to="none",
        dataloader_drop_last=True,
        optim="adamw_torch",
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
        max_seq_length=cfg.training.max_seq_length,
        dataset_text_field="text",
        packing=False,
    )

    t0 = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - t0

    final_loss = trainer.state.log_history[-1].get("train_loss", float("nan"))

    print(f"  Training time : {elapsed:.1f}s")
    print(f"  Final loss    : {final_loss:.4f}")
    print(f"  Computing perplexity…")

    ppl = compute_perplexity(model, tokenizer, val_ds, device)
    print(f"  Perplexity    : {ppl:.2f}")

    return {
        "method": method,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(pct, 4),
        "train_time_sec": round(elapsed, 1),
        "final_train_loss": round(final_loss, 4),
        "perplexity": round(ppl, 2),
    }


def print_table(rows: List[Dict]) -> None:
    headers = ["Method", "Params(%)", "Time(s)", "Loss", "PPL"]
    col_w = [10, 12, 10, 8, 8]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_w)
    sep = "  ".join("-" * w for w in col_w)
    print(f"\n{'='*58}")
    print("  PEFT METHOD COMPARISON")
    print(f"{'='*58}")
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(
            r["method"].upper(),
            f"{r['trainable_pct']:.3f}%",
            f"{r['train_time_sec']:.1f}",
            f"{r['final_train_loss']:.4f}",
            f"{r['perplexity']:.2f}",
        ))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare BitFit / IA³ / LoRA")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--dataset", required=True, help="Fine-tuning JSONL")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["bitfit", "ia3", "lora"],
        choices=["bitfit", "ia3", "lora"],
    )
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    print(f"Device : {device}")
    print(f"Model  : {cfg.model.name}")
    print(f"Methods: {args.methods}")

    full_ds = load_jsonl_dataset(args.dataset)
    n_val = max(1, int(len(full_ds) * args.val_ratio))
    val_ds = full_ds.select(range(n_val))
    train_ds = full_ds.select(range(n_val, len(full_ds)))
    print(f"Train: {len(train_ds)} / Val: {len(val_ds)}")

    results = []
    for method in args.methods:
        result = run_one_method(method, cfg, train_ds, val_ds, device)
        results.append(result)

    print_table(results)

    out_dir = Path(cfg.evaluation.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"peft_compare_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"model": cfg.model.name, "results": results}, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
