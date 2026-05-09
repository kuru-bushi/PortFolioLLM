#!/usr/bin/env python3
"""Continual learning with Replay Buffer.

Compares two strategies when adapting from Task A to Task B:
  1. Naive fine-tune  — train on B only  → catastrophic forgetting of A
  2. Replay Buffer    — train on B + small buffer sampled from A

Evaluation metric: perplexity on Task A and Task B held-out splits.

Usage:
  python scripts/train_continual_replay.py \\
    --config config/config.yaml \\
    --task-a data/task_a.jsonl \\
    --task-b data/task_b.jsonl \\
    --buffer-ratio 0.2   # keep 20% of Task A in the replay buffer
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from transformers import TrainingArguments
from trl import SFTTrainer

from src.config import load_config
from src.evaluation.perplexity import compute_perplexity
from src.models.loader import get_device, load_base_model, load_tokenizer
from src.training.replay import build_replay_buffer, mix_with_replay
from src.training.trainer import apply_lora, load_jsonl_dataset


def _make_trainer(model, tokenizer, train_ds, cfg, output_dir: str) -> SFTTrainer:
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
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        tokenizer=tokenizer,
        max_seq_length=cfg.training.max_seq_length,
        dataset_text_field="text",
        packing=False,
    )


def run_experiment(
    label: str,
    cfg,
    task_a_train,
    task_b_train,
    task_a_val,
    task_b_val,
    device: str,
    use_replay: bool,
    buffer_ratio: float,
    buffer_max: int,
) -> dict:
    print(f"\n  [{label}]")
    tokenizer = load_tokenizer(cfg.model.name, cfg.model.cache_dir)
    ckpt_base = Path(cfg.training.output_dir) / f"replay_{label.lower().replace(' ', '_')}"

    # ── Phase 1: Train on Task A ──────────────────────────────────────────
    print("  Phase 1: Train on Task A")
    model, device = load_base_model(cfg.model.name, cfg.model.cache_dir, device=device)
    model = apply_lora(model, cfg)

    t0 = time.perf_counter()
    trainer_a = _make_trainer(model, tokenizer, task_a_train, cfg, str(ckpt_base / "phase1"))
    trainer_a.train()
    time_a = time.perf_counter() - t0

    ppl_a_after_a = compute_perplexity(model, tokenizer, task_a_val, device)
    print(f"  → PPL on Task A (after A): {ppl_a_after_a:.2f}  ({time_a:.0f}s)")

    # ── Phase 2: Train on Task B (with or without replay) ─────────────────
    if use_replay:
        replay_buf = build_replay_buffer(task_a_train, buffer_ratio=buffer_ratio, max_size=buffer_max)
        b_train = mix_with_replay(task_b_train, replay_buf)
        print(f"  Phase 2: Train on Task B + replay buffer ({len(replay_buf)} samples from A)")
    else:
        b_train = task_b_train
        print("  Phase 2: Train on Task B only (naive)")

    t0 = time.perf_counter()
    trainer_b = _make_trainer(model, tokenizer, b_train, cfg, str(ckpt_base / "phase2"))
    trainer_b.train()
    time_b = time.perf_counter() - t0

    ppl_a_after_b = compute_perplexity(model, tokenizer, task_a_val, device)
    ppl_b_after_b = compute_perplexity(model, tokenizer, task_b_val, device)
    print(f"  → PPL on Task A (after B): {ppl_a_after_b:.2f}  ({time_b:.0f}s)")
    print(f"  → PPL on Task B (after B): {ppl_b_after_b:.2f}")

    return {
        "strategy": label,
        "ppl_taskA_after_taskA": round(ppl_a_after_a, 2),
        "ppl_taskA_after_taskB": round(ppl_a_after_b, 2),
        "ppl_taskB_after_taskB": round(ppl_b_after_b, 2),
        "time_phaseA_sec": round(time_a, 1),
        "time_phaseB_sec": round(time_b, 1),
    }


def print_table(rows: list) -> None:
    headers = ["Strategy", "PPL-A(→A)", "PPL-A(→B)", "PPL-B(→B)"]
    col_w = [20, 12, 12, 12]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_w)
    sep = "  ".join("-" * w for w in col_w)

    print(f"\n{'='*60}")
    print("  CONTINUAL LEARNING — REPLAY BUFFER RESULTS")
    print(f"  PPL-A(→A) : perplexity on Task A after training on A")
    print(f"  PPL-A(→B) : perplexity on Task A after training on B  ← forgetting indicator")
    print(f"  PPL-B(→B) : perplexity on Task B after training on B")
    print(f"{'='*60}")
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(
            r["strategy"],
            f"{r['ppl_taskA_after_taskA']:.2f}",
            f"{r['ppl_taskA_after_taskB']:.2f}",
            f"{r['ppl_taskB_after_taskB']:.2f}",
        ))
    print()
    print("  Lower perplexity = better.")
    print("  A large PPL-A(→B) gap between Naive and Replay = forgetting reduced.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Continual learning: Replay Buffer")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--task-a", required=True, help="Task A JSONL")
    parser.add_argument("--task-b", required=True, help="Task B JSONL")
    parser.add_argument("--buffer-ratio", type=float, default=0.2)
    parser.add_argument("--buffer-max", type=int, default=100)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    print(f"Device: {device}")
    print(f"Model : {cfg.model.name}")

    def split(ds, val_ratio):
        n_val = max(1, int(len(ds) * val_ratio))
        return ds.select(range(n_val, len(ds))), ds.select(range(n_val))

    ds_a = load_jsonl_dataset(args.task_a)
    ds_b = load_jsonl_dataset(args.task_b)
    train_a, val_a = split(ds_a, args.val_ratio)
    train_b, val_b = split(ds_b, args.val_ratio)

    print(f"Task A: {len(train_a)} train / {len(val_a)} val")
    print(f"Task B: {len(train_b)} train / {len(val_b)} val")

    results = []
    for use_replay, label in [(False, "Naive"), (True, "Replay Buffer")]:
        r = run_experiment(
            label, cfg,
            train_a, train_b, val_a, val_b,
            device, use_replay,
            args.buffer_ratio, args.buffer_max,
        )
        results.append(r)

    print_table(results)

    out_dir = Path(cfg.evaluation.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"continual_replay_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"model": cfg.model.name, "results": results}, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
