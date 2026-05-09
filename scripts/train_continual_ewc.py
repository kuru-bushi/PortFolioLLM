#!/usr/bin/env python3
"""Continual learning with EWC (Elastic Weight Consolidation).

EWC adds a regularisation penalty that slows updates to parameters that were
important for Task A, measured by the diagonal of the Fisher information matrix.

Loss on Task B = CE_loss(B) + λ * Σ F_i * (θ_i - θ_A*_i)²

Compares three strategies:
  1. Naive        — fine-tune on B only
  2. Replay       — fine-tune on B + small buffer from A  (reference from replay script)
  3. EWC          — fine-tune on B with EWC penalty

Usage:
  python scripts/train_continual_ewc.py \\
    --config config/config.yaml \\
    --task-a data/task_a.jsonl \\
    --task-b data/task_b.jsonl \\
    --lambda-ewc 1000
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

from src.config import load_config
from src.evaluation.perplexity import compute_perplexity
from src.models.loader import get_device, load_base_model, load_tokenizer
from src.training.ewc import EWCTrainer, compute_fisher, snapshot_params
from src.training.replay import build_replay_buffer, mix_with_replay
from src.training.trainer import apply_lora, load_jsonl_dataset


def _training_args(output_dir: str, cfg) -> TrainingArguments:
    return TrainingArguments(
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


def train_phase_a(cfg, task_a_train, device: str, fisher_samples: int = 200):
    """Train on Task A with LoRA; return (model, tokenizer, fisher, optimal_params)."""
    print("\n  Phase 1: Train on Task A")
    tokenizer = load_tokenizer(cfg.model.name, cfg.model.cache_dir)
    model, device = load_base_model(cfg.model.name, cfg.model.cache_dir, device=device)
    model = apply_lora(model, cfg)

    ckpt_dir = str(Path(cfg.training.output_dir) / "ewc_phaseA")
    train_args = _training_args(ckpt_dir, cfg)
    trainer = EWCTrainer(
        model=model,
        args=train_args,
        train_dataset=task_a_train,
        tokenizer=tokenizer,
        max_seq_length=cfg.training.max_seq_length,
        dataset_text_field="text",
        packing=False,
    )
    trainer.train()
    print("  Computing Fisher information matrix…")
    fisher = compute_fisher(model, tokenizer, task_a_train, device, n_samples=fisher_samples)
    optimal = snapshot_params(model)

    return model, tokenizer, fisher, optimal, device


def train_phase_b(
    label: str,
    cfg,
    task_b_train,
    task_a_val,
    task_b_val,
    device: str,
    model_a,
    tokenizer,
    fisher=None,
    optimal_params=None,
    lambda_ewc: float = 0.0,
    replay_data=None,
) -> dict:
    """Re-use Task A model weights and continue training on Task B."""
    print(f"\n  [{label}]  Phase 2: Train on Task B")
    import copy
    model = copy.deepcopy(model_a)

    b_train = task_b_train if replay_data is None else mix_with_replay(task_b_train, replay_data)

    ckpt_dir = str(Path(cfg.training.output_dir) / f"ewc_{label.lower().replace(' ', '_')}")
    args = _training_args(ckpt_dir, cfg)
    trainer = EWCTrainer(
        model=model,
        args=args,
        train_dataset=b_train,
        tokenizer=tokenizer,
        max_seq_length=cfg.training.max_seq_length,
        dataset_text_field="text",
        packing=False,
    )
    if lambda_ewc > 0 and fisher is not None:
        trainer.set_ewc(fisher, optimal_params, lambda_ewc)
        print(f"  EWC penalty enabled  (λ={lambda_ewc})")
    else:
        print("  EWC penalty disabled")

    t0 = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - t0

    ppl_a = compute_perplexity(model, tokenizer, task_a_val, device)
    ppl_b = compute_perplexity(model, tokenizer, task_b_val, device)
    print(f"  → PPL on Task A: {ppl_a:.2f}  |  PPL on Task B: {ppl_b:.2f}  ({elapsed:.0f}s)")

    return {
        "strategy": label,
        "ppl_taskA_after_taskB": round(ppl_a, 2),
        "ppl_taskB_after_taskB": round(ppl_b, 2),
        "time_phaseB_sec": round(elapsed, 1),
    }


def print_table(ppl_a_after_a: float, rows: list) -> None:
    print(f"\n{'='*65}")
    print("  CONTINUAL LEARNING — EWC vs NAIVE vs REPLAY")
    print(f"{'='*65}")
    print(f"  Reference — PPL on Task A right after Task A training: {ppl_a_after_a:.2f}")
    print()

    headers = ["Strategy", "PPL-A(→B)", "PPL-B(→B)", "Time(s)"]
    col_w = [20, 12, 12, 10]
    fmt = "  ".join(f"{{:<{w}}}" for w in col_w)
    sep = "  ".join("-" * w for w in col_w)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(
            r["strategy"],
            f"{r['ppl_taskA_after_taskB']:.2f}",
            f"{r['ppl_taskB_after_taskB']:.2f}",
            f"{r['time_phaseB_sec']:.1f}",
        ))
    print()
    print("  PPL-A(→B): perplexity on Task A after training on B  ← lower = less forgetting")
    print("  PPL-B(→B): perplexity on Task B after training on B  ← lower = better adaptation\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Continual learning: EWC")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--task-a", required=True, help="Task A JSONL")
    parser.add_argument("--task-b", required=True, help="Task B JSONL")
    parser.add_argument("--lambda-ewc", type=float, default=1000.0, help="EWC regularisation strength")
    parser.add_argument("--buffer-ratio", type=float, default=0.2)
    parser.add_argument("--buffer-max", type=int, default=100)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--fisher-samples", type=int, default=200, help="Samples for Fisher estimation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    print(f"Device     : {device}")
    print(f"Model      : {cfg.model.name}")
    print(f"λ (EWC)    : {args.lambda_ewc}")

    def split(ds, val_ratio):
        n_val = max(1, int(len(ds) * val_ratio))
        return ds.select(range(n_val, len(ds))), ds.select(range(n_val))

    ds_a = load_jsonl_dataset(args.task_a)
    ds_b = load_jsonl_dataset(args.task_b)
    train_a, val_a = split(ds_a, args.val_ratio)
    train_b, val_b = split(ds_b, args.val_ratio)

    print(f"Task A: {len(train_a)} train / {len(val_a)} val")
    print(f"Task B: {len(train_b)} train / {len(val_b)} val")

    # Phase 1: train on A (shared across all strategies)
    model_a, tokenizer, fisher, optimal, device = train_phase_a(
        cfg, train_a, device, fisher_samples=args.fisher_samples
    )
    ppl_a_after_a = compute_perplexity(model_a, tokenizer, val_a, device)
    print(f"\n  Baseline PPL on Task A (after Phase 1): {ppl_a_after_a:.2f}")

    replay_buf = build_replay_buffer(train_a, buffer_ratio=args.buffer_ratio, max_size=args.buffer_max)

    results = []

    # Strategy 1: Naive
    results.append(train_phase_b(
        "Naive", cfg, train_b, val_a, val_b, device,
        model_a, tokenizer,
    ))

    # Strategy 2: Replay Buffer (reference comparison)
    results.append(train_phase_b(
        "Replay Buffer", cfg, train_b, val_a, val_b, device,
        model_a, tokenizer,
        replay_data=replay_buf,
    ))

    # Strategy 3: EWC
    results.append(train_phase_b(
        "EWC", cfg, train_b, val_a, val_b, device,
        model_a, tokenizer,
        fisher=fisher,
        optimal_params=optimal,
        lambda_ewc=args.lambda_ewc,
    ))

    print_table(ppl_a_after_a, results)

    out_dir = Path(cfg.evaluation.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"continual_ewc_{ts}.json"
    payload = {
        "model": cfg.model.name,
        "lambda_ewc": args.lambda_ewc,
        "ppl_taskA_baseline": round(ppl_a_after_a, 2),
        "results": results,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
