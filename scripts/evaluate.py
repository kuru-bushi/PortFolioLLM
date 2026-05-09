#!/usr/bin/env python3
"""Evaluate one or more models on MMLU (loglikelihood) and/or generation metrics (ROUGE/BLEU).

Usage examples:
  # Evaluate base model only
  python scripts/evaluate.py --config config/config.yaml

  # Compare base model vs fine-tuned adapter
  python scripts/evaluate.py \\
    --models gpt2 gpt2:checkpoints/final_adapter

  # Evaluate base Llama + fine-tuned Llama
  python scripts/evaluate.py \\
    --models meta-llama/Llama-2-7b-hf:checkpoints/final_adapter
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.evaluation.metrics import compute_generation_metrics
from src.evaluation.mmlu_eval import evaluate_mmlu
from src.inference.predictor import run_inference
from src.models.loader import (
    get_device,
    load_base_model,
    load_model_with_adapter,
    load_tokenizer,
)


def _parse_model_spec(spec: str) -> Tuple[str, Optional[str]]:
    """Parse 'model_name' or 'model_name:adapter_path'."""
    parts = spec.split(":", 1)
    return parts[0], parts[1] if len(parts) == 2 else None


def _evaluate_single(model_name: str, adapter_path: Optional[str], cfg, device: str) -> Dict:
    tokenizer = load_tokenizer(model_name, cfg.model.cache_dir)

    if adapter_path:
        model, device = load_model_with_adapter(model_name, adapter_path, cfg.model.cache_dir, device)
    else:
        model, device = load_base_model(model_name, cfg.model.cache_dir, device=device)
        model.eval()

    results: Dict = {}

    if cfg.evaluation.run_mmlu:
        print("  → Running MMLU evaluation (loglikelihood)…")
        results["mmlu"] = evaluate_mmlu(
            model,
            tokenizer,
            raw_dir=cfg.data.raw_dir,
            subjects=cfg.data.mmlu_subjects,
            split=cfg.data.mmlu_split,
            num_few_shot=cfg.data.mmlu_num_few_shot,
            device=device,
            max_samples=cfg.evaluation.get("mmlu_max_samples"),
        )

    if cfg.evaluation.run_generation:
        gen_dataset = cfg.data.get("generation_dataset")
        if gen_dataset == "cnn_dailymail" or gen_dataset is None:
            dataset_path = Path(cfg.data.raw_dir) / "generation" / "cnn_dailymail.jsonl"
        else:
            dataset_path = Path(gen_dataset)

        if dataset_path.exists():
            print("  → Running generation evaluation (ROUGE / BLEU)…")
            inputs, references = [], []
            with open(dataset_path, encoding="utf-8") as f:
                for line in f:
                    item = json.loads(line.strip())
                    inputs.append(item["input"])
                    references.append(item["reference"])

            preds = run_inference(model, tokenizer, inputs, cfg, device)
            predictions = [p["output"] for p in preds]
            results["generation"] = compute_generation_metrics(predictions, references)
        else:
            print(f"  Warning: generation dataset not found at {dataset_path} — skipping.")

    return results


def _print_summary(all_results: Dict[str, Dict]) -> None:
    sep = "=" * 65
    print(f"\n{sep}")
    print("EVALUATION SUMMARY")
    print(sep)

    rows = []
    for label, res in all_results.items():
        row = {"model": label}
        if "mmlu" in res:
            row["mmlu_acc"] = f"{res['mmlu']['overall_accuracy']:.4f}"
            row["mmlu_n"] = str(res["mmlu"]["total_samples"])
        if "generation" in res:
            g = res["generation"]
            row["rouge1"] = f"{g['rouge']['rouge1']:.4f}"
            row["rouge2"] = f"{g['rouge']['rouge2']:.4f}"
            row["rougeL"] = f"{g['rouge']['rougeL']:.4f}"
            row["bleu"] = f"{g['bleu']:.2f}"
        rows.append(row)

    # Determine columns to print
    headers = ["model"]
    if any("mmlu_acc" in r for r in rows):
        headers += ["mmlu_acc", "mmlu_n"]
    if any("rouge1" in r for r in rows):
        headers += ["rouge1", "rouge2", "rougeL", "bleu"]

    col_widths = {h: max(len(h), max(len(r.get(h, "-")) for r in rows)) for h in headers}
    fmt = "  ".join(f"{{:<{col_widths[h]}}}" for h in headers)

    print(fmt.format(*headers))
    print("  ".join("-" * col_widths[h] for h in headers))
    for row in rows:
        print(fmt.format(*[row.get(h, "-") for h in headers]))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LLM models")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        metavar="MODEL[:ADAPTER]",
        help=(
            "Models to evaluate. Format: 'model_name' or 'model_name:adapter_path'. "
            "Defaults to config model + inference.adapter_path."
        ),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    print(f"Device: {device}\n")

    # Build list of (model_name, adapter_path) to evaluate
    if args.models:
        specs: List[Tuple[str, Optional[str]]] = [_parse_model_spec(m) for m in args.models]
    else:
        specs = [(cfg.model.name, cfg.inference.get("adapter_path"))]

    out_dir = Path(cfg.evaluation.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Dict] = {}
    for model_name, adapter_path in specs:
        label = model_name + (f" + {adapter_path}" if adapter_path else " (base)")
        print(f"Evaluating: {label}")
        all_results[label] = _evaluate_single(model_name, adapter_path, cfg, device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = out_dir / f"results_{timestamp}.json"
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    _print_summary(all_results)
    print(f"Full results saved to {results_file}")


if __name__ == "__main__":
    main()
