#!/usr/bin/env python3
"""Run batch inference on an input JSONL file and save predictions."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.inference.predictor import run_inference
from src.models.loader import (
    get_device,
    load_base_model,
    load_model_with_adapter,
    load_tokenizer,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch inference")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--input", required=True, help="Input JSONL (field: 'input')")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--model", default=None, help="Model name/path (overrides config)")
    parser.add_argument("--adapter", default=None, help="LoRA adapter dir (overrides config)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()

    model_name = args.model or cfg.inference.get("model_path") or cfg.model.name
    adapter_path = args.adapter or cfg.inference.get("adapter_path")

    tokenizer = load_tokenizer(model_name, cfg.model.cache_dir)

    if adapter_path:
        print(f"Loading model '{model_name}' + adapter '{adapter_path}'")
        model, device = load_model_with_adapter(model_name, adapter_path, cfg.model.cache_dir, device)
    else:
        print(f"Loading base model '{model_name}'")
        model, device = load_base_model(model_name, cfg.model.cache_dir, device=device)
        model.eval()

    inputs: list[str] = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            inputs.append(json.loads(line.strip())["input"])

    print(f"Running inference on {len(inputs)} examples…")
    results = run_inference(model, tokenizer, inputs, cfg, device)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Predictions saved to {out_path}")


if __name__ == "__main__":
    main()
