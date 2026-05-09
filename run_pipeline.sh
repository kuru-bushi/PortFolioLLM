#!/usr/bin/env bash
# Full pipeline: download → [train] → evaluate
# Usage examples:
#   bash run_pipeline.sh                              # base-only eval
#   bash run_pipeline.sh --dataset data/my_train.jsonl
#   bash run_pipeline.sh --skip-download --skip-train --models gpt2 gpt2:checkpoints/final_adapter
#   bash run_pipeline.sh --dataset data/train.jsonl --resume checkpoints/checkpoint-500  # 継続学習

set -euo pipefail

CONFIG="config/config.yaml"
DATASET=""
RESUME=""
SKIP_DOWNLOAD=false
SKIP_TRAIN=false
SKIP_EVAL=false
EXTRA_MODELS=()

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)    CONFIG="$2";   shift 2 ;;
        --dataset)   DATASET="$2";  shift 2 ;;
        --resume)    RESUME="$2";   shift 2 ;;
        --skip-download) SKIP_DOWNLOAD=true; shift ;;
        --skip-train)    SKIP_TRAIN=true;    shift ;;
        --skip-evaluate) SKIP_EVAL=true;     shift ;;
        --models)
            shift
            while [[ $# -gt 0 && "$1" != --* ]]; do
                EXTRA_MODELS+=("$1"); shift
            done
            ;;
        *) echo "Unknown argument: $1"; exit 1 ;;
    esac
done

echo "Config : $CONFIG"

# ─── Step 1: Download ────────────────────────────────────────────────────────
if [ "$SKIP_DOWNLOAD" = false ]; then
    echo ""
    echo "════════════════════════════════════════"
    echo "  1/3  Download Data"
    echo "════════════════════════════════════════"
    python scripts/download_data.py --config "$CONFIG"
fi

# ─── Step 2: Train ───────────────────────────────────────────────────────────
if [ "$SKIP_TRAIN" = false ]; then
    if [ -z "$DATASET" ]; then
        echo ""
        echo "Skipping training: --dataset not provided. Use --skip-train to suppress."
    else
        echo ""
        echo "════════════════════════════════════════"
        echo "  2/3  Train (LoRA / QLoRA)"
        echo "════════════════════════════════════════"
        TRAIN_CMD="python scripts/train.py --config $CONFIG --dataset $DATASET"
        if [ -n "$RESUME" ]; then
            TRAIN_CMD="$TRAIN_CMD --resume $RESUME"
        fi
        eval "$TRAIN_CMD"
    fi
fi

# ─── Step 3: Evaluate ────────────────────────────────────────────────────────
if [ "$SKIP_EVAL" = false ]; then
    echo ""
    echo "════════════════════════════════════════"
    echo "  3/3  Evaluate"
    echo "════════════════════════════════════════"
    EVAL_CMD="python scripts/evaluate.py --config $CONFIG"
    if [ ${#EXTRA_MODELS[@]} -gt 0 ]; then
        EVAL_CMD="$EVAL_CMD --models ${EXTRA_MODELS[*]}"
    fi
    eval "$EVAL_CMD"
fi

echo ""
echo "Pipeline complete."
