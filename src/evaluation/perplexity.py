"""Perplexity evaluation (fast alternative to MMLU for quick comparisons)."""
import math

import torch
from datasets import Dataset
from tqdm import tqdm


def compute_perplexity(
    model,
    tokenizer,
    dataset: Dataset,
    device: str,
    max_samples: int = 100,
    max_length: int = 256,
) -> float:
    """Compute mean perplexity over dataset['text'] entries."""
    model.eval()
    total_loss = 0.0
    n = min(max_samples, len(dataset))

    for i in tqdm(range(n), desc="Perplexity", leave=False):
        text = dataset[i]["text"]
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        total_loss += outputs.loss.item()

    return math.exp(total_loss / n)
