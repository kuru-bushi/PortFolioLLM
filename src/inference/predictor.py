"""Batch inference utilities."""
from typing import List, Dict

import torch
from tqdm import tqdm


def run_inference(
    model,
    tokenizer,
    inputs: List[str],
    cfg,
    device: str,
) -> List[Dict[str, str]]:
    """Run batched text generation and return list of {input, output} dicts."""
    model.eval()
    batch_size = cfg.inference.batch_size
    max_new_tokens = cfg.inference.max_new_tokens
    temperature = cfg.inference.temperature
    do_sample = cfg.inference.do_sample

    results: List[Dict[str, str]] = []

    for start in tqdm(range(0, len(inputs), batch_size), desc="Inference"):
        batch = inputs[start : start + batch_size]

        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                temperature=temperature if do_sample else 1.0,
                do_sample=do_sample,
                pad_token_id=tokenizer.eos_token_id,
            )

        prompt_len = encoded["input_ids"].shape[1]
        for i, out in enumerate(output_ids):
            new_tokens = out[prompt_len:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            results.append({"input": batch[i], "output": text})

    return results
