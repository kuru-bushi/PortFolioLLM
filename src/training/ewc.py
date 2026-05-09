"""Elastic Weight Consolidation (EWC) for continual learning.

After training on Task A:
  1. Compute the diagonal Fisher information matrix (approximation of parameter importance).
  2. Snapshot Task A parameters (θ_A*).
When training on Task B:
  3. Add EWC penalty: λ * Σ F_i * (θ_i - θ_A*_i)²
     — this slows changes to parameters that mattered for Task A.
"""
from typing import Dict, Optional

import torch
from tqdm import tqdm
from trl import SFTTrainer


def compute_fisher(
    model,
    tokenizer,
    dataset,
    device: str,
    n_samples: int = 200,
) -> Dict[str, torch.Tensor]:
    """Approximate diagonal Fisher information matrix via squared gradients."""
    model.eval()
    fisher: Dict[str, torch.Tensor] = {
        n: torch.zeros_like(p, device=device)
        for n, p in model.named_parameters()
        if p.requires_grad
    }

    n = min(n_samples, len(dataset))
    for i in tqdm(range(n), desc="Computing Fisher matrix", leave=False):
        text = dataset[i]["text"]
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(device)

        model.zero_grad()
        outputs = model(**inputs, labels=inputs["input_ids"])
        outputs.loss.backward()

        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                fisher[name] += param.grad.detach().pow(2)

    for name in fisher:
        fisher[name] /= n

    return fisher


def snapshot_params(model) -> Dict[str, torch.Tensor]:
    """Store a detached copy of all trainable parameters (θ_A*)."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


class EWCTrainer(SFTTrainer):
    """SFTTrainer extended with an EWC regularisation penalty."""

    def set_ewc(
        self,
        fisher: Dict[str, torch.Tensor],
        optimal_params: Dict[str, torch.Tensor],
        lambda_ewc: float,
    ) -> None:
        self._ewc_fisher = fisher
        self._ewc_optimal = optimal_params
        self._ewc_lambda = lambda_ewc

    def compute_loss(self, model, inputs, return_outputs: bool = False, **kwargs):
        outputs = model(**inputs)
        ce_loss = outputs.loss

        ewc_penalty = torch.tensor(0.0, device=ce_loss.device)
        if hasattr(self, "_ewc_fisher"):
            for name, param in model.named_parameters():
                if param.requires_grad and name in self._ewc_fisher:
                    f = self._ewc_fisher[name].to(param.device)
                    opt = self._ewc_optimal[name].to(param.device)
                    ewc_penalty += (f * (param - opt).pow(2)).sum()

        loss = ce_loss + self._ewc_lambda * ewc_penalty
        return (loss, outputs) if return_outputs else loss
