"""BitFit and IA³ setup utilities (alternatives to LoRA)."""
from typing import Tuple

from peft import IA3Config, TaskType, get_peft_model

# IA³ target modules per model family
_IA3_TARGETS = {
    "llama":   {"target_modules": ["k_proj", "v_proj", "down_proj"], "feedforward_modules": ["down_proj"]},
    "mistral": {"target_modules": ["k_proj", "v_proj", "down_proj"], "feedforward_modules": ["down_proj"]},
    "gpt2":    {"target_modules": ["c_attn", "c_proj"],              "feedforward_modules": ["mlp.c_proj"]},
    "gpt-neo": {"target_modules": ["q_proj", "v_proj"],              "feedforward_modules": ["c_proj"]},
    "default": {"target_modules": ["q_proj", "v_proj"],              "feedforward_modules": ["down_proj"]},
}


def _param_stats(model) -> Tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def apply_bitfit(model) -> Tuple[object, int, int]:
    """Freeze everything except bias terms."""
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "bias" in name:
            param.requires_grad = True
    trainable, total = _param_stats(model)
    return model, trainable, total


def apply_ia3(model, model_name: str) -> Tuple[object, int, int]:
    """Apply IA³ (scales attention keys/values and FFN activations)."""
    name_lower = model_name.lower()
    cfg_kwargs = next(
        (v for k, v in _IA3_TARGETS.items() if k in name_lower),
        _IA3_TARGETS["default"],
    )
    ia3_cfg = IA3Config(task_type=TaskType.CAUSAL_LM, **cfg_kwargs)
    model = get_peft_model(model, ia3_cfg)
    trainable, total = _param_stats(model)
    return model, trainable, total
