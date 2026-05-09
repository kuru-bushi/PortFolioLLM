"""LoRA / QLoRA fine-tuning via HuggingFace PEFT + TRL SFTTrainer.

継続学習（チェックポイント再開）は training.resume_from_checkpoint に
チェックポイントのパスを設定することで実現する。
カタストロフィック・フォゲッティングを防ぐ EWC / リプレイバッファは
train_continual_ewc.py / train_continual_replay.py を参照。

apply_lora と _resolve_target_modules は他スクリプトからも import して使う。
"""
import json
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import DataCollatorForLanguageModeling, TrainingArguments
from trl import SFTTrainer

# Default target modules per model family
_TARGET_MODULES = {
    "llama": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "mistral": ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "gpt2": ["c_attn", "c_proj"],
    "gpt-neo": ["q_proj", "v_proj"],
    "default": ["q_proj", "v_proj"],
}


def _resolve_target_modules(model_name: str, override) -> list:
    if override:
        return override if isinstance(override, list) else list(override)
    name = model_name.lower()
    for key, modules in _TARGET_MODULES.items():
        if key in name:
            return modules
    return _TARGET_MODULES["default"]


def apply_lora(model, cfg):
    target_modules = _resolve_target_modules(
        cfg.model.name, cfg.training.get("lora_target_modules")
    )
    if cfg.training.method == "qlora":
        model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.training.lora_r,
        lora_alpha=cfg.training.lora_alpha,
        lora_dropout=cfg.training.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def load_jsonl_dataset(path: str) -> Dataset:
    """Load a JSONL fine-tuning dataset.

    Accepted formats:
      {"text": "..."}
      {"input": "...", "output": "..."}
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            if "text" in item:
                rows.append({"text": item["text"]})
            elif "input" in item and "output" in item:
                rows.append({"text": f"### Input:\n{item['input']}\n\n### Output:\n{item['output']}"})
            else:
                raise ValueError(
                    f"Each JSONL row must have 'text' or ('input' + 'output'). Got: {list(item.keys())}"
                )
    return Dataset.from_list(rows)


def run_training(
    model,
    tokenizer,
    train_dataset: Dataset,
    cfg,
    eval_dataset: Optional[Dataset] = None,
) -> SFTTrainer:
    model = apply_lora(model, cfg)

    resume = cfg.training.get("resume_from_checkpoint")

    training_args = TrainingArguments(
        output_dir=cfg.training.output_dir,
        num_train_epochs=cfg.training.num_train_epochs,
        per_device_train_batch_size=cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.training.gradient_accumulation_steps,
        learning_rate=cfg.training.learning_rate,
        warmup_ratio=cfg.training.warmup_ratio,
        lr_scheduler_type=cfg.training.lr_scheduler_type,
        logging_steps=cfg.training.logging_steps,
        save_steps=cfg.training.save_steps,
        save_total_limit=cfg.training.save_total_limit,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to="none",
        dataloader_drop_last=True,
        optim="adamw_torch",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        max_seq_length=cfg.training.max_seq_length,
        dataset_text_field="text",
        packing=False,
    )

    trainer.train(resume_from_checkpoint=resume if resume else None)

    adapter_dir = Path(cfg.training.output_dir) / "final_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Save training history
    log_path = Path(cfg.training.output_dir) / "train_log.json"
    with open(log_path, "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)

    print(f"\nAdapter saved to: {adapter_dir}")
    print(f"Training log:     {log_path}")

    return trainer
