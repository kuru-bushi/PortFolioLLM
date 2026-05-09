"""MMLU evaluation using log-likelihood scoring (logit-based, not greedy decode).

Loglikelihood scoring picks the answer option whose tokens receive the highest
sum log-probability given the prompt.  This matches the standard evaluation
protocol and avoids the ~10-30 pp accuracy penalty of generate-and-regex.
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch
import torch.nn.functional as F
from tqdm import tqdm

LETTERS = ["A", "B", "C", "D"]


def _format_question(question: str, choices: List[str]) -> str:
    body = question + "\n"
    for letter, choice in zip(LETTERS, choices):
        body += f"{letter}. {choice}\n"
    return body


def _build_prompt(
    question: str,
    choices: List[str],
    subject: str,
    few_shot: List[Dict],
) -> str:
    header = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
    shots = ""
    for ex in few_shot:
        shots += _format_question(ex["question"], ex["choices"])
        shots += f"Answer: {LETTERS[ex['answer']]}\n\n"
    return header + shots + _format_question(question, choices) + "Answer:"


def _score_choice(
    model,
    tokenizer,
    context: str,
    letter: str,
    device: str,
) -> float:
    """Return sum log-prob of ' <letter>' tokens given the context string."""
    choice_str = " " + letter

    ctx_ids = tokenizer.encode(context, add_special_tokens=False)
    choice_ids = tokenizer.encode(choice_str, add_special_tokens=False)
    full_ids = ctx_ids + choice_ids

    input_tensor = torch.tensor([full_ids], device=device)
    with torch.no_grad():
        logits = model(input_ids=input_tensor).logits[0]  # (seq_len, vocab)

    log_probs = F.log_softmax(logits, dim=-1)
    score = 0.0
    for i, tok_id in enumerate(choice_ids):
        pos = len(ctx_ids) - 1 + i  # logit at pos predicts token at pos+1
        score += log_probs[pos, tok_id].item()
    return score


def evaluate_subject(
    model,
    tokenizer,
    subject_dir: Path,
    subject: str,
    split: str,
    few_shot_k: int,
    device: str,
    max_samples: Optional[int],
) -> Dict:
    dev_file = subject_dir / "dev.jsonl"
    test_file = subject_dir / f"{split}.jsonl"

    if not test_file.exists():
        return {}

    few_shot: List[Dict] = []
    if few_shot_k > 0 and dev_file.exists():
        with open(dev_file, encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= few_shot_k:
                    break
                few_shot.append(json.loads(line))

    lines = test_file.read_text(encoding="utf-8").splitlines()
    if max_samples:
        lines = lines[:max_samples]

    correct = total = 0
    for line in tqdm(lines, desc=subject, leave=False):
        item = json.loads(line)
        prompt = _build_prompt(item["question"], item["choices"], subject, few_shot)
        scores = [_score_choice(model, tokenizer, prompt, l, device) for l in LETTERS]
        predicted = LETTERS[scores.index(max(scores))]
        gold = LETTERS[item["answer"]]
        correct += predicted == gold
        total += 1

    return {
        "subject": subject,
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
    }


def evaluate_mmlu(
    model,
    tokenizer,
    raw_dir: str,
    subjects: Union[str, List[str]] = "all",
    split: str = "test",
    num_few_shot: int = 5,
    device: str = "cuda",
    max_samples: Optional[int] = None,
) -> Dict:
    """Evaluate model on MMLU; returns overall accuracy and per-subject breakdown."""
    mmlu_dir = Path(raw_dir) / "mmlu"

    if subjects == "all":
        subject_dirs = sorted(
            d for d in mmlu_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
        )
        subject_list = [d.name for d in subject_dirs]
    else:
        subject_list = subjects if isinstance(subjects, list) else [subjects]

    per_subject = []
    for subject in tqdm(subject_list, desc="MMLU subjects"):
        result = evaluate_subject(
            model, tokenizer,
            mmlu_dir / subject, subject,
            split, num_few_shot, device, max_samples,
        )
        if result:
            per_subject.append(result)

    total_correct = sum(r["correct"] for r in per_subject)
    total_n = sum(r["total"] for r in per_subject)

    return {
        "overall_accuracy": total_correct / total_n if total_n else 0.0,
        "total_correct": total_correct,
        "total_samples": total_n,
        "by_subject": per_subject,
    }
