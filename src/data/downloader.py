"""Data download utilities: MMLU and optional generation benchmarks."""
import json
from pathlib import Path
from typing import Union, List

from datasets import load_dataset
from tqdm import tqdm

MMLU_SUBJECTS = [
    "abstract_algebra", "anatomy", "astronomy", "business_ethics",
    "clinical_knowledge", "college_biology", "college_chemistry",
    "college_computer_science", "college_mathematics", "college_medicine",
    "college_physics", "computer_security", "conceptual_physics",
    "econometrics", "electrical_engineering", "elementary_mathematics",
    "formal_logic", "global_facts", "high_school_biology",
    "high_school_chemistry", "high_school_computer_science",
    "high_school_european_history", "high_school_geography",
    "high_school_government_and_politics", "high_school_macroeconomics",
    "high_school_mathematics", "high_school_microeconomics",
    "high_school_physics", "high_school_psychology",
    "high_school_statistics", "high_school_us_history",
    "high_school_world_history", "human_aging", "human_sexuality",
    "international_law", "jurisprudence", "logical_fallacies",
    "machine_learning", "management", "marketing", "medical_genetics",
    "miscellaneous", "moral_disputes", "moral_scenarios", "nutrition",
    "philosophy", "prehistory", "professional_accounting",
    "professional_law", "professional_medicine", "professional_psychology",
    "public_relations", "security_studies", "sociology",
    "us_foreign_policy", "virology", "world_religions",
]


def _save_split(split_data, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for item in split_data:
            row = {
                "question": item["question"],
                "choices": item["choices"],
                "answer": int(item["answer"]),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def download_mmlu(raw_dir: str, subjects: Union[str, List[str]] = "all") -> None:
    """Download MMLU to <raw_dir>/mmlu/<subject>/{dev,validation,test}.jsonl."""
    save_dir = Path(raw_dir) / "mmlu"
    cache_dir = save_dir / ".cache"
    save_dir.mkdir(parents=True, exist_ok=True)

    subject_list = MMLU_SUBJECTS if subjects == "all" else (
        subjects if isinstance(subjects, list) else [subjects]
    )

    for subject in tqdm(subject_list, desc="Downloading MMLU"):
        subject_dir = save_dir / subject
        if (subject_dir / "test.jsonl").exists():
            continue
        subject_dir.mkdir(exist_ok=True)
        try:
            ds = load_dataset(
                "cais/mmlu",
                subject,
                cache_dir=str(cache_dir),
                trust_remote_code=True,
            )
            for split_name, split_data in ds.items():
                _save_split(split_data, subject_dir / f"{split_name}.jsonl")
        except Exception as e:
            print(f"  Warning: failed to download '{subject}': {e}")

    print(f"MMLU saved to {save_dir}")


def download_cnn_dailymail(raw_dir: str, num_samples: int = 1000) -> None:
    """Download CNN/DailyMail subset as JSONL with 'input' and 'reference' fields."""
    save_path = Path(raw_dir) / "generation" / "cnn_dailymail.jsonl"
    if save_path.exists():
        print(f"CNN/DailyMail already exists at {save_path}")
        return

    save_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(raw_dir) / ".cache"

    ds = load_dataset(
        "cnn_dailymail",
        "3.0.0",
        split=f"test[:{num_samples}]",
        cache_dir=str(cache_dir),
        trust_remote_code=True,
    )

    with open(save_path, "w", encoding="utf-8") as f:
        for item in ds:
            row = {
                "input": "Summarize the following article:\n" + item["article"],
                "reference": item["highlights"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"CNN/DailyMail ({num_samples} samples) saved to {save_path}")
