"""ROUGE and BLEU metrics for generation evaluation."""
from typing import Dict, List

import sacrebleu
from rouge_score import rouge_scorer


def compute_rouge(predictions: List[str], references: List[str]) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    accum: Dict[str, List[float]] = {"rouge1": [], "rouge2": [], "rougeL": []}
    for pred, ref in zip(predictions, references):
        scores = scorer.score(ref, pred)
        for key in accum:
            accum[key].append(scores[key].fmeasure)
    return {k: sum(v) / len(v) if v else 0.0 for k, v in accum.items()}


def compute_bleu(predictions: List[str], references: List[str]) -> float:
    result = sacrebleu.corpus_bleu(predictions, [references])
    return result.score


def compute_generation_metrics(predictions: List[str], references: List[str]) -> Dict:
    rouge = compute_rouge(predictions, references)
    bleu = compute_bleu(predictions, references)
    return {"rouge": rouge, "bleu": bleu}
