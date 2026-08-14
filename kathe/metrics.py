"""Competition metric: geometric mean of BLEU and chrF++."""

from __future__ import annotations

import math

import sacrebleu


def corpus_bleu(hypotheses: list[str], references: list[str]) -> float:
    return sacrebleu.corpus_bleu(hypotheses, [references]).score


def corpus_chrfpp(hypotheses: list[str], references: list[str]) -> float:
    return sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score


def geometric_mean(bleu: float, chrf: float) -> float:
    if bleu <= 0 or chrf <= 0:
        return 0.0
    return math.sqrt(bleu * chrf)


def evaluate_predictions(
    hypotheses: list[str],
    references: list[str],
    tokenize: str = "13a",
) -> dict[str, float]:
    """Official KATHE-style score uses raw strings; pass tokenize='none' for Indic-tokenized text."""
    bleu = sacrebleu.corpus_bleu(hypotheses, [references], tokenize=tokenize).score
    chrf = corpus_chrfpp(hypotheses, references)
    return {
        "bleu": bleu,
        "chrf": chrf,
        "chrfpp": chrf,
        "geo_mean": geometric_mean(bleu, chrf),
        "geo": geometric_mean(bleu, chrf),
    }


# Aliases used by predict scripts
evaluate_pairs = evaluate_predictions
geo_mean = geometric_mean


def indic_tokenize_ur(texts: list[str]) -> list[str]:
    """Lightweight Urdu/Arabic-script word tokenize for fairer BLEU on Kashmiri."""
    import re

    out: list[str] = []
    for t in texts:
        t = re.sub(r"([،۔؟!;:,.\"'()\[\]{}])", r" \1 ", t)
        t = re.sub(r"\s+", " ", t).strip()
        out.append(t)
    return out


def evaluate_indic(
    hypotheses: list[str],
    references: list[str],
) -> dict[str, float]:
    """BLEU with tokenize=none after light Indic spacing (closer to official IT2 eval)."""
    return evaluate_predictions(
        indic_tokenize_ur(hypotheses),
        indic_tokenize_ur(references),
        tokenize="none",
    )
