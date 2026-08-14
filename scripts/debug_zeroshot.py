"""Zero-shot base model (no LoRA) raw outputs for diagnosis."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kathe.indic_processor import SRC_LANG, TGT_LANG, IndicProcessor


def translate(model, tok, sents, device="cuda"):
    ip = IndicProcessor(inference=True)
    pre = ip.preprocess_batch(sents, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    inputs = tok(pre, truncation=True, padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_length=96, num_beams=5)
    raw = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    post = ip.postprocess_batch(raw, lang=TGT_LANG)
    return raw, post


def main() -> None:
    sents = [
        "She was a true visionary.",
        "I go to my school daily.",
        "You are a waster of time.",
        "Hello, how are you?",
        "Thank you so much.",
        "Please sit down.",
    ]
    tok = AutoTokenizer.from_pretrained(
        "ai4bharat/indictrans2-en-indic-1B", trust_remote_code=True
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        "ai4bharat/indictrans2-en-indic-1B",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).cuda().eval()

    raw, post = translate(model, tok, sents)
    print("ZERO-SHOT BASE:")
    for en, r, p in zip(sents, raw, post):
        print("EN :", en)
        print("RAW:", r)
        print("POST:", p)
        print("---")


if __name__ == "__main__":
    main()
