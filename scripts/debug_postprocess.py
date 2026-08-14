"""Compare raw model decode vs IndicProcessor postprocess."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kathe.indic_processor import SRC_LANG, TGT_LANG, IndicProcessor


def main() -> None:
    sents = [
        "She was a true visionary.",
        "I go to my school daily.",
        "You are a waster of time.",
        "Nobody know whence he has come.",
        "How could you let him wander off like that?",
    ]
    ip = IndicProcessor(inference=True)
    pre = ip.preprocess_batch(sents, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    print("PRE:")
    for p in pre:
        print(" ", p)

    tok = AutoTokenizer.from_pretrained(
        "ai4bharat/indictrans2-en-indic-1B", trust_remote_code=True
    )
    base = AutoModelForSeq2SeqLM.from_pretrained(
        "ai4bharat/indictrans2-en-indic-1B",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, str(ROOT / "models" / "lora_stage2" / "final"))
    model = model.cuda().eval()

    inputs = tok(pre, truncation=True, padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_length=64, num_beams=6)
    raw = tok.batch_decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True)
    post = ip.postprocess_batch(raw, lang=TGT_LANG)

    # also try: Arabic punctuation fix only, NO transliteration
    light = []
    for sent in raw:
        s = (
            sent.replace(" ؟", "؟")
            .replace(" ۔", "۔")
            .replace(" ،", "،")
            .replace("ٮ۪", "ؠ")
            .replace("  ", " ")
            .strip()
        )
        # glue spaced diacritics: "X ٘ Y" -> "X٘Y"
        import re

        s = re.sub(r"\s+([\u064B-\u065F\u0670\u06D6-\u06ED])\s+", r"\1", s)
        s = re.sub(r"\s+([\u064B-\u065F\u0670\u06D6-\u06ED])", r"\1", s)
        s = re.sub(r"([\u064B-\u065F\u0670\u06D6-\u06ED])\s+", r"\1", s)
        light.append(s)

    print("\nCOMPARE:")
    for en, r, p, l in zip(sents, raw, post, light):
        print("EN  :", en)
        print("RAW :", r)
        print("POST:", p)
        print("LIGHT:", l)
        print("---")


if __name__ == "__main__":
    main()
