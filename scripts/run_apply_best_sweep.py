"""Apply best R015 sweep decode settings to full Kaggle test → submission CSV."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SRC_LANG = "eng_Latn"
TGT_LANG = "kas_Arab"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--sweep-json", type=Path, default=ROOT / "runs" / "R015_sweep" / "sweep.json")
    ap.add_argument("--run-id", default="R015b_best_decode")
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--fallback-beams", type=int, default=8)
    ap.add_argument("--fallback-max-length", type=int, default=64)
    ap.add_argument("--fallback-lp", type=float, default=0.9)
    args = ap.parse_args()

    beams, ml, lp = args.fallback_beams, args.fallback_max_length, args.fallback_lp
    if args.sweep_json.exists():
        data = json.loads(args.sweep_json.read_text(encoding="utf-8"))
        best = data.get("best") or {}
        beams = int(best.get("beams", beams))
        ml = int(best.get("max_length", ml))
        lp = float(best.get("length_penalty", lp))
        print(f"Using sweep best: beams={beams} max_length={ml} lp={lp} geo={best.get('geo')}")
    else:
        print(f"No sweep.json — fallback beams={beams} len={ml} lp={lp}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    tok.src_lang = SRC_LANG
    base = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device)
    model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    bos = tok.convert_tokens_to_ids(TGT_LANG)

    test = pd.read_csv(ROOT / "data" / "kaggle" / "englishdev.csv")
    eng_col = "english_text" if "english_text" in test.columns else test.columns[1]
    id_col = "ID" if "ID" in test.columns else test.columns[0]
    texts = test[eng_col].astype(str).tolist()

    hyps: list[str] = []
    for i in tqdm(range(0, len(texts), args.batch_size), desc="best_decode"):
        enc = tok(
            texts[i : i + args.batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
        ).to(device)
        with torch.inference_mode():
            out = model.generate(
                **enc,
                forced_bos_token_id=bos,
                max_length=ml,
                num_beams=beams,
                length_penalty=lp,
                early_stopping=True,
            )
        hyps.extend(tok.batch_decode(out, skip_special_tokens=True))

    out = ROOT / "submissions" / f"submission_{args.run_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "kashmiri_text"])
        for i, h in zip(test[id_col].tolist(), hyps):
            w.writerow([i, h])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
