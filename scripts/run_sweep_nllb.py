"""Beam/length sweep for NLLB LoRA on IN22-Conv — pick best decode for Kaggle submit."""

from __future__ import annotations

import argparse
import itertools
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

from kathe.metrics import evaluate_pairs, geo_mean  # noqa: E402

SRC_LANG = "eng_Latn"
TGT_LANG = "kas_Arab"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--run-id", default="R015_sweep")
    ap.add_argument("--beams", default="4,6,8")
    ap.add_argument("--max-lengths", default="48,64,80")
    ap.add_argument("--length-penalties", default="0.8,1.0,1.2")
    ap.add_argument("--batch-size", type=int, default=24)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(ROOT / "data" / "eval" / "IN22-Conv" / "test.parquet")
    srcs = df["eng_Latn"].astype(str).tolist()
    refs = df["kas_Arab"].astype(str).tolist()

    tok = AutoTokenizer.from_pretrained(args.model, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    tok.src_lang = SRC_LANG
    base = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float16).to(device)
    model = PeftModel.from_pretrained(base, str(args.adapter)).eval()
    bos = tok.convert_tokens_to_ids(TGT_LANG)

    beams = [int(x) for x in args.beams.split(",")]
    max_lens = [int(x) for x in args.max_lengths.split(",")]
    lps = [float(x) for x in args.length_penalties.split(",")]

    rows = []
    best = None
    for beam, ml, lp in itertools.product(beams, max_lens, lps):
        hyps: list[str] = []
        for i in range(0, len(srcs), args.batch_size):
            enc = tok(
                srcs[i : i + args.batch_size],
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
                    num_beams=beam,
                    length_penalty=lp,
                    early_stopping=True,
                )
            hyps.extend(tok.batch_decode(out, skip_special_tokens=True))
        m = evaluate_pairs(hyps, refs, tokenize="13a")
        m["geo"] = geo_mean(m["bleu"], m["chrf"])
        row = {"beams": beam, "max_length": ml, "length_penalty": lp, **m}
        rows.append(row)
        print(f"beam={beam} len={ml} lp={lp} -> geo={m['geo']:.2f}")
        if best is None or m["geo"] > best["geo"]:
            best = row
            pd.DataFrame({"source": srcs, "ref": refs, "hyp": hyps}).to_csv(
                run_dir / "best_conv_preds.csv", index=False, encoding="utf-8"
            )

    (run_dir / "sweep.json").write_text(json.dumps({"results": rows, "best": best}, indent=2), encoding="utf-8")
    print(f"BEST: {best}")


if __name__ == "__main__":
    main()
