"""Predict + eval + Kaggle CSV with Gemma/koshur-kouter QLoRA adapter."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kathe.metrics import evaluate_pairs, geo_mean  # noqa: E402

PROMPT = (
    "Translate the following English text to Kashmiri (Perso-Arabic script).\n"
    "English: {src}\n"
    "Kashmiri:"
)


def load_model(base: str, adapter: Path, device: str):
    # Keep peak RAM low (Windows pagefile OOM otherwise on 4.5B load).
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(str(adapter), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        base,
        quantization_config=bnb,
        device_map={"": 0} if device == "cuda" else "cpu",
        trust_remote_code=True,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    return tok, model


def extract_kashmiri(text: str) -> str:
    if "Kashmiri:" in text:
        text = text.split("Kashmiri:", 1)[-1]
    return re.sub(r"\s+", " ", text.strip())


@torch.inference_mode()
def translate_batch(
    tokenizer,
    model,
    texts: list[str],
    max_new_tokens: int,
    num_beams: int,
) -> list[str]:
    prompts = [PROMPT.format(src=t.strip()) for t in texts]
    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=192,
    ).to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
    return [extract_kashmiri(d) for d in decoded]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Omarrran/koshur-kouter-ks-en_v1")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--run-id", default="R030_gemma")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-submit", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{args.run_id}] Loading Gemma QLoRA adapter={args.adapter}")
    tokenizer, model = load_model(args.model, args.adapter, device)
    results: dict = {"run_id": args.run_id, "adapter": str(args.adapter), "device": device}

    if not args.skip_eval:
        for name, path in [
            ("IN22-Conv", ROOT / "data" / "eval" / "IN22-Conv" / "test.parquet"),
            ("IN22-Gen", ROOT / "data" / "eval" / "IN22-Gen" / "test.parquet"),
        ]:
            if not path.exists() or name in results:
                continue
            df = pd.read_parquet(path)
            src_col = next(c for c in ("eng_Latn", "sentence_eng_Latn", "source") if c in df.columns)
            ref_col = next(c for c in ("kas_Arab", "sentence_kas_Arab", "target") if c in df.columns)
            srcs = df[src_col].astype(str).tolist()
            refs = df[ref_col].astype(str).tolist()
            hyps: list[str] = []
            for i in tqdm(range(0, len(srcs), args.batch_size), desc=f"eval_{name}"):
                hyps.extend(
                    translate_batch(
                        tokenizer, model, srcs[i : i + args.batch_size],
                        args.max_new_tokens, args.num_beams,
                    )
                )
            scores = evaluate_pairs(hyps, refs, tokenize="13a")
            scores_none = evaluate_pairs(hyps, refs, tokenize="none")
            scores["bleu_none"] = scores_none["bleu"]
            scores["geo"] = geo_mean(scores["bleu"], scores["chrf"])
            results[name] = scores
            print(
                f"[{args.run_id}] {name}: BLEU={scores['bleu']:.2f} "
                f"chrF={scores['chrf']:.2f} geo={scores['geo']:.2f}"
            )

    if not args.skip_submit:
        test_path = ROOT / "data" / "kaggle" / "englishdev.csv"
        test = pd.read_csv(test_path)
        col = "sentence" if "sentence" in test.columns else test.columns[1]
        id_col = "ID" if "ID" in test.columns else test.columns[0]
        texts = test[col].astype(str).tolist()
        hyps = []
        for i in tqdm(range(0, len(texts), args.batch_size), desc="test"):
            hyps.extend(
                translate_batch(
                    tokenizer, model, texts[i : i + args.batch_size],
                    args.max_new_tokens, args.num_beams,
                )
            )
        out = ROOT / "submissions" / f"submission_{args.run_id}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ID", "kashmiri_text"])
            for i, h in zip(test[id_col].tolist(), hyps):
                w.writerow([i, h])
        results["submission"] = str(out)
        print(f"[{args.run_id}] Wrote {out}")

    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
