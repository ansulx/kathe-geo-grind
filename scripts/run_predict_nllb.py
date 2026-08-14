"""Predict + submit with NLLB En→Kashmiri LoRA (or base)."""

from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kathe.metrics import evaluate_pairs, geo_mean  # noqa: E402

SRC_LANG = "eng_Latn"
TGT_LANG = "kas_Arab"


def load_model(base: str, adapter: Path | None, device: str):
    tokenizer = AutoTokenizer.from_pretrained(
        str(adapter) if adapter and (adapter / "tokenizer_config.json").exists() else base,
        src_lang=SRC_LANG,
        tgt_lang=TGT_LANG,
    )
    tokenizer.src_lang = SRC_LANG
    model = AutoModelForSeq2SeqLM.from_pretrained(
        base,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter))
    model.config.forced_bos_token_id = tokenizer.convert_tokens_to_ids(TGT_LANG)
    model.to(device)
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def translate_batch(
    tokenizer,
    model,
    texts: list[str],
    device: str,
    max_length: int,
    num_beams: int,
    length_penalty: float = 1.0,
) -> list[str]:
    tokenizer.src_lang = SRC_LANG
    enc = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    ).to(device)
    out = model.generate(
        **enc,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids(TGT_LANG),
        max_length=max_length,
        num_beams=num_beams,
        length_penalty=length_penalty,
        early_stopping=True,
    )
    return tokenizer.batch_decode(out, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--base-only", action="store_true", help="Force zero-shot (ignore adapters)")
    parser.add_argument("--run-id", default="R010_nllb")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--length-penalty", type=float, default=1.0)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-submit", action="store_true")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter = None if args.base_only else args.adapter
    if adapter is None and not args.base_only:
        cand = ROOT / "models" / "nllb_lora_gold" / "final"
        adapter = cand if cand.exists() else None

    print(f"[{args.run_id}] Loading NLLB on {device} adapter={adapter}")
    tokenizer, model = load_model(args.model, adapter, device)

    results: dict = {"run_id": args.run_id, "adapter": str(adapter), "device": device}

    if not args.skip_eval:
        for name, path in [
            ("IN22-Conv", ROOT / "data" / "eval" / "IN22-Conv" / "test.parquet"),
            ("IN22-Gen", ROOT / "data" / "eval" / "IN22-Gen" / "test.parquet"),
            # legacy layout fallbacks
            ("IN22-Conv", ROOT / "data" / "eval" / "IN22-Conv" / "train-00000-of-00001.parquet"),
            ("IN22-Gen", ROOT / "data" / "eval" / "IN22-Gen" / "train-00000-of-00001.parquet"),
        ]:
            if not path.exists():
                continue
            if name in results:
                continue
            df = pd.read_parquet(path)
            src_col = next(
                (c for c in ("sentence_eng_Latn", "eng_Latn", "source", "english") if c in df.columns),
                None,
            )
            ref_col = next(
                (c for c in ("sentence_kas_Arab", "kas_Arab", "target", "kashmiri") if c in df.columns),
                None,
            )
            if src_col is None or ref_col is None:
                print(f"[{args.run_id}] skip {name}: columns={list(df.columns)[:8]}...")
                continue
            srcs = df[src_col].astype(str).tolist()
            refs = df[ref_col].astype(str).tolist()
            hyps: list[str] = []
            for i in tqdm(range(0, len(srcs), args.batch_size), desc=f"eval_{name}"):
                hyps.extend(
                    translate_batch(
                        tokenizer,
                        model,
                        srcs[i : i + args.batch_size],
                        device,
                        args.max_length,
                        args.num_beams,
                        args.length_penalty,
                    )
                )
            scores = evaluate_pairs(hyps, refs, tokenize="13a")
            scores_none = evaluate_pairs(hyps, refs, tokenize="none")
            scores["bleu_none"] = scores_none["bleu"]
            scores["geo"] = geo_mean(scores["bleu"], scores["chrf"])
            results[name] = scores
            print(
                f"[{args.run_id}] {name}: BLEU={scores['bleu']:.2f} "
                f"BLEU_none={scores['bleu_none']:.2f} chrF={scores['chrf']:.2f} geo={scores['geo']:.2f}"
            )
            pd.DataFrame({"source": srcs, "ref": refs, "hyp": hyps}).to_csv(
                run_dir / f"preds_{name.replace('-', '_')}.csv", index=False, encoding="utf-8"
            )

    if not args.skip_submit:
        candidates = [
            ROOT / "data" / "kaggle" / "englishdev.csv",
            ROOT / "data" / "raw" / "englishdev.csv",
            ROOT / "englishdev.csv",
        ]
        test_path = next((p for p in candidates if p.exists()), None)
        if test_path is None:
            raise FileNotFoundError("englishdev.csv not found under data/kaggle, data/raw, or repo root")
        test = pd.read_csv(test_path)
        col = "english_text" if "english_text" in test.columns else test.columns[1]
        id_col = "ID" if "ID" in test.columns else test.columns[0]
        texts = test[col].astype(str).tolist()
        hyps = []
        for i in tqdm(range(0, len(texts), args.batch_size), desc="test"):
            hyps.extend(
                translate_batch(
                    tokenizer, model, texts[i : i + args.batch_size], device, args.max_length, args.num_beams, args.length_penalty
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
