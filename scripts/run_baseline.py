"""Zero-shot baseline + IN22 evaluation + Kaggle submission generation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
import sys

sys.path.insert(0, str(ROOT))

from kathe.metrics import evaluate_predictions
from kathe.translator import EnIndicTranslator, GenerationConfig

RUNS = ROOT / "runs"
SUBMISSIONS = ROOT / "submissions"


def load_in22(name: str) -> tuple[list[str], list[str]]:
    df = pd.read_parquet(ROOT / "data" / "eval" / name / "test.parquet")
    return df["eng_Latn"].astype(str).tolist(), df["kas_Arab"].astype(str).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ai4bharat/indictrans2-en-indic-1B")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter path")
    parser.add_argument("--run-id", default="R000")
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-kaggle", action="store_true")
    args = parser.parse_args()

    gen_cfg = GenerationConfig(
        max_length=args.max_length,
        num_beams=args.num_beams,
        batch_size=args.batch_size,
    )

    run_dir = RUNS / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model}" + (f" + adapter {args.adapter}" if args.adapter else "") + " on GPU...")
    translator = EnIndicTranslator(model_name=args.model, adapter_path=args.adapter)

    results: dict = {
        "run_id": args.run_id,
        "model": args.model,
        "adapter": args.adapter,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "generation": gen_cfg.__dict__,
        "benchmarks": {},
    }

    for bench in ("IN22-Gen", "IN22-Conv"):
        print(f"Evaluating {bench}...")
        sources, refs = load_in22(bench)
        hyps = translator.translate(sources, config=gen_cfg)
        metrics = evaluate_predictions(hyps, refs)
        results["benchmarks"][bench] = metrics
        pd.DataFrame({"source": sources, "reference": refs, "hypothesis": hyps}).to_csv(
            run_dir / f"{bench.replace('-', '_').lower()}_predictions.csv",
            index=False,
            encoding="utf-8",
        )
        print(f"  {bench}: BLEU={metrics['bleu']:.2f} chrF++={metrics['chrfpp']:.2f} geo={metrics['geo_mean']:.2f}")

    if not args.skip_kaggle:
        print("Translating Kaggle test set...")
        test_df = pd.read_csv(ROOT / "data" / "kaggle" / "englishdev.csv")
        col = "sentence" if "sentence" in test_df.columns else (
            "english_text" if "english_text" in test_df.columns else test_df.columns[1]
        )
        hyps = translator.translate(test_df[col].astype(str).tolist(), config=gen_cfg)
        sub = pd.DataFrame({"ID": test_df["ID"], "kashmiri_text": hyps})
        sub_path = SUBMISSIONS / f"submission_{args.run_id}.csv"
        sub.to_csv(sub_path, index=False, encoding="utf-8")
        results["kaggle_submission"] = str(sub_path)
        print(f"  Wrote {sub_path}")

    out_json = run_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Results saved to {out_json}")


if __name__ == "__main__":
    main()
