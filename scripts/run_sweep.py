"""Beam / length / length-penalty sweep on IN22-Conv using best adapter."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kathe.metrics import evaluate_predictions
from kathe.translator import EnIndicTranslator, GenerationConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", default="models/lora_stage2/final")
    parser.add_argument("--run-id", default="R003_sweep")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--beams",
        default="3,4,5,6",
        help="Comma-separated beam sizes",
    )
    parser.add_argument("--max-lengths", default="64,96,128")
    parser.add_argument("--length-penalties", default="0.8,1.0,1.2")
    parser.add_argument("--bench", default="IN22-Conv", choices=["IN22-Conv", "IN22-Gen", "both"])
    args = parser.parse_args()

    run_dir = ROOT / "runs" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    benches = ["IN22-Conv", "IN22-Gen"] if args.bench == "both" else [args.bench]
    datasets = {}
    for b in benches:
        df = pd.read_parquet(ROOT / "data" / "eval" / b / "test.parquet")
        datasets[b] = (
            df["eng_Latn"].astype(str).tolist(),
            df["kas_Arab"].astype(str).tolist(),
        )

    print(f"Loading adapter {args.adapter}...")
    translator = EnIndicTranslator(adapter_path=args.adapter)

    beams = [int(x) for x in args.beams.split(",") if x.strip()]
    max_lens = [int(x) for x in args.max_lengths.split(",") if x.strip()]
    lps = [float(x) for x in args.length_penalties.split(",") if x.strip()]

    results = []
    best = None
    for beam, max_len, lp in itertools.product(beams, max_lens, lps):
        cfg = GenerationConfig(
            max_length=max_len,
            num_beams=beam,
            length_penalty=lp,
            batch_size=args.batch_size,
        )
        row = {
            "num_beams": beam,
            "max_length": max_len,
            "length_penalty": lp,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        print(f"\n=== beams={beam} max_len={max_len} lp={lp} ===")
        for b, (sources, refs) in datasets.items():
            hyps = translator.translate(sources, config=cfg)
            metrics = evaluate_predictions(hyps, refs)
            row[f"{b}_bleu"] = metrics["bleu"]
            row[f"{b}_chrfpp"] = metrics["chrfpp"]
            row[f"{b}_geo"] = metrics["geo_mean"]
            print(
                f"  {b}: BLEU={metrics['bleu']:.2f} chrF++={metrics['chrfpp']:.2f} "
                f"geo={metrics['geo_mean']:.2f}"
            )
            # save best Conv predictions for inspection
            if b == "IN22-Conv" and (best is None or metrics["geo_mean"] > best["geo"]):
                best = {"geo": metrics["geo_mean"], "cfg": cfg.__dict__.copy()}
                pd.DataFrame(
                    {"source": sources, "reference": refs, "hypothesis": hyps}
                ).to_csv(run_dir / "best_conv_predictions.csv", index=False, encoding="utf-8")
        results.append(row)
        # incremental save
        pd.DataFrame(results).to_csv(run_dir / "sweep_results.csv", index=False)
        (run_dir / "sweep_results.json").write_text(
            json.dumps({"best": best, "rows": results}, indent=2), encoding="utf-8"
        )

    print("\n=== BEST (by IN22-Conv geo) ===")
    print(json.dumps(best, indent=2))
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
