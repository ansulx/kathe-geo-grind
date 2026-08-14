"""Continuous max-GPU job chain for KATHE climb toward 14–20 geo.

Research basis:
- Pack at ~8–9 is poisoned Indic preprocess / weak IT2 LoRA.
- TeamHD ~20 needs ~BLEU 12–15 × chrF 27–35 → NLLB En→Kas FT historically jumps into this band.
- Test set is short (~7 words) → short_gold domain adaptation first.
- A4000 16GB: push batch to fill VRAM; chain jobs with no idle gaps.

Stop early: create file runs/STOP_CHAIN
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = Path(r"C:\kathe-venv\Scripts\python.exe")
STOP = ROOT / "runs" / "STOP_CHAIN"


def run(label: str, cmd: list[str]) -> int:
    if STOP.exists():
        print(f"[chain] STOP_CHAIN present — skipping {label}", flush=True)
        return 0
    log = ROOT / "runs" / f"{label}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}\n[chain] START {label}\n  {' '.join(cmd)}\n  log={log}\n{'='*60}\n", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(ROOT),
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "USE_TF": "0",
            "USE_TORCH": "1",
            "TF_CPP_MIN_LOG_LEVEL": "3",
        }
    )
    with log.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert p.stdout is not None
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
        code = p.wait()
    print(f"[chain] END {label} code={code} elapsed={time.time()-t0:.0f}s", flush=True)
    return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-step", type=int, default=1, help="1=zeroshot 2=short 3=gold 4=it2")
    ap.add_argument("--nllb-model", default="facebook/nllb-200-distilled-600M")
    args = ap.parse_args()

    short_data = ROOT / "data" / "processed" / "hf" / "en_ks_short_gold"
    gold_data = ROOT / "data" / "processed" / "hf" / "en_ks_gold"
    if not short_data.exists():
        print(f"[chain] WARN short_gold missing, using gold for short stage")
        short_data = gold_data

    if args.from_step <= 1:
        run(
            "R010_nllb_zeroshot",
            [
                str(PY), "-u", "scripts/run_predict_nllb.py",
                "--run-id", "R010_nllb_zeroshot",
                "--model", args.nllb_model,
                "--base-only",
                "--batch-size", "24",
                "--num-beams", "5",
                "--max-length", "96",
            ],
        )

    if args.from_step <= 2 and short_data.exists():
        code = run(
            "R011_nllb_short_train",
            [
                str(PY), "-u", "scripts/run_train_nllb.py",
                "--run-id", "R011_nllb_short",
                "--model", args.nllb_model,
                "--data", str(short_data),
                "--output", str(ROOT / "models" / "nllb_lora_short"),
                "--epochs", "4",
                "--batch-size", "28",
                "--grad-accum", "2",
                "--lr", "1e-4",
                "--lora-r", "64",
                "--lora-alpha", "128",
                "--no-grad-checkpoint",
                "--max-source-length", "96",
                "--max-target-length", "96",
            ],
        )
        if code == 0:
            run(
                "R011_nllb_short_predict",
                [
                    str(PY), "-u", "scripts/run_predict_nllb.py",
                    "--run-id", "R011_nllb_short",
                    "--model", args.nllb_model,
                    "--adapter", str(ROOT / "models" / "nllb_lora_short" / "final"),
                    "--batch-size", "24",
                    "--num-beams", "6",
                    "--max-length", "64",
                ],
            )

    if args.from_step <= 3 and gold_data.exists():
        code = run(
            "R012_nllb_gold_train",
            [
                str(PY), "-u", "scripts/run_train_nllb.py",
                "--run-id", "R012_nllb_gold",
                "--model", args.nllb_model,
                "--data", str(gold_data),
                "--output", str(ROOT / "models" / "nllb_lora_gold"),
                "--epochs", "3",
                "--batch-size", "24",
                "--grad-accum", "2",
                "--lr", "8e-5",
                "--lora-r", "64",
                "--lora-alpha", "128",
                "--no-grad-checkpoint",
                "--max-source-length", "128",
                "--max-target-length", "128",
            ],
        )
        if code == 0:
            run(
                "R012_nllb_gold_predict",
                [
                    str(PY), "-u", "scripts/run_predict_nllb.py",
                    "--run-id", "R012_nllb_gold",
                    "--model", args.nllb_model,
                    "--adapter", str(ROOT / "models" / "nllb_lora_gold" / "final"),
                    "--batch-size", "20",
                    "--num-beams", "6",
                    "--max-length", "96",
                ],
            )

    if args.from_step <= 4:
        run(
            "R005b_it2_fixed",
            [
                str(PY), "-u", "scripts/run_train.py",
                "--run-id", "R005b",
                "--data", str(ROOT / "data" / "processed" / "hf" / "en_ks"),
                "--output", str(ROOT / "models" / "lora_fixed_prep"),
                "--epochs", "2",
                "--batch-size", "12",
                "--grad-accum", "4",
                "--lr", "2e-4",
            ],
        )

    print("[chain] ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
