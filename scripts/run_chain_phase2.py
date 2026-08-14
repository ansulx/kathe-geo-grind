"""Phase 2 kill chain — staged FT, sweeps, ensemble, max IT2. GPU stays hot."""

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
MODEL = "facebook/nllb-200-distilled-600M"
ENV = {
    "PYTHONPATH": str(ROOT),
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "PYTHONUNBUFFERED": "1",
    "PYTHONIOENCODING": "utf-8",
    "USE_TF": "0",
    "USE_TORCH": "1",
    "TF_CPP_MIN_LOG_LEVEL": "3",
}


def run(label: str, cmd: list[str]) -> int:
    if STOP.exists():
        print(f"[phase2] STOP_CHAIN — skip {label}", flush=True)
        return 0
    log = ROOT / "runs" / f"{label}.log"
    print(f"\n[phase2] START {label}\n  {' '.join(cmd)}\n", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env.update(ENV)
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
        assert p.stdout
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
            f.flush()
        code = p.wait()
    print(f"[phase2] END {label} code={code} elapsed={time.time()-t0:.0f}s", flush=True)
    return code


def predict(run_id: str, adapter: Path, beams: int, max_len: int, lp: float = 1.0) -> int:
    return run(
        f"{run_id}_predict",
        [
            str(PY), "-u", "scripts/run_predict_nllb.py",
            "--run-id", run_id,
            "--model", MODEL,
            "--adapter", str(adapter),
            "--batch-size", "24",
            "--num-beams", str(beams),
            "--max-length", str(max_len),
            "--length-penalty", str(lp),
        ],
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-wait", action="store_true", help="Assume R012 gold final exists")
    args = ap.parse_args()

    gold_final = ROOT / "models" / "nllb_lora_gold" / "final"
    if not args.skip_wait:
        print("[phase2] Waiting for R012 gold checkpoint...", flush=True)
        while not gold_final.exists():
            if STOP.exists():
                return 0
            time.sleep(60)
        time.sleep(30)  # let phase1 predict finish if running

    short_final = ROOT / "models" / "nllb_lora_short" / "final"
    short_csv = ROOT / "submissions" / "submission_R011_nllb_short.csv"

    # Re-decode R012 with Kaggle-tuned settings (short test sentences)
    if gold_final.exists():
        predict("R012b_gold_kaggle", gold_final, beams=8, max_len=64, lp=0.9)

    # Stage-2: short → gold (best path to 14+)
    code = run(
        "R013_short2gold_train",
        [
            str(PY), "-u", "scripts/run_train_nllb.py",
            "--run-id", "R013_short2gold",
            "--model", MODEL,
            "--adapter-path", str(short_final),
            "--data", str(ROOT / "data" / "processed" / "hf" / "en_ks_gold"),
            "--output", str(ROOT / "models" / "nllb_lora_short2gold"),
            "--epochs", "2",
            "--batch-size", "28",
            "--grad-accum", "2",
            "--lr", "4e-5",
            "--lora-r", "64",
            "--lora-alpha", "128",
            "--no-grad-checkpoint",
            "--max-source-length", "96",
            "--max-target-length", "96",
        ],
    )
    r013 = ROOT / "models" / "nllb_lora_short2gold" / "final"
    if code == 0 and r013.exists():
        predict("R013_short2gold", r013, beams=8, max_len=64, lp=0.9)
        run(
            "R015_sweep",
            [
                str(PY), "-u", "scripts/run_sweep_nllb.py",
                "--adapter", str(r013),
                "--run-id", "R015_sweep",
                "--beams", "6,8,10",
                "--max-lengths", "48,64,72",
                "--length-penalties", "0.7,0.9,1.0",
            ],
        )

    # Ensemble short + best gold decode
    gold_csv = ROOT / "submissions" / "submission_R012b_gold_kaggle.csv"
    if not gold_csv.exists():
        gold_csv = ROOT / "submissions" / "submission_R012_nllb_gold.csv"
    if short_csv.exists() and gold_csv.exists():
        run(
            "R016_ensemble",
            [
                str(PY), "-u", "scripts/run_ensemble_csv.py",
                "--short-csv", str(short_csv),
                "--gold-csv", str(gold_csv),
                "--run-id", "R016_ensemble",
            ],
        )

    # Max-GPU fixed IndicTrans2 overnight
    run(
        "R005b_it2_fixed",
        [
            str(PY), "-u", "scripts/run_train.py",
            "--run-id", "R005b",
            "--data", str(ROOT / "data" / "processed" / "hf" / "en_ks_short_gold"),
            "--output", str(ROOT / "models" / "lora_fixed_short"),
            "--epochs", "3",
            "--batch-size", "16",
            "--grad-accum", "4",
            "--lr", "2e-4",
            "--max-source-length", "96",
            "--max-target-length", "96",
        ],
    )

    print("[phase2] KILL CHAIN COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
