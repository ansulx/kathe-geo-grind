"""Overnight chain: R022 NLLB-1.3B (fixed) → predict → Gemma QLoRA → predict.

Stop early: create runs/STOP_CHAIN
Resume: skips steps whose model final/ or submission already exist.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = Path(r"C:\kathe-venv\Scripts\python.exe")
STOP = ROOT / "runs" / "STOP_CHAIN"
DONE = ROOT / "runs" / "POST_KILL_CHAIN_DONE"
LOG = ROOT / "runs" / "POST_KILL_CHAIN.log"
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


def run(label: str, cmd: list[str], *, skip_if: Path | None = None) -> int:
    if STOP.exists():
        print(f"[post] STOP_CHAIN — skip {label}", flush=True)
        return 0
    if skip_if is not None and skip_if.exists():
        print(f"[post] SKIP {label} (exists: {skip_if})", flush=True)
        return 0
    print(f"\n{'='*60}\n[post] START {label}\n  {' '.join(cmd)}\n{'='*60}\n", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env.update(ENV)
    per_run = ROOT / "runs" / f"{label}.log"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"\n[post] START {label}\n")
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
        with per_run.open("w", encoding="utf-8") as rf:
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
                rf.write(line)
                f.flush()
        code = p.wait()
    elapsed = time.time() - t0
    msg = f"[post] END {label} code={code} elapsed={elapsed:.0f}s\n"
    print(msg, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(msg)
    return code


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if DONE.exists():
        DONE.unlink()

    ultra = ROOT / "data" / "processed" / "hf" / "en_ks_ultrashort"
    short_gold = ROOT / "data" / "processed" / "hf" / "en_ks_short_gold"
    r022 = ROOT / "models" / "nllb13_lora_ultrashort"
    r022_final = r022 / "final"
    r030 = ROOT / "models" / "gemma_qlora_ultrashort"
    r030_final = r030 / "final"
    sub_r022 = ROOT / "submissions" / "submission_R022_nllb13_ultrashort.csv"
    sub_r030 = ROOT / "submissions" / "submission_R030_gemma.csv"

    code = run(
        "R022_nllb13_ultrashort_train",
        [
            str(PY), "-u", "scripts/run_train_nllb.py",
            "--run-id", "R022_nllb13_ultrashort",
            "--model", "facebook/nllb-200-1.3B",
            "--data", str(ultra),
            "--output", str(r022),
            "--epochs", "2",
            "--batch-size", "6",
            "--grad-accum", "6",
            "--lr", "8e-5",
            "--lora-r", "32",
            "--lora-alpha", "64",
            "--no-grad-checkpoint",
            "--max-source-length", "64",
            "--max-target-length", "64",
        ],
        skip_if=r022_final,
    )
    if not STOP.exists() and (code == 0 or r022_final.exists()):
        run(
            "R022_nllb13_ultrashort_predict",
            [
                str(PY), "-u", "scripts/run_predict_nllb.py",
                "--run-id", "R022_nllb13_ultrashort",
                "--model", "facebook/nllb-200-1.3B",
                "--adapter", str(r022_final),
                "--batch-size", "12",
                "--num-beams", "6",
                "--max-length", "64",
                "--length-penalty", "1.0",
            ],
            skip_if=sub_r022,
        )

    if not STOP.exists():
        run(
            "R030_gemma_qlora_train",
            [
                str(PY), "-u", "scripts/run_train_gemma_qlora.py",
                "--run-id", "R030_gemma",
                "--data", str(short_gold),
                "--output", str(r030),
                "--epochs", "1",
                "--batch-size", "2",
                "--grad-accum", "16",
                "--max-train-samples", "80000",
            ],
            skip_if=r030_final,
        )

    if not STOP.exists() and r030_final.exists():
        run(
            "R030_gemma_predict",
            [
                str(PY), "-u", "scripts/run_predict_gemma.py",
                "--run-id", "R030_gemma",
                "--adapter", str(r030_final),
                "--batch-size", "4",
                "--num-beams", "4",
                "--max-new-tokens", "96",
            ],
            skip_if=sub_r030,
        )

    print("[post] CHAIN COMPLETE", flush=True)
    DONE.write_text(f"completed {time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
