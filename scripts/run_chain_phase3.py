"""Overnight phase3 — waits for phase2, then keeps GPU hot until morning.

Order:
1. Wait for PHASE2.log 'KILL CHAIN COMPLETE' OR phase2 process gone + R015 sweep.json
2. Apply best sweep decode → submission_R015b_best_decode.csv
3. Ensemble R011 short + best R015b
4. R017: R013 adapter → short_gold domain refine (low LR, 3 ep) — chase 13–14
5. Predict R017 + ensemble with R011
6. R005c: fixed IT2 on short_gold max batch (if not already done by phase2)
7. Done marker for morning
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
PHASE2_LOG = ROOT / "runs" / "PHASE2.log"
DONE = ROOT / "runs" / "PHASE3_DONE"
MODEL = "facebook/nllb-200-distilled-600M"
ENV_EXTRA = {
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
        print(f"[phase3] STOP — skip {label}", flush=True)
        return 0
    log = ROOT / "runs" / f"{label}.log"
    print(f"\n[phase3] START {label}\n  {' '.join(cmd)}\n", flush=True)
    t0 = time.time()
    env = os.environ.copy()
    env.update(ENV_EXTRA)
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
    print(f"[phase3] END {label} code={code} elapsed={time.time()-t0:.0f}s", flush=True)
    return code


def phase2_done() -> bool:
    if (ROOT / "runs" / "PHASE2_DONE").exists():
        return True
    if PHASE2_LOG.exists():
        try:
            text = PHASE2_LOG.read_text(encoding="utf-8", errors="replace")
            if "KILL CHAIN COMPLETE" in text:
                return True
        except Exception:
            pass
    return False


def wait_phase2() -> None:
    print("[phase3] Waiting for phase2 to finish...", flush=True)
    while not phase2_done():
        if STOP.exists():
            return
        time.sleep(45)
    print("[phase3] Phase2 finished — taking over GPU", flush=True)
    time.sleep(15)


def main() -> int:
    wait_phase2()
    if STOP.exists():
        return 0

    r013 = ROOT / "models" / "nllb_lora_short2gold" / "final"
    short_csv = ROOT / "submissions" / "submission_R011_nllb_short.csv"

    # Best decode from sweep
    if r013.exists():
        run(
            "R015b_best_decode",
            [
                str(PY), "-u", "scripts/run_apply_best_sweep.py",
                "--adapter", str(r013),
                "--run-id", "R015b_best_decode",
            ],
        )
        best_csv = ROOT / "submissions" / "submission_R015b_best_decode.csv"
        if short_csv.exists() and best_csv.exists():
            run(
                "R016b_ensemble",
                [
                    str(PY), "-u", "scripts/run_ensemble_csv.py",
                    "--short-csv", str(short_csv),
                    "--gold-csv", str(best_csv),
                    "--run-id", "R016b_ensemble",
                    "--max-short-words", "10",
                ],
            )

    # Domain refine: R013 → short_gold again (test-like)
    r017_out = ROOT / "models" / "nllb_lora_r017_short_refine"
    code = run(
        "R017_short_refine_train",
        [
            str(PY), "-u", "scripts/run_train_nllb.py",
            "--run-id", "R017_short_refine",
            "--model", MODEL,
            "--adapter-path", str(r013),
            "--data", str(ROOT / "data" / "processed" / "hf" / "en_ks_short_gold"),
            "--output", str(r017_out),
            "--epochs", "3",
            "--batch-size", "28",
            "--grad-accum", "2",
            "--lr", "3e-5",
            "--lora-r", "64",
            "--lora-alpha", "128",
            "--no-grad-checkpoint",
            "--max-source-length", "96",
            "--max-target-length", "96",
        ],
    )
    r017_final = r017_out / "final"
    if code == 0 and r017_final.exists():
        run(
            "R017_short_refine_predict",
            [
                str(PY), "-u", "scripts/run_predict_nllb.py",
                "--run-id", "R017_short_refine",
                "--model", MODEL,
                "--adapter", str(r017_final),
                "--batch-size", "24",
                "--num-beams", "8",
                "--max-length", "64",
                "--length-penalty", "0.9",
            ],
        )
        r017_csv = ROOT / "submissions" / "submission_R017_short_refine.csv"
        if short_csv.exists() and r017_csv.exists():
            run(
                "R018_ensemble",
                [
                    str(PY), "-u", "scripts/run_ensemble_csv.py",
                    "--short-csv", str(short_csv),
                    "--gold-csv", str(r017_csv),
                    "--run-id", "R018_ensemble",
                    "--max-short-words", "10",
                ],
            )

    # IT2 short if phase2 didn't finish it
    it2_final = ROOT / "models" / "lora_fixed_short" / "final"
    if not it2_final.exists() and not STOP.exists():
        run(
            "R005c_it2_short",
            [
                str(PY), "-u", "scripts/run_train.py",
                "--run-id", "R005c",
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

    DONE.write_text(
        "phase3 complete\n"
        "Submit priority when back:\n"
        "1) submission_R017_short_refine.csv\n"
        "2) submission_R018_ensemble.csv\n"
        "3) submission_R015b_best_decode.csv\n"
        "4) submission_R013_short2gold.csv\n",
        encoding="utf-8",
    )
    print("[phase3] OVERNIGHT COMPLETE — see runs/PHASE3_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
