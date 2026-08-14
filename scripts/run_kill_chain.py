"""Aggressive kill chain for #1 chase — short-domain supremacy + IT2 + best decode.

Order (no idle GPU):
1. R015b best-decode CSV from R013 + sweep
2. R017 R013→short_gold refine (3 ep)
3. R017 predict (beams=6,len=72 from sweep)
4. R020 NLLB fresh LoRA on ultrashort (≤8w, 4×≤7)
5. R020 predict
6. R021 IT2 fixed-short predict (already trained)
7. R022 NLLB-1.3B LoRA ultrashort if VRAM OK else skip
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
MODEL600 = "facebook/nllb-200-distilled-600M"
MODEL13 = "facebook/nllb-200-1.3B"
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
        print(f"[kill] STOP — skip {label}", flush=True)
        return 0
    log = ROOT / "runs" / f"{label}.log"
    print(f"\n{'='*60}\n[kill] START {label}\n  {' '.join(cmd)}\n{'='*60}\n", flush=True)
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
    print(f"[kill] END {label} code={code} elapsed={time.time()-t0:.0f}s", flush=True)
    return code


def main() -> int:
    r013 = ROOT / "models" / "nllb_lora_short2gold" / "final"
    short_gold = ROOT / "data" / "processed" / "hf" / "en_ks_short_gold"
    ultra = ROOT / "data" / "processed" / "hf" / "en_ks_ultrashort"

    # 0 build ultrashort
    if not ultra.exists():
        run("build_ultrashort", [str(PY), "-u", "scripts/build_ultrashort.py"])

    # 1 best decode R013
    if r013.exists():
        run(
            "R015b_best_decode",
            [
                str(PY), "-u", "scripts/run_apply_best_sweep.py",
                "--adapter", str(r013),
                "--run-id", "R015b_best_decode",
            ],
        )

    # 2-3 R017 refine short
    r017 = ROOT / "models" / "nllb_lora_r017_short_refine"
    code = run(
        "R017_short_refine_train",
        [
            str(PY), "-u", "scripts/run_train_nllb.py",
            "--run-id", "R017_short_refine",
            "--model", MODEL600,
            "--adapter-path", str(r013),
            "--data", str(short_gold),
            "--output", str(r017),
            "--epochs", "4",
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
    if code == 0 and (r017 / "final").exists():
        run(
            "R017_short_refine_predict",
            [
                str(PY), "-u", "scripts/run_predict_nllb.py",
                "--run-id", "R017_short_refine",
                "--model", MODEL600,
                "--adapter", str(r017 / "final"),
                "--batch-size", "24",
                "--num-beams", "6",
                "--max-length", "72",
                "--length-penalty", "1.0",
            ],
        )

    # 4-5 ultrashort fresh LoRA
    r020 = ROOT / "models" / "nllb_lora_ultrashort"
    code = run(
        "R020_ultrashort_train",
        [
            str(PY), "-u", "scripts/run_train_nllb.py",
            "--run-id", "R020_ultrashort",
            "--model", MODEL600,
            "--data", str(ultra),
            "--output", str(r020),
            "--epochs", "3",
            "--batch-size", "32",
            "--grad-accum", "2",
            "--lr", "1e-4",
            "--lora-r", "64",
            "--lora-alpha", "128",
            "--no-grad-checkpoint",
            "--max-source-length", "64",
            "--max-target-length", "64",
        ],
    )
    if code == 0 and (r020 / "final").exists():
        run(
            "R020_ultrashort_predict",
            [
                str(PY), "-u", "scripts/run_predict_nllb.py",
                "--run-id", "R020_ultrashort",
                "--model", MODEL600,
                "--adapter", str(r020 / "final"),
                "--batch-size", "32",
                "--num-beams", "6",
                "--max-length", "64",
                "--length-penalty", "1.0",
            ],
        )

    # 6 IT2 short predict (adapter already trained overnight)
    it2 = ROOT / "models" / "lora_fixed_short" / "final"
    if it2.exists():
        run(
            "R021_it2_short_predict",
            [
                str(PY), "-u", "scripts/run_baseline.py",
                "--adapter", str(it2),
                "--run-id", "R021_it2_short",
                "--batch-size", "12",
                "--num-beams", "6",
                "--max-length", "64",
            ],
        )

    # 7 NLLB 1.3B LoRA on ultrashort (grad checkpoint, smaller batch)
    r022 = ROOT / "models" / "nllb13_lora_ultrashort"
    code = run(
        "R022_nllb13_ultrashort_train",
        [
            str(PY), "-u", "scripts/run_train_nllb.py",
            "--run-id", "R022_nllb13_ultrashort",
            "--model", MODEL13,
            "--data", str(ultra),
            "--output", str(r022),
            "--epochs", "2",
            "--batch-size", "8",
            "--grad-accum", "4",
            "--lr", "8e-5",
            "--lora-r", "32",
            "--lora-alpha", "64",
            "--no-grad-checkpoint",  # grad checkpoint breaks LoRA backward
            "--max-source-length", "64",
            "--max-target-length", "64",
        ],
    )
    if code == 0 and (r022 / "final").exists():
        run(
            "R022_nllb13_ultrashort_predict",
            [
                str(PY), "-u", "scripts/run_predict_nllb.py",
                "--run-id", "R022_nllb13_ultrashort",
                "--model", MODEL13,
                "--adapter", str(r022 / "final"),
                "--batch-size", "12",
                "--num-beams", "6",
                "--max-length", "64",
                "--length-penalty", "1.0",
            ],
        )

    print("[kill] CHAIN COMPLETE — submit best of R017/R020/R022 after local check", flush=True)
    (ROOT / "runs" / "KILL_CHAIN_DONE").write_text("done\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
