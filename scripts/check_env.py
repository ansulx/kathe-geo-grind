"""Verify KATHE environment before baseline / training."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = "ai4bharat/indictrans2-en-indic-1B"


def ok(msg: str) -> None:
    print(f"  OK  {msg}")


def fail(msg: str) -> None:
    print(f"  FAIL  {msg}")


def main() -> int:
    print("KATHE environment check\n")
    errors = 0

    # Python
    ver = sys.version_info
    if ver.major == 3 and ver.minor == 11:
        ok(f"Python {ver.major}.{ver.minor}.{ver.micro}")
    else:
        fail(f"Python {ver.major}.{ver.minor} — use 3.11 venv (3.14 breaks torch)")
        errors += 1

    # sentencepiece (Windows: 0.2.x segfaults)
    try:
        import sentencepiece as spm

        if spm.__version__.startswith("0.2"):
            fail(f"sentencepiece {spm.__version__} crashes on Windows — pip install sentencepiece==0.1.99")
            errors += 1
        else:
            ok(f"sentencepiece {spm.__version__}")
    except Exception as exc:
        fail(f"sentencepiece: {exc}")
        errors += 1

    # torch + GPU
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
            ok(f"CUDA — {name} ({vram_gb:.1f} GB)")
        else:
            fail("CUDA not available")
            errors += 1
    except Exception as exc:
        fail(f"torch: {exc}")
        errors += 1

    # transformers tokenizer smoke test
    try:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained("t5-small")
        ok("transformers AutoTokenizer")
    except Exception as exc:
        fail(f"transformers tokenizer: {exc}")
        errors += 1

    # IndicProcessor fallback
    try:
        from kathe.indic_processor import IndicProcessor

        ip = IndicProcessor(inference=True)
        out = ip.preprocess_batch(["test"], src_lang="eng_Latn", tgt_lang="kas_Arab")
        assert out[0].startswith("eng_Latn kas_Arab")
        ok("IndicProcessor (fallback)")
    except Exception as exc:
        fail(f"IndicProcessor: {exc}")
        errors += 1

    # Processed data
    hf_path = ROOT / "data" / "processed" / "hf" / "en_ks"
    if hf_path.exists():
        ok(f"preprocessed HF dataset ({hf_path.name})")
    else:
        fail(f"missing {hf_path} — run scripts/run_preprocess.py")
        errors += 1

    # HuggingFace auth + gated model file access
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        user = api.whoami()["name"]
        ok(f"HuggingFace logged in as {user}")
        try:
            hf_hub_download(MODEL, "config.json", local_dir_use_symlinks=False)
            ok(f"gated model access — {MODEL}")
        except Exception:
            fail(
                f"no file access to {MODEL} — open https://huggingface.co/{MODEL} "
                f"while logged in as {user}, click 'Agree and access repository', then re-run"
            )
            errors += 1
    except Exception as exc:
        fail(f"HuggingFace auth: {exc}")
        errors += 1

    print()
    if errors:
        print(f"{errors} issue(s) — fix before running baseline/training.")
        return 1
    print("All checks passed. Run: python scripts/run_baseline.py --run-id R000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
