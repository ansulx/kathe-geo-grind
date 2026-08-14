"""Build ultra-short En→Kas HF dataset matching Kaggle test (~7 words)."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import DatasetDict, concatenate_datasets, load_from_disk

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data" / "processed" / "hf" / "en_ks")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "hf" / "en_ks_ultrashort")
    ap.add_argument("--max-words", type=int, default=8)
    ap.add_argument("--focus-max", type=int, default=7, help="Extra oversample threshold")
    ap.add_argument("--focus-mult", type=int, default=4)
    args = ap.parse_args()

    ds = load_from_disk(str(args.src))

    def keep(ex):
        n = ex.get("source_len")
        if n is None:
            n = len(str(ex["source"]).split())
        return int(n) <= args.max_words

    train = ds["train"].filter(keep, num_proc=1, desc="filter_ultra")
    val = ds["validation"].filter(keep, num_proc=1, desc="filter_ultra_val")

    focus = train.filter(
        lambda ex: int(ex.get("source_len") or len(str(ex["source"]).split())) <= args.focus_max,
        desc="focus_le7",
    )
    parts = [train] + [focus] * max(0, args.focus_mult - 1)
    train2 = concatenate_datasets(parts).shuffle(seed=42)

    out = DatasetDict({"train": train2, "validation": val})
    args.out.mkdir(parents=True, exist_ok=True)
    out.save_to_disk(str(args.out))
    print(
        f"Saved {args.out}: train={len(train2)} val={len(val)} "
        f"(base_le{args.max_words}={len(train)}, focus_le{args.focus_max}x{args.focus_mult}={len(focus)})"
    )


if __name__ == "__main__":
    main()
