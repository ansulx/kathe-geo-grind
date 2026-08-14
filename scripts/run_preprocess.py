"""Research-grade preprocessing: HF datasets, length buckets, short-sentence oversampling."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "data" / "reports"

# Presets for stage 1 (full) vs stage 2 (human gold only)
PRESETS = {
    "full": {
        "train_path": PROCESSED / "train_en_ks_merged.parquet",
        "hf_name": "en_ks",
        "stats_name": "preprocess_stats.json",
    },
    "gold": {
        "train_path": PROCESSED / "train_gold_only.parquet",
        "hf_name": "en_ks_gold",
        "stats_name": "preprocess_gold_stats.json",
    },
}


def word_len(text: str) -> int:
    return len(str(text).split())


def build_training_dataset(
    train_path: Path,
    val_frac: float = 0.02,
    short_word_max: int = 12,
    short_oversample: int = 3,
    seed: int = 42,
) -> tuple[Dataset, Dataset, dict]:
    df = pd.read_parquet(train_path)
    df = df.rename(columns={"en": "source", "ks": "target"})
    df["source_len"] = df["source"].map(word_len)
    df["target_len"] = df["target"].map(word_len)
    df["is_short"] = df["source_len"] <= short_word_max

    raw_rows = len(df)
    short_rows = int(df["is_short"].sum())

    # Oversample short sentences — Kaggle test mean is 7.3 words
    short_df = df[df["is_short"]]
    if len(short_df) > 0 and short_oversample > 1:
        extra = pd.concat([short_df] * (short_oversample - 1), ignore_index=True)
        df = pd.concat([df, extra], ignore_index=True).sample(frac=1.0, random_state=seed)

    train_parts, val_parts = [], []
    for source_subset, group in df.groupby("source_subset"):
        group = group.sample(frac=1.0, random_state=seed)
        n_val = max(1, int(len(group) * val_frac)) if len(group) > 50 else 0
        if n_val:
            val_parts.append(group.iloc[:n_val])
            train_parts.append(group.iloc[n_val:])
        else:
            train_parts.append(group)

    train_df = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=seed)
    val_df = (
        pd.concat(val_parts, ignore_index=True)
        if val_parts
        else pd.DataFrame(columns=df.columns)
    )

    train_ds = Dataset.from_pandas(
        train_df[["source", "target", "source_subset", "source_len"]],
        preserve_index=False,
    )
    if len(val_df):
        val_ds = Dataset.from_pandas(
            val_df[["source", "target", "source_subset", "source_len"]],
            preserve_index=False,
        )
    else:
        val_ds = Dataset.from_dict(
            {"source": [], "target": [], "source_subset": [], "source_len": []}
        )

    stats = {
        "preset": train_path.name,
        "raw_rows": raw_rows,
        "short_rows_raw": short_rows,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "short_oversample_factor": short_oversample,
        "short_word_max": short_word_max,
        "train_short_pct": round(100 * train_df["is_short"].mean(), 2),
        "train_source_len_mean": round(train_df["source_len"].mean(), 2),
        "by_source": train_df["source_subset"].value_counts().to_dict(),
    }
    return train_ds, val_ds, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="full",
        help="full = stage 1 merged train; gold = stage 2 human-verified only",
    )
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--output-name", type=str, default=None, help="HF subdir under data/processed/hf/")
    parser.add_argument("--stats-name", type=str, default=None)
    parser.add_argument("--short-oversample", type=int, default=3)
    parser.add_argument("--short-word-max", type=int, default=12)
    parser.add_argument("--val-frac", type=float, default=0.02)
    args = parser.parse_args()

    preset_cfg = PRESETS[args.preset]
    train_path = args.train_path or preset_cfg["train_path"]
    output_name = args.output_name or preset_cfg["hf_name"]
    stats_name = args.stats_name or preset_cfg["stats_name"]

    out_dir = PROCESSED / "hf" / output_name
    OUT = PROCESSED / "hf"
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    if not train_path.exists():
        raise FileNotFoundError(f"Missing training parquet: {train_path}")

    print(f"Preset={args.preset} input={train_path}")
    train_ds, val_ds, stats = build_training_dataset(
        train_path,
        val_frac=args.val_frac,
        short_oversample=args.short_oversample,
        short_word_max=args.short_word_max,
    )
    stats["preset_key"] = args.preset
    stats["output_dir"] = str(out_dir)

    dsd = DatasetDict({"train": train_ds, "validation": val_ds})
    dsd.save_to_disk(str(out_dir))

    stats_path = REPORTS / stats_name
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(json.dumps(stats, indent=2))
    print(f"Saved HF dataset to {out_dir}")


if __name__ == "__main__":
    main()
