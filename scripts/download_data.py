"""Download only the Kashmiri (kas_Arab) BPCC subsets needed for KATHE 2026."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset

# Priority-ordered Kashmiri configs from ai4bharat/BPCC
KASHMIRI_CONFIGS = [
    ("bpcc-seed-latest", "kas_Arab", "P0"),
    ("daily", "kas_Arab", "P0"),
    ("nllb-filtered", "kas_Arab", "P1"),
    ("nllb-seed", "kas_Arab", "P2"),
]

EVAL_DATASETS = [
    ("ai4bharat/IN22-Gen", "eval/IN22-Gen"),
    ("ai4bharat/IN22-Conv", "eval/IN22-Conv"),
]


def save_split(ds, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(out_path)
    return len(ds)


def download_bpcc(out_dir: Path) -> None:
    print("=== BPCC Kashmiri subsets ===")
    total = 0
    for config, split, priority in KASHMIRI_CONFIGS:
        out_path = out_dir / f"{config.replace('-', '_')}_{split}.parquet"
        if out_path.exists():
            print(f"[skip] {priority} {config}/{split} -> {out_path}")
            continue
        print(f"[download] {priority} {config}/{split} ...")
        ds = load_dataset("ai4bharat/BPCC", config, split=split)
        n = save_split(ds, out_path)
        total += n
        print(f"  saved {n:,} rows -> {out_path}")
    print(f"Total rows downloaded (may include overlap): {total:,}")


def download_eval(out_dir: Path) -> None:
    print("\n=== IN22 evaluation sets ===")
    for repo_id, rel_path in EVAL_DATASETS:
        target = out_dir / rel_path
        if target.exists() and any(target.iterdir()):
            print(f"[skip] {repo_id}")
            continue
        print(f"[download] {repo_id} ...")
        ds = load_dataset(repo_id)
        target.mkdir(parents=True, exist_ok=True)
        for split_name in ds:
            split_path = target / f"{split_name}.parquet"
            ds[split_name].to_parquet(split_path)
            print(f"  {split_name}: {len(ds[split_name]):,} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args()

    download_bpcc(args.data_dir / "bpcc")
    if not args.skip_eval:
        download_eval(args.data_dir)

    print("\nDone. Next: merge + deduplicate Kashmiri pairs, then run baseline inference.")


if __name__ == "__main__":
    main()
