"""Merge, deduplicate, and quality-filter BPCC Kashmiri training data."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

# Higher rank = prefer when deduplicating duplicate English sources
SOURCE_PRIORITY = {
    "bpcc-seed-latest": 4,
    "daily": 3,
    "nllb-seed": 2,
    "nllb-filtered": 1,
}

BPCC_FILES = {
    "bpcc-seed-latest": "bpcc_seed_latest_kas_Arab.parquet",
    "daily": "daily_kas_Arab.parquet",
    "nllb-seed": "nllb_seed_kas_Arab.parquet",
    "nllb-filtered": "nllb_filtered_kas_Arab.parquet",
}

ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text.strip())
    return text


def normalize_key(text: str) -> str:
    return normalize_text(text).casefold()


def script_stats(text: str) -> dict[str, int]:
    return {
        "arabic_chars": len(ARABIC_RE.findall(text)),
        "devanagari_chars": len(DEVANAGARI_RE.findall(text)),
        "latin_chars": len(LATIN_RE.findall(text)),
        "char_len": len(text),
        "word_len": len(text.split()) if text else 0,
    }


def load_bpcc(bpcc_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for source, filename in BPCC_FILES.items():
        path = bpcc_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        df = pd.read_parquet(path)
        df = df.rename(columns={"src": "en", "tgt": "ks"})
        df["source_subset"] = source
        df["priority"] = SOURCE_PRIORITY[source]
        frames.append(df[["en", "ks", "src_lang", "tgt_lang", "source_subset", "priority"]])
    return pd.concat(frames, ignore_index=True)


def load_in22_english(eval_dir: Path) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for name in ("IN22-Gen", "IN22-Conv"):
        path = eval_dir / name / "test.parquet"
        df = pd.read_parquet(path)
        out[name] = df
    return out


def apply_quality_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats: dict = {"input_rows": len(df)}

    df = df.copy()
    df["en"] = df["en"].map(normalize_text)
    df["ks"] = df["ks"].map(normalize_text)
    df["en_key"] = df["en"].map(normalize_key)

    empty_mask = (df["en"].str.len() == 0) | (df["ks"].str.len() == 0)
    stats["removed_empty"] = int(empty_mask.sum())
    df = df[~empty_mask]

    same_mask = df["en_key"] == df["ks"].map(normalize_key)
    stats["removed_identical_en_ks"] = int(same_mask.sum())
    df = df[~same_mask]

    lang_mask = (df["src_lang"] != "eng_Latn") | (df["tgt_lang"] != "kas_Arab")
    stats["removed_bad_lang_tags"] = int(lang_mask.sum())
    df = df[~lang_mask]

    ks_stats = df["ks"].map(script_stats)
    df["ks_arabic_chars"] = ks_stats.map(lambda x: x["arabic_chars"])
    df["ks_devanagari_chars"] = ks_stats.map(lambda x: x["devanagari_chars"])
    df["en_word_len"] = df["en"].map(lambda x: script_stats(x)["word_len"])
    df["ks_word_len"] = df["ks"].map(lambda x: script_stats(x)["word_len"])
    df["en_char_len"] = df["en"].map(len)
    df["ks_char_len"] = df["ks"].map(len)

    # Kashmiri target should be predominantly Arabic script
    bad_script = (df["ks_arabic_chars"] == 0) | (
        df["ks_devanagari_chars"] > df["ks_arabic_chars"]
    )
    stats["removed_bad_ks_script"] = int(bad_script.sum())
    df = df[~bad_script]

    # Extreme length outliers (likely corruption)
    extreme = (df["en_word_len"] > 200) | (df["ks_word_len"] > 250) | (df["en_word_len"] < 1)
    stats["removed_extreme_length"] = int(extreme.sum())
    df = df[~extreme]

    stats["after_quality_filter"] = len(df)
    return df, stats


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats: dict = {}

    # Exact pair dedup first
    pair_dup = df.duplicated(subset=["en_key", "ks"], keep=False)
    stats["exact_pair_duplicate_rows"] = int(pair_dup.sum())

    df = df.sort_values(["en_key", "priority", "ks"], ascending=[True, False, True])
    df = df.drop_duplicates(subset=["en_key", "ks"], keep="first")

    # One translation per English sentence — keep highest-priority source
    src_dup = df.duplicated(subset=["en_key"], keep=False)
    stats["english_sentences_with_multiple_translations"] = int(df.loc[src_dup, "en_key"].nunique())

    before = len(df)
    df = df.drop_duplicates(subset=["en_key"], keep="first")
    stats["removed_lower_priority_same_en"] = before - len(df)
    stats["after_dedup"] = len(df)

    return df.reset_index(drop=True), stats


def remove_benchmark_leakage(
    df: pd.DataFrame, in22: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, dict]:
    leak_keys: set[str] = set()
    leak_details: dict[str, int] = {}

    for name, bench in in22.items():
        en_col = "eng_Latn"
        keys = {normalize_key(x) for x in bench[en_col].dropna().astype(str)}
        leak_keys |= keys
        overlap = df["en_key"].isin(keys).sum()
        leak_details[f"overlap_with_{name}"] = int(overlap)

    leaked = df["en_key"].isin(leak_keys)
    clean = df[~leaked].reset_index(drop=True)
    leak_details["removed_total_leak_rows"] = int(leaked.sum())
    leak_details["after_leak_removal"] = len(clean)
    return clean, leak_details


def subset_overlap_report(raw: pd.DataFrame) -> dict:
    report: dict = {}
    for a in SOURCE_PRIORITY:
        for b in SOURCE_PRIORITY:
            if a >= b:
                continue
            keys_a = set(raw.loc[raw["source_subset"] == a, "en_key"])
            keys_b = set(raw.loc[raw["source_subset"] == b, "en_key"])
            if not keys_a:
                continue
            report[f"{a}_vs_{b}_en_overlap"] = len(keys_a & keys_b)
            report[f"{a}_share_of_{a}_also_in_{b}"] = round(
                len(keys_a & keys_b) / len(keys_a), 4
            )
    return report


def build_train_val_split(df: pd.DataFrame, val_frac: float = 0.02, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Stratify loosely by source subset
    train_parts, val_parts = [], []
    for source, group in df.groupby("source_subset"):
        group = group.sample(frac=1.0, random_state=seed)
        n_val = max(1, int(len(group) * val_frac)) if len(group) > 50 else 0
        if n_val:
            val_parts.append(group.iloc[:n_val])
            train_parts.append(group.iloc[n_val:])
        else:
            train_parts.append(group)
    train = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=seed)
    val = pd.concat(val_parts, ignore_index=True) if val_parts else pd.DataFrame(columns=df.columns)
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    parser.add_argument("--val-frac", type=float, default=0.02)
    args = parser.parse_args()

    bpcc_dir = args.data_dir / "bpcc"
    processed_dir = args.data_dir / "processed"
    reports_dir = args.data_dir / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    raw = load_bpcc(bpcc_dir)
    raw["en"] = raw["en"].map(normalize_text)
    raw["ks"] = raw["ks"].map(normalize_text)
    raw["en_key"] = raw["en"].map(normalize_key)

    in22 = load_in22_english(args.data_dir / "eval")

    filtered, quality_stats = apply_quality_filters(raw)
    deduped, dedup_stats = deduplicate(filtered)
    final, leak_stats = remove_benchmark_leakage(deduped, in22)

    train, val = build_train_val_split(final, val_frac=args.val_frac)

    # Save outputs
    cols = ["en", "ks", "source_subset", "en_word_len", "ks_word_len", "en_char_len", "ks_char_len"]
    final[cols].to_parquet(processed_dir / "train_en_ks_merged.parquet", index=False)
    final[cols].to_csv(processed_dir / "train_en_ks_merged.tsv", sep="\t", index=False)
    train[cols].to_parquet(processed_dir / "train.parquet", index=False)
    val[cols].to_parquet(processed_dir / "val.parquet", index=False)

    summary = {
        "raw_rows_by_source": raw["source_subset"].value_counts().to_dict(),
        "quality_filter": quality_stats,
        "deduplication": dedup_stats,
        "leakage_removal": leak_stats,
        "subset_overlap_en_keys": subset_overlap_report(raw),
        "final_rows_by_source": final["source_subset"].value_counts().to_dict(),
        "final_length_stats": {
            "en_word_len": final["en_word_len"].describe().to_dict(),
            "ks_word_len": final["ks_word_len"].describe().to_dict(),
            "en_char_len": final["en_char_len"].describe().to_dict(),
            "ks_char_len": final["ks_char_len"].describe().to_dict(),
        },
        "train_rows": len(train),
        "val_rows": len(val),
        "final_unique_english": int(final["en_key"].nunique()),
    }

    (reports_dir / "wrangling_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print(f"\nWrote processed data to {processed_dir}")
    print(f"Wrote summary to {reports_dir / 'wrangling_summary.json'}")


if __name__ == "__main__":
    main()
