"""Domain-aware ensemble: short LoRA for brief English, gold LoRA otherwise."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def word_count(s: str) -> int:
    return len(str(s).split())


def pick(short_hyp: str, gold_hyp: str, eng: str, max_short_words: int = 12) -> str:
    s, g = short_hyp.strip(), gold_hyp.strip()
    if not s:
        return g
    if not g:
        return s
    if word_count(eng) <= max_short_words:
        return s
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--short-csv", type=Path, required=True)
    ap.add_argument("--gold-csv", type=Path, required=True)
    ap.add_argument("--test-csv", type=Path, default=ROOT / "data" / "kaggle" / "englishdev.csv")
    ap.add_argument("--run-id", default="R016_ensemble")
    ap.add_argument("--max-short-words", type=int, default=12)
    args = ap.parse_args()

    test = pd.read_csv(args.test_csv)
    eng_col = "english_text" if "english_text" in test.columns else test.columns[1]
    id_col = "ID" if "ID" in test.columns else test.columns[0]

    short = pd.read_csv(args.short_csv).set_index("ID")
    gold = pd.read_csv(args.gold_csv).set_index("ID")

    out = ROOT / "submissions" / f"submission_{args.run_id}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "kashmiri_text"])
        for rid, eng in zip(test[id_col], test[eng_col].astype(str)):
            h = pick(
                str(short.loc[rid, "kashmiri_text"]),
                str(gold.loc[rid, "kashmiri_text"]),
                eng,
                args.max_short_words,
            )
            w.writerow([rid, h])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
