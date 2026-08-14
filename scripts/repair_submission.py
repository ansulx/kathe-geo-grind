"""Repair spaced Arabic/Kashmiri diacritics in an existing submission CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kathe.indic_processor import fix_arabic_spacing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    before = df["kashmiri_text"].astype(str)
    after = before.map(fix_arabic_spacing)
    changed = int((before != after).sum())
    df["kashmiri_text"] = after
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, encoding="utf-8")
    print(f"Wrote {args.output} | repaired {changed}/{len(df)} rows")
    print("sample3 before:", before.iloc[2])
    print("sample3 after :", after.iloc[2])


if __name__ == "__main__":
    main()
