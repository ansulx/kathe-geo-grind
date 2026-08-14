"""Diagnose submission quality issues vs leaderboard gap."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPACED_DIAC = re.compile(
    r"\s[\u064B-\u065F\u0670\u06D6-\u06ED]|[\u064B-\u065F\u0670\u06D6-\u06ED]\s"
)


def main() -> None:
    kaggle = pd.read_csv(ROOT / "data" / "kaggle" / "englishdev.csv")
    for name in ["R000", "R001", "R002", "R003"]:
        sub = pd.read_csv(ROOT / "submissions" / f"submission_{name}.csv")
        hyps = sub["kashmiri_text"].astype(str)
        spaced = int(hyps.map(lambda t: bool(SPACED_DIAC.search(t))).sum())
        doubles = int(hyps.str.contains("  ", regex=False).sum())
        print(f"{name}: spaced_diac_rows={spaced} double_space={doubles}")
        print(f"  sample3={hyps.iloc[2]!r}")

    print("\n=== First 10 EN vs R000 vs R003 ===")
    r0 = pd.read_csv(ROOT / "submissions" / "submission_R000.csv")
    r3 = pd.read_csv(ROOT / "submissions" / "submission_R003.csv")
    for i in range(10):
        print(f"{i+1}. EN: {kaggle.sentence.iloc[i]}")
        print(f"   R0: {r0.kashmiri_text.iloc[i]}")
        print(f"   R3: {r3.kashmiri_text.iloc[i]}")


if __name__ == "__main__":
    main()
