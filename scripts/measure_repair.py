"""Measure Conv score lift from diacritic repair; write fixed prediction CSVs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kathe.indic_processor import fix_arabic_spacing
from kathe.metrics import evaluate_predictions


def main() -> None:
    for rid in ["R000", "R001", "R002", "R003"]:
        p = ROOT / "runs" / rid / "in22_conv_predictions.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        refs = df["reference"].astype(str).tolist()
        raw = df["hypothesis"].astype(str)
        fixed = raw.map(fix_arabic_spacing)
        m0 = evaluate_predictions(raw.tolist(), refs)
        m1 = evaluate_predictions(fixed.tolist(), refs)
        print(
            f"{rid} Conv: geo {m0['geo_mean']:.3f} -> {m1['geo_mean']:.3f} "
            f"(BLEU {m0['bleu']:.3f}->{m1['bleu']:.3f}, "
            f"chrF {m0['chrfpp']:.3f}->{m1['chrfpp']:.3f}) "
            f"changed={(raw != fixed).sum()}"
        )
        print("  ex:", raw.iloc[2], "=>", fixed.iloc[2])


if __name__ == "__main__":
    main()
