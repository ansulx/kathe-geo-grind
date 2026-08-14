"""Competition-focused EDA: BPCC, IN22, and wrangled training set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from wrangle_data import BPCC_FILES, normalize_key, normalize_text, script_stats


def analyze_in22(eval_dir: Path) -> dict:
    report: dict = {"datasets": {}}
    for name in ("IN22-Gen", "IN22-Conv"):
        df = pd.read_parquet(eval_dir / name / "test.parquet")
        en = df["eng_Latn"].astype(str)
        ks = df["kas_Arab"].astype(str)
        en_lens = en.map(lambda x: script_stats(x)["word_len"])
        ks_lens = ks.map(lambda x: script_stats(x)["word_len"])

        entry = {
            "rows": len(df),
            "en_word_len": en_lens.describe().to_dict(),
            "ks_word_len": ks_lens.describe().to_dict(),
            "ks_empty": int((ks.str.strip() == "").sum()),
        }
        if name == "IN22-Gen":
            entry["domains"] = df["domain"].value_counts().head(15).to_dict()
            entry["sources"] = df["source"].value_counts().to_dict()
            entry["buckets"] = df["bucket"].value_counts().to_dict()
        if name == "IN22-Conv":
            entry["domains"] = df["domain"].value_counts().head(15).to_dict()
            entry["topics"] = df["topic"].value_counts().head(15).to_dict()
            entry["scenarios"] = df["scenario"].value_counts().head(10).to_dict()
        report["datasets"][name] = entry
    return report


def coverage_vs_in22(train: pd.DataFrame, eval_dir: Path) -> dict:
    train_keys = set(train["en"].map(normalize_key))
    out: dict = {}
    for name in ("IN22-Gen", "IN22-Conv"):
        bench = pd.read_parquet(eval_dir / name / "test.parquet")
        keys = bench["eng_Latn"].map(normalize_key)
        hit = keys.isin(train_keys).sum()
        out[name] = {
            "benchmark_sentences": len(bench),
            "exact_en_overlap_with_train": int(hit),
            "overlap_pct": round(100 * hit / len(bench), 2),
        }
    return out


def domain_proxy_overlap(train: pd.DataFrame) -> dict:
    """Rough conversational vs formal proxy using simple English cues."""
    conv_patterns = (
        "what ", "how ", "why ", "when ", "where ", "can you", "please",
        "thank", "hello", "hi ", "i want", "i need", "?",
    )
    train = train.copy()
    en_lower = train["en"].str.casefold()
    train["looks_conversational"] = en_lower.apply(
        lambda s: any(p in s for p in conv_patterns)
    )
    by_source = (
        train.groupby("source_subset")["looks_conversational"].mean().round(4).to_dict()
    )
    return {
        "overall_conversational_proxy_pct": round(train["looks_conversational"].mean() * 100, 2),
        "by_source_subset": by_source,
    }


def competition_recommendations(summary: dict, in22_report: dict, coverage: dict) -> list[str]:
    recs = []

    final_n = summary.get("deduplication", {}).get("after_dedup", 0)
    leak_removed = summary.get("leakage_removal", {}).get("removed_total_leak_rows", 0)
    if leak_removed:
        recs.append(
            f"Removed {leak_removed} training rows that exactly matched IN22 English — mandatory to avoid inflated local scores."
        )

    recs.append(
        "Train on merged deduped set with source priority: seed-latest > daily > nllb-seed > nllb-filtered."
    )
    recs.append(
        "Use IN22-Gen for primary local model selection (general/wiki/web); IN22-Conv for conversational robustness."
    )
    recs.append(
        "Optimize sqrt(BLEU * chrF++), not BLEU alone — Kashmiri morphology needs chrF++."
    )

    conv_pct = in22_report["datasets"]["IN22-Conv"]["rows"]
    gen_pct = in22_report["datasets"]["IN22-Gen"]["rows"]
    recs.append(
        f"IN22-Conv ({conv_pct} sents) is larger than IN22-Gen ({gen_pct}) for conversational stress-test — overweight `daily` subset and conv eval during tuning."
    )

    if final_n < 150000:
        recs.append(
            f"Final unique En-Ks pairs ~{final_n:,} — fine-tune IndicTrans2-1B; do not train from scratch."
        )

    overlap = summary.get("subset_overlap_en_keys", {})
    if overlap.get("bpcc-seed-latest_vs_nllb-filtered_en_overlap", 0) > 1000:
        recs.append(
            "Heavy overlap between seed-latest and nllb-filtered — dedup already handles this; extra mined data adds paraphrases, not new sentences."
        )

    if coverage["IN22-Gen"]["exact_en_overlap_with_train"] == 0:
        recs.append(
            "Zero exact IN22 overlap in cleaned train — local IN22 scores are honest proxies; still not identical to hidden Kaggle test."
        )

    recs.append(
        "Kaggle test (englishdev.csv) is held-out from BPCC — expect domain shift; prioritize human-gold subsets for generalization."
    )
    return recs


def render_markdown(
    summary: dict,
    in22_report: dict,
    coverage: dict,
    recommendations: list[str],
) -> str:
    lines = [
        "# KATHE 2026 — Data Analysis Report",
        "",
        "## Executive summary",
        "",
        f"- **Raw BPCC Kashmiri rows (all sources):** {sum(summary['raw_rows_by_source'].values()):,}",
        f"- **After quality filter + dedup:** {summary['deduplication']['after_dedup']:,}",
        f"- **After IN22 leak removal (training set):** {summary['leakage_removal']['after_leak_removal']:,}",
        f"- **Train / val split:** {summary['train_rows']:,} / {summary['val_rows']:,}",
        "",
        "## Raw source breakdown",
        "",
        "| Source | Rows |",
        "|---|---:|",
    ]
    for k, v in summary["raw_rows_by_source"].items():
        lines.append(f"| `{k}` | {v:,} |")

    lines += [
        "",
        "## Quality filtering",
        "",
        "| Step | Rows removed |",
        "|---|---:|",
    ]
    q = summary["quality_filter"]
    for key in (
        "removed_empty",
        "removed_identical_en_ks",
        "removed_bad_lang_tags",
        "removed_bad_ks_script",
        "removed_extreme_length",
    ):
        lines.append(f"| {key.replace('_', ' ')} | {q.get(key, 0):,} |")

    lines += [
        "",
        "## Deduplication",
        "",
        f"- English sentences with multiple translations (before 1-best pick): **{summary['deduplication']['english_sentences_with_multiple_translations']:,}**",
        f"- Removed lower-priority duplicates (same English): **{summary['deduplication']['removed_lower_priority_same_en']:,}**",
        "",
        "## Cross-subset English overlap (raw, before dedup)",
        "",
        "| Pair | Shared English sentences |",
        "|---|---:|",
    ]
    for k, v in summary["subset_overlap_en_keys"].items():
        if k.endswith("_en_overlap"):
            lines.append(f"| {k.replace('_en_overlap', '')} | {v:,} |")

    lines += [
        "",
        "## Final training set by source",
        "",
        "| Source | Rows |",
        "|---|---:|",
    ]
    for k, v in summary["final_rows_by_source"].items():
        lines.append(f"| `{k}` | {v:,} |")

    en_stats = summary["final_length_stats"]["en_word_len"]
    ks_stats = summary["final_length_stats"]["ks_word_len"]
    lines += [
        "",
        "## Length statistics (words)",
        "",
        f"- **English:** mean={en_stats['mean']:.1f}, median={en_stats['50%']:.1f}, max={en_stats['max']:.0f}",
        f"- **Kashmiri:** mean={ks_stats['mean']:.1f}, median={ks_stats['50%']:.1f}, max={ks_stats['max']:.0f}",
        "",
        "## IN22 benchmark profile",
        "",
    ]
    for name, info in in22_report["datasets"].items():
        lines.append(f"### {name}")
        lines.append(f"- Rows: **{info['rows']:,}**")
        lines.append(
            f"- English words: mean={info['en_word_len']['mean']:.1f}, max={info['en_word_len']['max']:.0f}"
        )
        lines.append(
            f"- Kashmiri words: mean={info['ks_word_len']['mean']:.1f}, max={info['ks_word_len']['max']:.0f}"
        )
        if "domains" in info:
            top_domains = ", ".join(f"{k} ({v})" for k, v in list(info["domains"].items())[:5])
            lines.append(f"- Top domains: {top_domains}")
        lines.append("")

    lines += [
        "## Train vs IN22 coverage (exact English match)",
        "",
        "| Benchmark | Overlap sentences | Overlap % |",
        "|---|---:|---:|",
    ]
    for name, info in coverage.items():
        lines.append(
            f"| {name} | {info['exact_en_overlap_with_train']} | {info['overlap_pct']}% |"
        )

    lines += ["", "## Competition recommendations", ""]
    for i, rec in enumerate(recommendations, 1):
        lines.append(f"{i}. {rec}")

    lines += [
        "",
        "## Output files",
        "",
        "- `data/processed/train_en_ks_merged.parquet` — full cleaned training set",
        "- `data/processed/train.parquet` / `val.parquet` — 98/2 split for fine-tune",
        "- `data/reports/wrangling_summary.json` — machine-readable stats",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
    )
    args = parser.parse_args()

    reports_dir = args.data_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((reports_dir / "wrangling_summary.json").read_text(encoding="utf-8"))
    train = pd.read_parquet(args.data_dir / "processed" / "train_en_ks_merged.parquet")

    in22_report = analyze_in22(args.data_dir / "eval")
    coverage = coverage_vs_in22(train, args.data_dir / "eval")
    conv_proxy = domain_proxy_overlap(train)

    recommendations = competition_recommendations(summary, in22_report, coverage)
    md = render_markdown(summary, in22_report, coverage, recommendations)

    extra = {
        "in22_benchmark": in22_report,
        "train_in22_coverage": coverage,
        "conversational_proxy": conv_proxy,
        "recommendations": recommendations,
    }
    (reports_dir / "eda_report.json").write_text(
        json.dumps(extra, indent=2), encoding="utf-8"
    )
    (args.data_dir.parent / "data_analysis.md").write_text(md, encoding="utf-8")

    print(md)
    print(f"\nWrote {args.data_dir.parent / 'data_analysis.md'}")


if __name__ == "__main__":
    main()
