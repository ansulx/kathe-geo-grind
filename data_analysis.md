# KATHE 2026 — Data Analysis Report

## Executive summary

- **Raw BPCC Kashmiri rows (all sources):** 245,551
- **After quality filter + dedup:** 210,357
- **After IN22 leak removal (training set):** 210,351
- **Train / val split:** 206,146 / 4,205

## Raw source breakdown

| Source | Rows |
|---|---:|
| `nllb-filtered` | 124,917 |
| `bpcc-seed-latest` | 98,929 |
| `daily` | 15,512 |
| `nllb-seed` | 6,193 |

## Quality filtering

| Step | Rows removed |
|---|---:|
| removed empty | 0 |
| removed identical en ks | 3 |
| removed bad lang tags | 0 |
| removed bad ks script | 999 |
| removed extreme length | 0 |

## Deduplication

- English sentences with multiple translations (before 1-best pick): **8,629**
- Removed lower-priority duplicates (same English): **9,297**

## Cross-subset English overlap (raw, before dedup)

| Pair | Shared English sentences |
|---|---:|
| bpcc-seed-latest_vs_daily | 14,253 |
| bpcc-seed-latest_vs_nllb-seed | 0 |
| bpcc-seed-latest_vs_nllb-filtered | 1 |
| daily_vs_nllb-seed | 0 |
| daily_vs_nllb-filtered | 0 |
| nllb-filtered_vs_nllb-seed | 3,462 |

## Final training set by source

| Source | Rows |
|---|---:|
| `nllb-filtered` | 110,062 |
| `bpcc-seed-latest` | 93,852 |
| `nllb-seed` | 6,188 |
| `daily` | 249 |

## Length statistics (words)

- **English:** mean=13.1, median=12.0, max=96
- **Kashmiri:** mean=14.5, median=13.0, max=104

## IN22 benchmark profile

### IN22-Gen
- Rows: **1,024**
- English words: mean=24.8, max=79
- Kashmiri words: mean=27.8, max=102
- Top domains: culture (80), economy (80), education (80), entertainment (80), geography (80)

### IN22-Conv
- Rows: **1,503**
- English words: mean=9.9, max=37
- Kashmiri words: mean=10.2, max=36
- Top domains: hobbies (120), daily_dialogue (117), government (116), geography (114), sports (100)

## Train vs IN22 coverage (exact English match)

| Benchmark | Overlap sentences | Overlap % |
|---|---:|---:|
| IN22-Gen | 0 | 0.0% |
| IN22-Conv | 0 | 0.0% |

## Competition recommendations

1. Removed 6 training rows that exactly matched IN22 English — mandatory to avoid inflated local scores.
2. Train on merged deduped set with source priority: seed-latest > daily > nllb-seed > nllb-filtered.
3. Use IN22-Gen for primary local model selection (general/wiki/web); IN22-Conv for conversational robustness.
4. Optimize sqrt(BLEU * chrF++), not BLEU alone — Kashmiri morphology needs chrF++.
5. IN22-Conv (1503 sents) is larger than IN22-Gen (1024) for conversational stress-test — overweight `daily` subset and conv eval during tuning.
6. Zero exact IN22 overlap in cleaned train — local IN22 scores are honest proxies; still not identical to hidden Kaggle test.
7. Kaggle test (englishdev.csv) is held-out from BPCC — expect domain shift; prioritize human-gold subsets for generalization.

## Output files

- `data/processed/train_en_ks_merged.parquet` — full cleaned training set
- `data/processed/train.parquet` / `val.parquet` — 98/2 split for fine-tune
- `data/processed/train_gold_only.parquet` — human-verified only (94,101 rows)
- `data/reports/wrangling_summary.json` — machine-readable stats

## Critical competition insight: daily subset collapse

The `daily` conversational subset (15,512 rows) shares **14,253 English sentences** with `bpcc-seed-latest` (~92% overlap). Because seed-latest wins on priority during dedup, only **249 unique daily sentences** survive in the full merged set.

**Implication for winning:**
- Full 210K train set is dominated by `nllb-filtered` mined data (110K rows) — good for coverage, risky for live NIT generalization.
- **Recommended 2-stage training:**
  1. Fine-tune on full `train.parquet` (210K) for breadth
  2. Second-stage fine-tune on `train_gold_only.parquet` (94K human gold) for quality + conversational robustness
- IN22-Conv sentences are **shorter** (mean 10 words) vs training data (mean 13 En / 14.5 Ks) — tune beam search and validate on IN22-Conv specifically.

## Kaggle test set (`englishdev.csv`) — 2026-08-06

| Metric | Value |
|---|---:|
| Sentences | **1,730** |
| ID range | 1–1730 (sequential, no dupes) |
| Mean English length | **7.3 words** (max 17) |
| Overlap with training | **0%** |
| Overlap with IN22 | **0%** |
| Conversational proxy | 6.7% |
| Duplicate test sentences | 19 |

**Critical:** Kaggle test is **much shorter** than BPCC training (7.3 vs 13.1 words) and closer to IN22-Conv (9.9) than IN22-Gen (24.8). Models trained on long wiki-style BPCC sentences may struggle on short, punchy test sentences.

**Winning adjustments:**
- Validate primarily on **IN22-Conv**, not IN22-Gen
- Use shorter `max_length` at inference (~64–96 tokens)
- Consider oversampling short sentence pairs from `daily` / short BPCC examples during fine-tune
- Stage-2 gold fine-tune is even more important for live NIT test

Full stats: `data/reports/kaggle_test_analysis.json`
