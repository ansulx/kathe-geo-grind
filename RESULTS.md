# Results — kathe-geo-grind

Competition metric: **geo = √(BLEU × chrF++)**.  
Local proxy: IN22-Conv / IN22-Gen (can under/over-state Kaggle).

## Leaderboard (Kaggle)

| Run | File | Score | Verdict |
|-----|------|------:|---------|
| **R011** | `submission_R011_nllb_short.csv` | **12.88** | **Best — keep** |
| R016 | `submission_R016_ensemble.csv` | 11.39 | Skip |
| R022 | `submission_R022_nllb13_ultrashort.csv` | 5.29 | Disaster (ultrashort) |
| R015b | decode-only of R013 | ~12.88 | Flat vs R011 |

## Local IN22-Conv geo (selected)

| Run | Conv geo | Gen geo | Notes |
|-----|----------|---------|-------|
| R011 NLLB short | 10.25 | 12.46 | Understated Kaggle |
| R012 NLLB gold | 11.15 | 15.31 | |
| R013 short→gold | **11.60** | 12.93 | Strong local; optional probe |
| R017 short refine | 11.17 | 13.44 | Below R013 local |
| R020 ultrashort | 6.79 | 9.86 | Overfit |
| R021 IT2 short | 8.57 | 13.89 | |
| R022 NLLB-1.3B ultrashort | 8.54 | 11.01 | Then **5.29** on LB |
| R030 Gemma QLoRA | 0.00* | 0.00* | Train OK; decode emits `<unused0>` |

\*Predict aborted — not a valid submit.

## What worked

1. **Short-domain NLLB-600M LoRA** (R011) → 12.88  
2. Staged short→gold (R013) — best *local* NLLB  
3. Decode sweep (beams=6, max_len=72) — small gains, not enough alone  

## What failed

1. **Ultrashort** datasets (R020/R022) — mode collapse  
2. Blind ensembles (R016)  
3. Gemma QLoRA without matching koshur-kouter chat/prompt template  

## Next (if chasing 15–20)

- Fix Gemma / Sarvam prompt + re-decode, **or**
- NLLB-1.3B **continued from R011/R013** on **short_gold** (not ultrashort)  
- Do not burn submits on ultrashort variants  

Metrics JSON copies live under `runs/*/metrics.json`.
