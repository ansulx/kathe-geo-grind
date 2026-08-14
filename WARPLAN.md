# FIRST PLACE chase — 2026-08-12

## Leaderboard reality
- You: **12.88** (#8). R016 ensemble failed (11.39) — don't ensemble blind again.
- TEAM IJ **15.28**, Tier-1 **14+**, TeamHD **20.11**.
- Path to 20 ≈ BLEU 12–15 × chrF 28–34. Short-domain NLLB got you 12.88; need bigger jump.

## What failed overnight
Phase3 never woke after Phase2. Fixed: new `run_kill_chain.py` runs immediately.

## Running NOW (kill chain)
1. R015b best-decode (R013 + sweep beams=6/len=72)
2. **R017** R013→short_gold refine ×4 ep
3. **R020** NLLB-600M on **ultrashort** (747k rows, ≤8w, 4×≤7)
4. R021 IT2 short predict
5. **R022** NLLB-**1.3B** LoRA ultrashort

## Next weapon (after kill chain)
**Gemma/Sarvam QLoRA** (`run_train_gemma_qlora.py`) on `Omarrran/koshur-kouter-ks-en_v1` — organizers-adjacent 4.5B Kashmiri model. Likely how 15–20 is hit.

## Submit rule
Only submit if new CSV clearly beats 12.88 on *feel* + local Conv, or after R017/R020 Kaggle try. Prefer **R017** or **R020** over ensembles until proven.
