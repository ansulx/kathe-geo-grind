# kathe-geo-grind

English → Kashmiri (Perso-Arabic) MT for **KATHE 2026**.  
Metric: **√(BLEU × chrF++)**. Team: **ansul**.

## Best public score

| Submit | LB score | Notes |
|--------|----------|-------|
| **R011** NLLB-600M short LoRA | **12.88** | Best so far (~#8 at time of run) |
| R022 NLLB-1.3B ultrashort | 5.29 | Mode collapse — do not use |
| R016 ensemble | 11.39 | Blind ensemble hurt |

See [`RESULTS.md`](RESULTS.md) for the full run table (local + Kaggle).

## Stack

- **NLLB-200** LoRA (`facebook/nllb-200-distilled-600M`, tried 1.3B)
- **IndicTrans2** LoRA experiments
- **Gemma / koshur-kouter** QLoRA (`Omarrran/koshur-kouter-ks-en_v1`) — train worked; decode prompt still broken
- Training on RTX A4000 16GB (`C:\kathe-venv`)

## Layout

```
kathe/           # metrics, processors
scripts/         # train / predict / overnight chains
submissions/     # Kaggle CSVs
runs/*/metrics.json
WARPLAN.md       # strategy notes
```

## Quick start

```powershell
# venv with USE_TF=0 USE_TORCH=1 (broken TF on this box)
pip install -r requirements.txt
pip install -r requirements-train.txt

# NLLB predict example
python -u scripts/run_predict_nllb.py --run-id demo --adapter models/nllb_lora_short/final
```

Adapters and HF datasets are **not** in this repo (too large). Rebuild from scripts + local `data/`.

## Lesson learned (painfully)

**Ultrashort oversampling** (≤7–8w, 4×) tanked R020/R022 — fluent but wrong (“mechanical engineer” mode collapse).  
Short-domain NLLB (**R011**) still beats bigger models on bad data.
