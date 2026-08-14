# Overnight run — approval checklist

**Approve this setup, then leave PC awake (no sleep/hibernate).**

## Currently running (as of launch)

| Step | Model | ETA | Output |
|------|-------|-----|--------|
| **R022** (active) | NLLB-1.3B LoRA on ultrashort | ~18–20h | `models/nllb13_lora_ultrashort/final` |
| R022 predict | (auto after train) | ~8 min | `submissions/submission_R022_nllb13_ultrashort.csv` |
| R030 train | Gemma QLoRA on short_gold (80k samples) | ~4–8h | `models/gemma_qlora_ultrashort/final` |
| R030 predict | (auto after train) | ~20 min | `submissions/submission_R030_gemma.csv` |

**Note:** The chain currently running uses an older orchestrator — it will train Gemma but may skip Gemma predict. If `submission_R030_gemma.csv` is missing in the morning, run:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\complete_overnight.ps1
```

## Preflight (all verified)

- [x] GPU: RTX A4000, CUDA available
- [x] Venv: `C:\kathe-venv` (Python 3.11)
- [x] `USE_TF=0` / `USE_TORCH=1` (TF broken on this machine)
- [x] bitsandbytes 0.50.0 installed
- [x] Datasets: `en_ks_ultrashort`, `en_ks_short_gold`
- [x] R022 fix: `--no-grad-checkpoint` (grad-checkpoint + LoRA was crashing)
- [x] Stop file: `runs/STOP_CHAIN` (not present)
- [x] Best LB hold: **R011 @ 12.88** — do not submit R017/R020/R021

## Do NOT

- Create `runs/STOP_CHAIN` unless you want to abort
- Sleep or hibernate the PC
- Kill the python process running `run_post_kill_chain.py`
- Submit new CSVs unless local IN22-Conv geo beats ~11+ or Kaggle trial looks promising

## Monitor

```powershell
Get-Content c:\Users\HP\OneDrive\Desktop\kathe\runs\POST_KILL_CHAIN.log -Wait -Tail 5 -Encoding UTF8
Get-Content c:\Users\HP\OneDrive\Desktop\kathe\runs\R022_nllb13_ultrashort_train.log -Tail 3 -Encoding UTF8
nvidia-smi
```

## When you return

```powershell
Get-Content c:\Users\HP\OneDrive\Desktop\kathe\runs\POST_KILL_CHAIN_DONE
Get-Content c:\Users\HP\OneDrive\Desktop\kathe\runs\POST_KILL_CHAIN.log -Tail 20
```

Check `runs/R022_nllb13_ultrashort/metrics.json` and `runs/R030_gemma/metrics.json` for local geo scores.

**Submit priority (only if local looks good):**
1. `submission_R030_gemma.csv` — new architecture, best upside
2. `submission_R022_nllb13_ultrashort.csv` — larger NLLB
3. Keep **R011 (12.88)** as fallback

## Restart command (if chain dies)

```powershell
cd c:\Users\HP\OneDrive\Desktop\kathe
powershell -ExecutionPolicy Bypass -File scripts\start_overnight.ps1
```

Skips completed steps automatically (checks for existing `final/` adapters and submission CSVs).
