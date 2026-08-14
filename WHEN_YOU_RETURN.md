# When you return

## Best LB
**R011 @ 12.88** — `submissions/submission_R011_nllb_short.csv`

## Overnight chain status

Check:
```powershell
Get-Content c:\Users\HP\OneDrive\Desktop\kathe\runs\POST_KILL_CHAIN_DONE -ErrorAction SilentlyContinue
Get-Content c:\Users\HP\OneDrive\Desktop\kathe\runs\POST_KILL_CHAIN.log -Tail 25 -Encoding UTF8
nvidia-smi
```

## New submissions to evaluate

| File | Run | Notes |
|------|-----|-------|
| `submission_R022_nllb13_ultrashort.csv` | NLLB-1.3B ultrashort | If R022 finished |
| `submission_R030_gemma.csv` | Gemma/koshur-kouter QLoRA | If R030 finished |

Local metrics in `runs/R022_nllb13_ultrashort/metrics.json` and `runs/R030_gemma/metrics.json`.

## Do NOT submit (confirmed weak locally)

- R017 (Conv geo 11.17)
- R020 ultrashort (Conv geo 6.79 — overfit)
- R021 IT2 (Conv geo 8.57)
- R015b / R016 ensemble

## Submit only if

Local IN22-Conv geo ≥ ~11.5 **or** you want one Kaggle probe on R030/R022.

## Restart if chain crashed

```powershell
powershell -ExecutionPolicy Bypass -File c:\Users\HP\OneDrive\Desktop\kathe\scripts\start_overnight.ps1
```

See `OVERNIGHT_CHECKLIST.md` for full details.
