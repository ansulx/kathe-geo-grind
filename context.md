# KATHE 2026 — Master Context Document

> **Living document — single source of truth for this project.**
> Update after every experiment, config change, data decision, submission, and result.
> Last updated: **2026-08-10**

---

## 0. Project Status (read this first)

| Area | Status |
|---|---|
| Competition understanding | ✅ Done |
| BPCC download (4 Kashmiri subsets) | ✅ Done — 245,551 raw rows |
| IN22-Gen + IN22-Conv download | ✅ Done |
| Data wrangling + dedup + leak removal | ✅ Done — 210,351 train pairs |
| EDA / data analysis | ✅ Done — see `data_analysis.md` |
| Kaggle `englishdev.csv` | ✅ Done — 1,730 sentences |
| Research-grade preprocessing (3× short oversample) | ✅ Done — 433K train / 8.8K val HF dataset |
| ML pipeline code (metrics, translator, train, baseline) | ✅ Done |
| Windows env fix (sentencepiece pin) | ✅ Done — use `sentencepiece==0.1.99` |
| HuggingFace IndicTrans2 model access | ✅ Done |
| Baseline IndicTrans2 inference (R000) | ✅ Done — Conv geo **8.57**, Gen geo **13.66** |
| Local metric (`sqrt(BLEU × chrF++)`) | ✅ Implemented in `kathe/metrics.py` |
| Fine-tuning stage 1 (R001) | ✅ Done — Conv geo **8.72**, Gen geo **14.66** |
| Gold-only preprocess (stage 2) | ✅ Done — 161K train / 3.3K val |
| Fine-tuning stage 2 (R002) | ✅ Done — Conv geo **8.99**, Gen geo **14.94** |
| Inference sweep (R003) | ✅ Done — Conv geo **9.00** (beams=6, max_len=64) — **best for Kaggle** |
| Short-phrase stage 3 (R004) | 🔄 Training |
| Kaggle submission | ⬜ Upload `submission_R003.csv` (1,730 rows ready) |
| Google Form registration | ⬜ Verify you filled it |

**Next step:** CRITICAL — previous LoRA used Moses on Arabic targets (broke diacritics). Fixed processor; R005 retrain from scratch. Meanwhile upload `submission_R003_fixed.csv` (Conv ~9.17).

---

## 1. Competition at a Glance

| Field | Detail |
|---|---|
| **Name** | [KATHE 2026: AI Challenge for Kashmiri Language Translation](https://www.kaggle.com/competitions/kathe-2026/overview) |
| **Organizer** | Gaash Lab, NIT Srinagar (+ BIS, GitHub support) |
| **Task** | **English → Kashmiri** machine translation |
| **Training data** | [ai4bharat/BPCC](https://huggingface.co/datasets/ai4bharat/BPCC) on Hugging Face — **NOT on Kaggle** |
| **Kaggle file** | `englishdev.csv` — 1,730 English sentences to translate |
| **Prize** | INR 30,000+; top teams invited **in-person** to NIT Srinagar (**Aug 21, 2026**) for live eval on unseen data |
| **Deadline** | **August 17, 2026** |
| **Submissions** | Overview says **3**; data page says **5** — treat as scarce; verify on Kaggle before submitting |
| **Mandatory** | [Google Form](https://forms.gle/u1yfSvoTFsEvuH457) — may reject teams who skip it |

### What the contest wants

1. Train/fine-tune En→Ks using **BPCC**.
2. Translate all sentences in `englishdev.csv`.
3. Submit CSV: `ID,kashmiri_text` — exact IDs, same order.
4. Score = **geometric mean of BLEU + chrF++** on hidden test (separate from BPCC).
5. **Leaderboard ≠ final result** — live NIT test on fresh sentences. Optimize for **generalization**.

---

## 2. Evaluation Metric

```
Final Score = sqrt(BLEU × chrF++)
```

- **BLEU** alone misses morphological richness in Kashmiri.
- **chrF++** catches Perso-Arabic character-level correctness.
- **Geometric mean** — can't game one metric and ignore the other.

### Local evaluation (TODO — implement before Kaggle submit)

| Benchmark | Rows | Mean En words | Use for |
|---|---:|---:|---|
| **IN22-Conv** | 1,503 | 9.9 | **Primary** — closest to Kaggle test style |
| IN22-Gen | 1,024 | 24.8 | Secondary — long-form wiki/web |
| Kaggle `englishdev.csv` | 1,730 | **7.3** | Submission target (no labels locally) |

---

## 3. Submission Format

```csv
ID,kashmiri_text
1,<Kashmiri in Perso-Arabic script>
2,...
```

- Columns: exactly `ID`, `kashmiri_text`
- IDs 1–1730, sequential, no gaps
- Kashmiri must be **`kas_Arab`** (Perso-Arabic), not Devanagari

---

## 4. Data Inventory (what we have locally)

### 4.1 Kaggle — `data/kaggle/englishdev.csv`

| Field | Value |
|---|---|
| Rows | **1,730** |
| Columns | `ID`, `sentence`, `Usage` (all marked `Public`) |
| ID range | 1–1730, unique, sequential |
| Mean sentence length | **7.3 words** (min 2, max 17) |
| Duplicate sentences | 19 |
| Overlap with training | **0%** |
| Overlap with IN22 | **0%** |

**Samples:** *"I'm thrilled."* (2 words), *"Wipe the floor."* (3 words), longest ~17 words.

Stats: `data/reports/kaggle_test_analysis.json`

### 4.2 BPCC raw — `data/bpcc/` (downloaded)

| File | Rows | Quality |
|---|---:|---|
| `bpcc_seed_latest_kas_Arab.parquet` | 98,929 | Human-verified gold (P0) |
| `daily_kas_Arab.parquet` | 15,512 | Conversational gold (P0) |
| `nllb_filtered_kas_Arab.parquet` | 124,917 | Mined, filtered (P1) |
| `nllb_seed_kas_Arab.parquet` | 6,193 | NLLB seed (P2) |
| **Total raw** | **245,551** | |

Schema: `src`/`tgt` (or `en`/`ks` after wrangling), `src_lang=eng_Latn`, `tgt_lang=kas_Arab`.

**No Kashmiri in:** `samanantar++`, `comparable`, `ilci`, `massive`.

### 4.3 Processed training — `data/processed/`

| File | Rows | Purpose |
|---|---:|---|
| `train_en_ks_merged.parquet` | 210,351 | Full cleaned set |
| `train.parquet` | 206,146 | Fine-tune (98%) |
| `val.parquet` | 4,205 | Validation (2%) |
| `train_gold_only.parquet` | 94,101 | Human gold only — **stage-2 fine-tune** |
| `hf/en_ks/` | 433,217 train / 8,840 val | HF DatasetDict — **3× short-sentence oversample** (≤12 words) |

| `hf/en_ks_gold/` | 161,815 train / 3,302 val | Stage-2 gold HF dataset (3× short oversample) |

Preprocess stats: `data/reports/preprocess_stats.json`, `data/reports/preprocess_gold_stats.json`

### 4.4 Eval benchmarks — `data/eval/`

| Dataset | Path | Rows |
|---|---|---:|
| IN22-Gen | `eval/IN22-Gen/test.parquet` | 1,024 |
| IN22-Conv | `eval/IN22-Conv/test.parquet` | 1,503 |

---

## 5. Data Wrangling Pipeline (completed 2026-08-06)

**Script:** `scripts/wrangle_data.py` → `scripts/analyze_data.py`

### Pipeline steps

1. **Merge** 4 BPCC sources with source tags
2. **Quality filter:** empty, identical en=ks, bad lang tags, non-Arabic Kashmiri (999 removed), extreme length
3. **Dedup:** exact pair dedup; then 1-best English → Kashmiri by priority:
   - `bpcc-seed-latest` (4) > `daily` (3) > `nllb-seed` (2) > `nllb-filtered` (1)
4. **Leak removal:** remove exact English matches in IN22 (6 rows removed)
5. **Train/val split:** 98/2 stratified by source

### Wrangling results

| Stage | Rows |
|---|---:|
| Raw BPCC | 245,551 |
| After quality filter | 244,549 |
| After dedup | 210,357 |
| After IN22 leak removal | **210,351** |

### Final training mix (by source)

| Source | Rows | % |
|---|---:|---:|
| nllb-filtered (mined) | 110,062 | 52% |
| bpcc-seed-latest (gold) | 93,852 | 45% |
| nllb-seed | 6,188 | 3% |
| daily (unique only) | 249 | <1% |

### Length stats (processed training)

| | English | Kashmiri |
|---|---:|---:|
| Mean words | 13.1 | 14.5 |
| Median words | 12 | 13 |
| Max words | 96 | 104 |

### Critical data insights

1. **`daily` collapsed after dedup** — 14,253 English sentences overlap with `seed-latest` (~92%). Only 249 unique daily rows survive in full merge. Gold content is mostly already in seed-latest.

2. **Train vs test length mismatch** — training mean **13.1 words**; Kaggle test **7.3 words**; IN22-Conv **9.9 words**. Models may over-generate on short test sentences.

3. **Zero leakage** — no exact English overlap between cleaned train and IN22 or Kaggle test. Local scores are honest.

4. **999 rows removed** — Kashmiri targets that were Devanagari-dominant (wrong script).

Full report: `data_analysis.md` | Machine stats: `data/reports/wrangling_summary.json`

---

## 6. Length Comparison (train vs eval vs test)

| Dataset | Mean En words | Max En words | Style |
|---|---:|---:|---|
| BPCC training | 13.1 | 96 | Mixed wiki/web |
| IN22-Gen | 24.8 | 79 | Long formal |
| IN22-Conv | 9.9 | 37 | Conversational |
| **Kaggle test** | **7.3** | **17** | **Short, simple** |

**Implication:** Use **IN22-Conv** as primary local benchmark, not IN22-Gen. Tune inference `max_length` shorter (~64–96). Consider oversampling short sentence pairs during fine-tune.

---

## 7. Hardware

| Resource | Spec |
|---|---|
| GPU | NVIDIA **RTX A4000** — **16 GB VRAM** (detected via nvidia-smi) |
| Fits | IndicTrans2-1B LoRA (batch 8×4, fp16, grad checkpointing); dist-200M for fast iteration |

Configs in `configs/train_lora_a4000.yaml` and `configs/baseline_a4000.yaml` are tuned for this GPU.

---

## 8. Winning Strategy

### Recommended training (2-stage)

1. **Stage 1:** Fine-tune on `train.parquet` (210K) — breadth, mined + gold
2. **Stage 2:** Fine-tune on `train_gold_only.parquet` (94K) — human quality, better generalization for live NIT test

### Base model

- **Primary:** [ai4bharat/indictrans2-en-indic-1B](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B)
- **Fast iteration:** [ai4bharat/indictrans2-en-indic-dist-200M](https://huggingface.co/ai4bharat/indictrans2-en-indic-dist-200M)
- **Pre/post:** `IndicTransToolkit` with `kas_Arab`

### Phase checklist

| Phase | Task | Status |
|---|---|---|
| 0 | Download all data | ✅ |
| 0 | Wrangling + EDA | ✅ |
| 0 | Implement local metric | ✅ `kathe/metrics.py` |
| 0 | Research-grade preprocessing | ✅ `scripts/run_preprocess.py` |
| 0 | Windows env + deps | ✅ sentencepiece 0.1.99 pin |
| 0 | Accept IndicTrans2 HF license | ✅ |
| 1 | Zero-shot baseline (IN22-Conv + Kaggle) | ✅ R000 — Conv geo 8.57 |
| 2 | LoRA fine-tune stage 1 (full train) | ⬜ |
| 3 | Fine-tune stage 2 (gold only) | ⬜ |
| 4 | Beam search / length tuning on IN22-Conv | ⬜ |
| 5 | Kaggle submit + log results | ⬜ |

### Starting hyperparameters (to tune)

```yaml
model: ai4bharat/indictrans2-en-indic-1B
method: LoRA
learning_rate: 2e-5
batch_size: 8
gradient_accumulation: 4
epochs: 3-5
max_source_length: 256
max_target_length: 128  # shorter — test is short
warmup_ratio: 0.1
early_stopping_metric: geo_mean on IN22-Conv  # NOT IN22-Gen
inference:
  num_beams: 4
  max_length: 96
  length_penalty: 1.0
```

---

## 9. Experiment Log

| Run ID | Date | Model | Data | Changes | IN22-Gen | IN22-Conv | Geo (Conv) | Kaggle LB | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---|
| R000 | 2026-08-10 | indictrans2-en-indic-1B zero-shot | — | beams=4, max_len=96, batch=16 | BLEU 6.07 / chrF 30.76 / geo **13.66** | BLEU 2.93 / chrF 25.08 / geo **8.57** | **8.57** | — | submission_R000.csv |
| R001 | 2026-08-11 | indictrans2-en-indic-1B + LoRA stage1 | 433K oversampled | 3 epochs, lr 2e-4, batch 8×4 | BLEU 6.74 / chrF 31.86 / geo **14.66** | BLEU 3.01 / chrF 25.28 / geo **8.72** | **8.72** | — | +0.15 Conv vs R000; submission_R001.csv |
| R002 | 2026-08-11 | indictrans2-en-indic-1B + LoRA stage2 | 162K gold | continue from R001, 2 ep, lr 1e-4, batch 12×3 | BLEU 6.92 / chrF 32.27 / geo **14.94** | BLEU 3.11 / chrF 25.95 / geo **8.99** | **8.99** | — | gold FT; submission_R002.csv |
| R003 | 2026-08-11 | R002 + inference sweep | — | beams=6, max_len=64, lp=1.0 | — | BLEU 3.12 / chrF 25.98 / geo **9.00** | **9.00** | — | **best inference**; tiny +0.01 vs R002 |

---

## 10. Config Registry (best so far)

```yaml
run_id: R003
model: ai4bharat/indictrans2-en-indic-1B
adapter: models/lora_stage2/final
inference:
  num_beams: 6
  max_length: 64
  length_penalty: 1.0
IN22-Conv_geo: 9.00
```

---

## 11. Decision Log

| Date | Decision | Reason | Outcome |
|---|---|---|---|
| 2026-08-06 | IndicTrans2-1B base, not scratch | ~210K pairs; multilingual transfer proven | — |
| 2026-08-06 | Download kas_Arab subsets only | No Kashmiri in samanantar++/comparable | 245K raw rows |
| 2026-08-06 | Priority dedup: seed > daily > nllb-seed > nllb-filtered | Human gold wins over mined on same English | 210K final |
| 2026-08-06 | Remove 6 IN22 leak rows | Honest local eval | 0% overlap post-clean |
| 2026-08-06 | IN22-Conv as primary benchmark | Kaggle test mean 7.3w ≈ Conv 9.9w, not Gen 24.8w | — |
| 2026-08-06 | 2-stage train: full → gold-only | 52% mined in full set; live test needs quality | — |
| 2026-08-06 | Filter 999 wrong-script Kashmiri rows | Output must be Perso-Arabic | — |
| 2026-08-06 | 3× oversample short sentences (≤12w) in HF dataset | Kaggle test mean 7.3w; train 13.1w mismatch | 433K train rows |
| 2026-08-06 | Pin sentencepiece==0.1.99 on Windows | 0.2.x causes access violation in AutoTokenizer | tokenizer works |
| 2026-08-06 | IndicProcessor fallback (sacremoses + indic-nlp) | IndicTransToolkit needs MSVC on Windows | preprocess OK |
| 2026-08-10 | Pin transformers==4.44.2 | v5 removed `transformers.onnx` needed by IndicTrans2 remote code | baseline runs |
| 2026-08-10 | R000 zero-shot baseline | Establish floor before LoRA | Conv geo 8.57 — room to improve |

---

## 12. Repo Layout (actual)

```
kathe/
├── context.md                 ← THIS FILE (update always)
├── data_analysis.md           ← detailed EDA report
├── requirements-train.txt     ← ML deps (Python 3.11 venv)
├── configs/
│   ├── baseline_a4000.yaml
│   └── train_lora_a4000.yaml
├── kathe/                     ← Python package
│   ├── metrics.py             ← BLEU, chrF++, geo mean
│   ├── indic_processor.py     ← IndicTransToolkit + Windows fallback
│   └── translator.py          ← EnIndicTranslator (A4000 tuned)
├── data/
│   ├── kaggle/englishdev.csv
│   ├── bpcc/*.parquet         ← 4 raw BPCC files
│   ├── processed/             ← train, val, gold, merged, hf/en_ks
│   ├── eval/IN22-Gen|Conv/
│   └── reports/*.json         ← wrangling + preprocess stats
├── scripts/
│   ├── download_data.py       ← HF BPCC + IN22 download
│   ├── wrangle_data.py        ← merge, dedup, leak removal
│   ├── analyze_data.py        ← EDA report generator
│   ├── run_preprocess.py      ← HF dataset + short oversample
│   ├── run_baseline.py        ← zero-shot eval + Kaggle CSV
│   ├── run_train.py           ← LoRA fine-tune (A4000)
│   └── check_env.py           ← pre-flight checks
├── models/                    ← checkpoints (empty)
├── runs/                      ← experiment outputs
└── submissions/               ← Kaggle CSVs (empty)
```

---

## 13. Environment

| Tool | Status |
|---|---|
| Python 3.11 venv | ✅ Use `.venv` or `C:\kathe-venv` — **NOT 3.14** |
| `torch` + CUDA (A4000) | ✅ |
| `transformers`, `peft`, `datasets`, `sacrebleu` | ✅ in `C:\kathe-venv` |
| `sentencepiece==0.1.99` | ✅ **Required on Windows** (0.2.x segfaults) |
| IndicTransToolkit | ⬜ optional — fallback processor works |
| Hugging Face auth | ✅ logged in as `ansul1234` |
| IndicTrans2 model license | ✅ |
| transformers==4.44.2 | ✅ (required for IndicTrans2) |
| Kaggle auth | ✅ |

**Pre-flight:** `python scripts/check_env.py`

**Install (fresh venv):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-train.txt
python scripts/check_env.py
```

---

## 14. References

- [KATHE 2026 Kaggle](https://www.kaggle.com/competitions/kathe-2026/overview)
- [BPCC](https://huggingface.co/datasets/ai4bharat/BPCC) | [IN22-Gen](https://huggingface.co/datasets/ai4bharat/IN22-Gen) | [IN22-Conv](https://huggingface.co/datasets/ai4bharat/IN22-Conv)
- [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) | [Paper](https://arxiv.org/abs/2305.16307) | [Model 1B](https://huggingface.co/ai4bharat/indictrans2-en-indic-1B)
- [IndicTransToolkit](https://github.com/VarunGumma/IndicTransToolkit)
- [Registration Form](https://forms.gle/u1yfSvoTFsEvuH457)

---

## 15. Maintenance Rules (for every session)

1. **Update Section 0** (Project Status) when anything completes.
2. **Log every experiment** in Section 9 — even failed runs.
3. **Log every decision** in Section 11 — why we changed approach.
4. **Update Section 10** when a config beats the previous best.
5. **Mirror major findings** here; details can live in `data_analysis.md`.
6. **Never commit secrets** (HF tokens, Kaggle keys).
