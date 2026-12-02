# Team Shobdojal — HerWILL × UAP Safe Social Media Datathon 2026

**Task:** 3-class classification of Bangla / English / Banglish social-media posts (0 Explicit, 1 Subtle, 2 Neutral), metric macro F1.
**This notebook:** Shobdojal pipeline **v1.4**, the same code used for every training run and for the final combine.
**Final submission:** `combined-models` Version **[X]**, which combines **[LIST OF MODELS]** with a stacker. Honest CV macro F1 **[0.60xx]**, public LB **[0.6xxxx]**.

> **How to read this notebook.** Kaggle GPU sessions are limited, so the transformer models were trained with *this same notebook* on separate team accounts (Stage "transformers"). Each run saved its out-of-fold and test probabilities as a `preds_bundle.zip`. This version runs Stage "tfidf" + Stage "ensemble" only, and loads those bundles from our private dataset `Shobdojal-preds` (`EXTRA_PRED_DIRS = ["/kaggle/input"]`). Every run printed the same `FOLDS_HASH: 3df19b3da0`, so all models use identical folds.

---

## 1. Pipeline

**Preprocessing.** Each post gets a normalised text key (used to detect duplicates) and a script label (Bangla script vs Latin script). The language breakdown used for the fairness report (English / Bangla / Banglish / mixed / unclear) is computed from the text only.

**Validation.** 5 folds, built deterministically. Duplicate posts always share a fold, and classes are spread evenly across folds. `FOLDS_HASH 3df19b3da0` checks that every machine built the same folds.

**Honest CV.** Every number reported here is *nested*. Ensemble weights, the stacker, and the per-class offsets are fitted on 4 folds and scored on the 5th, rotating over all 5. No score comes from data that was used to tune it. Across 4 submissions, the public LB came in at honest CV + 0.007 to 0.011.

**Models**

| Run key | Architecture (Hugging Face) | Trained on | lr | batch | epochs | Notes |
|---|---|---|---|---|---|---|
| `tfidf_lr` | TF-IDF (char_wb 2–5, 300k; word 1–2, 200k; min_df 2) → Logistic Regression (C 1.0, class_weight balanced) | all | – | – | – | runs in this notebook |
| `xlmr_large` | `xlm-roberta-large` | all | 1e-5 | 16 | 3 | |
| `xlmr_large_s2` | `xlm-roberta-large`, seed 7 | all | 1e-5 | 16 | 3 | second seed |
| `xlmr_large_e4` | `xlm-roberta-large` | all | 1e-5 | 16 | 4 | longer training |
| `muril_large` | `google/muril-large-cased` | all | 1e-5 | 16 | 3 | pre-trained on Indian languages incl. Bengali and transliterated text |
| `twitter_xlmr` | `cardiffnlp/twitter-xlm-roberta-base` | all | 2e-5 | 32 | 3 | pre-trained on multilingual tweets |
| `twitter_xlmr_sent` | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | all | 2e-5 | 32 | 3 | tweets + sentiment fine-tuning **[DELETE THIS ROW IF NOT USED]** |
| `banglabert` | `csebuetnlp/banglabert` (+ its official text normaliser) | Bangla-script posts only | 2e-5 | 32 | 4 | Bangla specialist |
| `deberta_en` | `microsoft/deberta-v3-base` | Latin-script posts only | 2e-5 | 32 | 3 | Latin specialist |

**Shared transformer settings (`TRAIN_DEFAULTS`):** max_len 128 (0.31% of posts truncated), AdamW with linear warm-up (10%) then linear decay, weight decay 0.01, label smoothing 0.1, class weights = sqrt(inverse frequency), fp16, gradient clipping 1.0. Validation runs `evals_per_epoch` times per epoch, the best checkpoint is kept, and training stops early after 2 checks without improvement. Per-fold seed = model seed + fold number.

**Auto-retry.** If a fold collapses to one class, it is retrained once at half the learning rate with seed + 100. If it produces NaN, it is retrained once in full precision.

**Combining (Stage "ensemble").**
- **Stacker:** a logistic regression on every model's log-probabilities, plus the same features multiplied by a Bangla-script flag (separate slopes per script), plus the flag itself. A specialist contributes 0 on the script it does not cover.
- **Per-script class offsets**, tuned for macro F1.
- **Exact-match lookup:** a test post identical to a training post takes that training post's majority label (301 test posts).
- Test probabilities are averaged over the 5 fold models.

**No external training data** was used, only pre-trained checkpoints. **The `id` column is not used as a feature.** We found that neighbouring ids share labels more often than chance, asked the organizers, and followed their guidance to rely on the text only.

---

## 2. Who ran what (all with this notebook, `TRIAL_ROWS = None`, `N_FOLDS 5`, `SEED 42` unless stated)

| Run | Account / notebook | Version | Cell 1 settings that differ | What happened |
|---|---|---|---|---|
| `xlmr_large` folds 0–2 | Rohan | v1.2 | `RUN_STAGES ["transformers"]`, `RUN_MODELS ["xlmr_large"]`, `FOLDS_TO_RUN [0,1,2]` | normal |
| `xlmr_large` folds 3–4 | Roshni | [v1.2 — CHECK] | same, `FOLDS_TO_RUN [3,4]` | normal |
| `banglabert`, `deberta_en` | Ashiq | v1.3 | `RUN_MODELS ["banglabert", "deberta_en"]` | deberta folds 2–3 collapsed at lr 2e-5 and auto-retried at 1e-5 |
| `xlmr_large_s2` | Rohan | v1.3 | global `SEED 7` (same per-fold seeds as v1.4's `"seed": 7`) | fold 1 collapsed at 1e-5 and auto-retried at 5e-6, seed 108 |
| `xlmr_large_e4` | [NAME] | v1.3 (+ `xlmr_large_e4` entry, identical to v1.4) | `RUN_MODELS ["xlmr_large_e4"]` | normal |
| `muril_large` | Rohan | v1.4 | `RUN_MODELS ["muril_large"]` | normal |
| `twitter_xlmr` folds 0–2 / 3–4 | [NAME] / [NAME] | v1.4 | `RUN_MODELS ["twitter_xlmr"]`, `FOLDS_TO_RUN [0,1,2]` / `[3,4]` | normal |
| `twitter_xlmr_sent` | [NAME] | v1.4 | `RUN_MODELS ["twitter_xlmr_sent"]` | [normal] **[DELETE ROW IF NOT USED]** |
| **Final combine (this notebook)** | Rohan | v1.4 | `RUN_STAGES ["tfidf", "ensemble"]`, `EXTRA_PRED_DIRS ["/kaggle/input"]`, `STACKER True`, `USE_RUNS` **[as in Cell 1]** | honest CV **[0.60xx]** |

---

## 3. Reproducing everything on one machine

1. Add the competition data. The `MODELS` dict in Cell 1 already contains every model above.
2. For each transformer run key, run this notebook with `RUN_STAGES ["transformers"]`, `RUN_MODELS [<key>]`, `FOLDS_TO_RUN "all"`, and a GPU. `xlmr_large_s2` uses `"seed": 7` in its MODELS entry, so no global seed change is needed. The large models take about 40–50 min per fold on a T4; the base models about 10 min.
3. Then run `RUN_STAGES ["tfidf", "ensemble"]` with the same `USE_RUNS` as in this version. The notebook finds every saved run in its results folder, and `EXTRA_PRED_DIRS` can stay empty.
4. Check that every run prints `FOLDS_HASH 3df19b3da0`.

---

## 4. Key results (honest CV macro F1)

| | All | Bangla script | Latin script |
|---|---|---|---|
| TF-IDF + LR | 0.533 | 0.420 | 0.549 |
| best single model (muril_large) | 0.587 | 0.505 | 0.607 |
| **final ensemble** | **[0.60xx]** | **[ ]** | **[ ]** |

Main findings: model diversity helped far more than extra seeds (a second xlmr_large seed added +0.0003, while MuRIL and the Twitter-XLM-R models added about +0.004 each). MuRIL was the strongest model on Bangla script. Banglish (0.45) remains the hardest language, and label noise is substantial (duplicate posts agree on their label only 89.9% of the time).
