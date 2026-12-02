# README - Team Shobdojal

**HerWILL x UAP Safe Social Media Datathon 2026** (Kaggle: `HerWILL-Safe-Social-Media-Datathon-2026`)

**Team:** Shobdojal
**Members:** Ashiqul Haq, Mohammad Jakwan, Roshni Homaira

The use of social media is a key part of inclusive personalized education. This is our code submission for the datathon.

---

## ABOUT THE PROJECT

The problem is to sort social media posts into 3 categories. The posts are in Bangla, English and Banglish (Bangla written in English letters). The classes are:

- 0 = Explicit (clearly harmful)
- 1 = Subtle (slightly harmful)
- 2 = Neutral

The score is **macro F1**, so all 3 classes count equally.

This is version **v1.3** of the Shobdojal pipeline. All training runs used the same notebook, and the same notebook was used for the last combine step.

**Models combined:** TF-IDF + Logistic Regression, XLM-RoBERTa large (3 runs), BanglaBERT and DeBERTa-v3 (see section 1)
**Honest CV macro F1 of the final ensemble:** [FILL IN - e.g. 0.60xx]
(This is calculated from our own training data, not from the public leaderboard.)

---

## WHAT IS IN THIS FOLDER

```
shobdojal_submission/
  README.md            <- this file
  requirements.txt     <- python packages
  shobdojal.ipynb      <- MAIN NOTEBOOK, all the code is here
  training_sessions/
    kaggle_session_xlmr_large_s2_folds0-2.ipynb   <- same notebook saved with outputs after one real Kaggle GPU run
```

There are no other helper files. Everything (cleaning, folds, TF-IDF, transformers, ensemble) is inside `shobdojal.ipynb`. The competition data is not included, please download `train.csv`, `test.csv` and `sample_submission.csv` from the competition page.

---

## HOW TO READ THIS NOTEBOOK

Kaggle gives limited GPU time, so we trained the transformer models with this same notebook on different team accounts (Stage `transformers`). Each run made a prediction file called `preds_bundle.zip`.

The notebook has 3 stages:

| Stage | What it does | Needs |
|---|---|---|
| `tfidf` | TF-IDF + logistic regression, 5 folds | CPU, about 3-5 min |
| `transformers` | trains the models in `RUN_MODELS`, 5 folds each | GPU (Kaggle T4) |
| `ensemble` | combines all finished models and writes the submission file | CPU, about 1 min |

All the settings are in **Cell 1**. We only change Cell 1 when running.

All our runs printed the same `FOLDS_HASH: 3df19b3da0`. This means every model used exactly the same folds.

---

## 1. PIPELINE

### Preprocessing
- Light cleaning only: HTML characters, unicode normalisation, links become `URL`, mentions become `@USER`, letters repeated 3+ times are shortened.
- Each post gets a text key that is used to find duplicate posts.
- Each post also gets a script label (Bangla script or Latin script).
- Language groups (English, Bangla, Banglish, mixed, unclear) are found from the text only and are used just for the fairness report.

### Validation
- We use 5 folds. The folds are made in a fixed way (with an MD5 hash of the cleaned text), not randomly.
- All duplicate posts stay in the same fold and the classes are spread evenly.
- `FOLDS_HASH 3df19b3da0` is used to check that all machines made the same folds.

### Honest CV
Every score we report is "nested". The ensemble weights and the class offsets are learned on 4 folds and tested on the 5th fold. This is done for all 5 folds. So no score comes from data that was used for tuning.

### Models used

1. **tfidf_lr** - TF-IDF (char_wb 2-5 grams, 300k features + word 1-2 grams, 200k features, min_df 2) with Logistic Regression (C 1.0, class_weight balanced). Trained on all posts. It runs inside the notebook.
2. **xlmr_large** - `xlm-roberta-large`, all posts, lr 1e-5, batch 16, 3 epochs.
3. **xlmr_large_s2** - same as xlmr_large but seed 7 (2nd seed).
4. **xlmr_large_e4** - same as xlmr_large but 4 epochs (longer training).
5. **banglabert** - `csebuetnlp/banglabert` with its official text normaliser. Trained on Bangla script posts only, lr 2e-5, batch 32, 4 epochs. This is our Bangla specialist.
6. **deberta_en** - `microsoft/deberta-v3-base`. Trained on Latin script posts only, batch 32, 3 epochs. This is our Latin script specialist.

Default settings for all transformers (`TRAIN_DEFAULTS`):
- max_len 128 (only about 0.31% of posts get cut)
- AdamW-style optimizer, 10% warm up then linear decay
- weight decay 0.01
- label smoothing 0.1
- moderate (sqrt) class weights
- fp16 (mixed precision) and gradient clipping 1.0
- validation runs a few times per epoch and the best checkpoint is kept
- training stops if there is no improvement for 2 checks
- fold `k` uses seed = model seed + k

### Auto-retry
If a fold fails to predict one class ("collapsed"), it is retrained once with half the learning rate and seed + 100. If the loss becomes NaN, it is retrained once in full precision (no fp16).

### Ensemble (Stage `ensemble`)
- **Blending:** each script (Bangla / Latin) gets its own model weights, learned from the out-of-fold predictions. A specialist model is only used for its own script.
- **Class offsets:** small offsets added to the class scores, tuned for best macro F1, separately for each script.
- **Exact match lookup:** if a test post is exactly the same as a training post, it gets the majority label of that training post. This happened for 301 test posts.
- Test predictions are the average of the 5 fold predictions.

### Other important points
- No external data was used. Only public pre-trained models were used.
- The `id` column is **not** used as a feature. We noticed that nearby ids have the same label more often than by chance. We asked the organizers and followed their guidance to use only the text.

---

## 2. WHO RAN WHAT

All runs used this notebook with `TRIAL_ROWS = None`, `N_FOLDS = 5` and `SEED = 42` (unless written otherwise).

**xlmr_large, folds 0 to 2**
- Account: Rohan
- Settings changed: `RUN_STAGES ["transformers"]`, `RUN_MODELS ["xlmr_large"]`, `FOLDS_TO_RUN [0,1,2]`
- Result: normal

**xlmr_large, folds 3 to 4**
- Account: Roshni
- Settings changed: same as above but `FOLDS_TO_RUN [3,4]`
- Result: normal

**banglabert and deberta_en**
- Account: Ashiqul
- Settings changed: `RUN_MODELS ["banglabert", "deberta_en"]`
- Result: deberta folds 2 and 3 collapsed at lr 2e-5, so they were retried automatically at 1e-5.

**xlmr_large_s2**
- Account: Rohan
- Settings changed: `SEED 7` (it is saved as `"seed": 7` in the MODELS entry now)
- Result: one fold collapsed at lr 1e-5, so it was retried automatically at 5e-6 with seed 108. This session is saved in `training_sessions/` (see section 4).

**xlmr_large_e4**
- Settings changed: `RUN_MODELS ["xlmr_large_e4"]`
- Result: normal

**FINAL COMBINE (this notebook)**
- Done by Rohan
- Settings: `RUN_STAGES ["tfidf", "ensemble"]`, `EXTRA_PRED_DIRS ["/kaggle/input"]` (our private dataset with all the `preds_bundle.zip` files)
- Result: honest CV [FILL IN]

---

## 3. HOW TO RUN (to reproduce)

Python 3.10 or newer (we used 3.12). Install packages with `pip install -r requirements.txt` (Kaggle and Colab already have them). Internet is needed once to download the pre-trained models.

**Step 0 - Quick check (no edit needed, 5-10 min on GPU).** The notebook is saved with `TRIAL_ROWS = 3000`. It runs everything on 3,000 posts in a separate `trial/` folder. At the end it prints one `PROBLEM` line ("this is a REAL run"), this is normal for a trial.

**Step 1 - Data.** Put `train.csv`, `test.csv` and `sample_submission.csv` next to the notebook (or set `DATA_DIR` in Cell 1). The notebook also looks in `/content`, Google Drive and `/kaggle/input`.

**Step 2 - Train each transformer** with a GPU. Edit Cell 1 like this, once for every model key (`xlmr_large`, `xlmr_large_s2`, `xlmr_large_e4`, `banglabert`, `deberta_en`):

```python
"RUN_STAGES": ["transformers"],
"RUN_MODELS": ["<model key>"],
"FOLDS_TO_RUN": "all",
"TRIAL_ROWS": None,
```

Large models take about 35-45 min per fold on a T4. Base models are faster. Every finished fold is saved, so if the session stops just run again and it continues.

Note: for `xlmr_large_s2` you do not need to change the global seed, because its MODELS entry already has `"seed": 7`.

**Step 3 - Final ensemble:**

```python
"RUN_STAGES": ["tfidf", "ensemble"],
"TRIAL_ROWS": None,
"EXTRA_PRED_DIRS": [],     # or the folders / preds_bundle.zip files from other accounts
```

The notebook finds all runs saved in its results folder, so `EXTRA_PRED_DIRS` can be empty if everything ran on one machine. A model is used only when all its 5 folds are finished.

**Step 4 - Check** that every run printed `FOLDS_HASH 3df19b3da0`. The last check must show `OK` on every line and `READY TO UPLOAD`.

**Output:** `submission_D.csv` (columns `id,y_pred`, labels 0/1/2). This is the file we uploaded to Kaggle. Other files saved: `preds_bundle.zip`, `folds.csv`, `ensemble_config.json`, `results_log_D.csv`, `model_comparison.csv`, `fairness_by_language.csv`, `errors_D.csv` and a `figures/` folder.

---

## 4. RECORD OF ONE REAL TRAINING SESSION

`training_sessions/kaggle_session_xlmr_large_s2_folds0-2.ipynb` is the same code saved with its outputs (Kaggle T4, `SEED = 7`, `RUN_MODELS = ["xlmr_large_s2"]`, `FOLDS_TO_RUN = [0,1,2]`). Only Cell 1 is different from the main notebook.

| Fold | Macro F1 on the held-out fold | Time |
|---|---|---|
| 0 | 0.5869 | 32.8 min |
| 1 | 0.5923 (first try collapsed to 0.22, auto-retry with lr 5e-6 fixed it) | 39.4 min |
| 2 | 0.5778 | 39.4 min |

These fold scores are a bit optimistic because the offsets are tuned on the same fold. The number to trust is the honest CV from the ensemble stage.

---

## 5. SUMMARY OF KEY RESULTS (honest CV macro F1)

| Model | All | Bangla script | Latin script |
|---|---|---|---|
| TF-IDF + LR | 0.533 | 0.420 | 0.549 |
| Final ensemble | [FILL IN] | [FILL IN] | [FILL IN] |

**Main findings:**
- Different types of models helped much more than extra seeds of the same model (a second xlmr_large seed added only about +0.0003).
- Banglish (Bangla in Latin letters) is still the hardest language.
- The labels are a bit noisy. Duplicate posts have the same label only about 89.9% of the time.
- The public leaderboard score was 0.007-0.011 lower than our honest CV in our submissions, so the honest CV is a fair estimate.
