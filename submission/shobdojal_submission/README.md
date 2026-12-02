# Team Shobdojal: HerWILL × UAP Safe Social Media Datathon 2026

**Team:** Shobdojal (Kaggle team name) · **Members:** Ashiqul Haq, Mohammad Jakwan, Roshni Homaira

Final submission: a stacker over 4 models (TF-IDF + MuRIL-large + XLM-R-large (4 epochs) + Twitter-XLM-R-base).
- Honest (nested) CV macro F1: **0.6052**
- Public LB: **0.60703**

The full method, architectures and hyperparameters are in the first cell of `shobdojal_final_notebook.ipynb`.

**Our two final Kaggle selections** (the private leaderboard uses the better one):

| Notebook | Models | Honest CV | Public LB |
|---|---|---|---|
| `shobdojal_final_notebook.ipynb` (main) | tfidf, MuRIL-large, XLM-R-large (4 ep), Twitter-XLM-R | 0.6052 | 0.60703 |
| `shobdojal_second_selection_7models.ipynb` | tfidf, XLM-R-large ×3 (base, seed 7, 4 ep), MuRIL-large, BanglaBERT, DeBERTa-v3 | 0.6014 | 0.61246 |

Both notebooks use the same pipeline code (v1.4) and differ only in `USE_RUNS`.

## Contents

```
shobdojal_submission/
├── shobdojal_final_notebook.ipynb   MAIN notebook (pipeline v1.4): preprocessing, TF-IDF training,
│                                    transformer training code, honest CV, ensemble, submission.
│                                    Saved with the outputs of our final Kaggle run.
├── shobdojal_second_selection_7models.ipynb   our second final selection (same code, other USE_RUNS)
├── training_runs/                   The executed notebooks that trained each transformer
│   ├── train_muril_large_folds0-4.ipynb      (same pipeline, Stage "transformers")
│   ├── train_xlmr_large_e4_folds0-4.ipynb
│   ├── train_twitter_xlmr_folds0-2.ipynb
│   └── train_twitter_xlmr_folds3-4.ipynb
├── predictions/                     Out-of-fold + test probabilities saved by each training run
│   ├── preds_muril.zip              muril_large
│   ├── preds_e4.zip                 xlmr_large_e4
│   ├── preds_twitter_A.zip          twitter_xlmr folds 0-2
│   ├── preds_twitter_B.zip          twitter_xlmr folds 3-4
│   ├── preds_rohan.zip              xlmr_large folds 0-2      (second selection only)
│   ├── preds_roshni.zip             xlmr_large folds 3-4      (second selection only)
│   ├── preds_s2.zip                 xlmr_large_s2             (second selection only)
│   └── preds_ashiq.zip              banglabert + deberta_en   (second selection only)
├── requirements.txt
└── README.md
```

All code is in the main notebook. There are no separate helper scripts or preprocessing files.

The executed training notebooks for the four second-selection-only models (xlmr_large, xlmr_large_s2, banglabert, deberta_en) are not included. They were trained on team accounts with earlier versions of this same notebook (v1.2/v1.3), and their settings are listed in the second notebook's first cell. Their prediction files are included, so that selection can be reproduced exactly with Option A.

## Option A: reproduce the final submission from the saved predictions (about 5 min, CPU)

1. Put `train.csv`, `test.csv` and `sample_submission.csv` somewhere the notebook can find them.
   - `DATA_DIR: "auto"` finds them in the current folder or anywhere under `/kaggle/input`.
   - Otherwise set `DATA_DIR` in Cell 1 to the folder path.
2. Run the notebook **from inside this folder**, so that `predictions/` is found through `EXTRA_PRED_DIRS`.
   - **On Kaggle:** upload `predictions/` as a dataset and attach it. `"/kaggle/input"` is already in `EXTRA_PRED_DIRS`.
3. Run all cells. Cell 1 is already set to what we ran: `RUN_STAGES ["tfidf", "ensemble"]`, `USE_RUNS ["tfidf_lr", "muril_large", "xlmr_large_e4", "twitter_xlmr"]`, `STACKER True`. The second-selection notebook works the same way, with its own `USE_RUNS`, and prints honest CV ≈ 0.601.
4. Check the output:
   - `FOLDS_HASH: 3df19b3da0`
   - "Finished models found" lists the 4 models
   - `SUBMISSION USES: STACKER | HONEST CV: 0.605x`
   - The CSV is written to the results folder: `/kaggle/working/shobdojal_D/` on Kaggle, `./outputs_D/` locally.

Small differences can come from scikit-learn versions. We re-ran this exact package locally (CPU, scikit-learn 1.8.0) and got honest CV **0.6056**, against 0.6052 on Kaggle. 99.5% of test predictions were identical to our Kaggle submission.

## Option B: retrain everything from scratch (GPU, about 8–9 GPU-hours on a T4)

For each transformer, run the same notebook with a GPU and internet (to download the checkpoints), using these Cell 1 values:

| Model | `RUN_STAGES` | `RUN_MODELS` | time on T4 |
|---|---|---|---|
| MuRIL-large | `["transformers"]` | `["muril_large"]` | ~3 h |
| XLM-R-large, 4 epochs | `["transformers"]` | `["xlmr_large_e4"]` | ~4.5 h |
| Twitter-XLM-R-base | `["transformers"]` | `["twitter_xlmr"]` | ~55 min |

Keep `FOLDS_TO_RUN "all"`, `TRIAL_ROWS None`, `SEED 42`. `FOLDS_TO_RUN` can split folds across machines, as we did. Each run saves `results/shobdojal_D/preds/<model>/fold*_preds.npz` and a `preds_bundle.zip`.

Then run once more with `RUN_STAGES ["tfidf", "ensemble"]` and the `USE_RUNS` above.
- On the same machine the saved runs are found automatically.
- From other machines, list their `preds_bundle.zip` files in `EXTRA_PRED_DIRS`.

Every run must print `FOLDS_HASH: 3df19b3da0`. Otherwise its folds differ and the combine refuses it.

`TRIAL_ROWS: 3000` gives a quick end-to-end test (2 folds, 1 epoch, 500 test posts) in a separate folder. Trial files are never mixed into real results.

## Notes
- Pre-trained checkpoints are downloaded from Hugging Face. No external training data is used.
- The `id` column is not used as a feature (see the notebook's first cell).
- The dataset is not included, per the competition rules.
