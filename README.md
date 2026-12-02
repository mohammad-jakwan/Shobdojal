# Shobdojal

## 🏆 Research Expo 2.0 Datathon — 2nd Runner-up

Harmful-content detection for Bangla, English and Banglish social media posts. Each post is classified as **Explicitly Harmful**, **Subtly Harmful** or **Neutral**, and entries are scored by macro F1. Built for the Research Expo 2.0 inter-university datathon (HerWILL × UAP, finale on 4 October 2026).

**Team (Brac University):** [Homaira Zaman Roshni](https://github.com/homaira249) (team lead), [Mohammad Jakwan](https://github.com/mohammad-jakwan) and Ashiqul Haq

## Results

| | Macro F1 |
|---|---|
| Kaggle private leaderboard | 0.61466 |
| Kaggle public leaderboard | 0.61246 |
| Honest 5-fold cross-validation (main 4-model submission) | 0.6052 |

Neighbouring post IDs in the data share labels far more often than chance, a shortcut worth about 0.70 macro F1. We asked the organisers, followed their guidance and predicted from the text alone.

## Approach

Four models: TF-IDF + logistic regression, MuRIL-large, XLM-R-large and Twitter-XLM-R. Each was trained with 5-fold cross-validation, with duplicate posts kept in the same fold. A stacker combines them, using separate weights for Bangla-script and Latin-script posts.

## What's in this repo

- `notebooks/`: training and experiment notebooks
- `submission/`: the final submission packages, with steps to reproduce them in [`shobdojal_submission/README.md`](submission/shobdojal_submission/README.md)
- `reports/`: [finale slides](reports/Shobdojal-Finale-deck.pptx), project overview, results and figures
- `docs/index.html`: a beginner's guide to how the model works

The competition data files are not included, because the rules don't allow sharing the dataset.
