# Project State: Research Expo 2.0 Datathon

## Task
Harmful/toxic content detection (text classification) on a human-annotated
Bangla, English and Banglish social media dataset. Final round: 4 Oct 2026,
UAP Plaza, Dhaka. Team of 3 beginners. Goal: a solution that is both
explainable and high-scoring.

## Current phase
Preparing a reusable, config-driven pipeline on a public stand-in
Bangla/Banglish toxic-speech dataset. When the real dataset arrives, only
config.yaml should change, then re-run.

## Stages (each ends with a human approval gate)
1. Days 1-3: EDA, cleaning, stratified split, TF-IDF + logistic regression baseline
2. Days 4-8: multilingual transformer fine-tune (Kaggle GPU, run by one teammate)
3. Days 9-10: error analysis, final model, explainer, slides

## Deliverables
config.yaml, load.py, clean.py, split.py, baseline.py,
transformer_template.ipynb, evaluate.py, predict.py, RUNBOOK.md
(beginner-friendly)

## Rules for all agents
- Never print, log or commit API keys or .env files.
- Never commit dataset files (data/ stays out of git).
- Do not change files outside the assigned task.
- Stop and ask the human at every approval gate.
- Write code and docs a beginner can follow.
