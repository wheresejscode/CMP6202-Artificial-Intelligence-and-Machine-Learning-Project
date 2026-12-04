# CMP6202-Artificial-Intelligence-and-Machine-Learning-Project
# What makes a Steam game a hit? (CMP6202 individual project)

Predicts whether a synthetic Steam style game is a commercial hit (top 20% of revenue) from 15 launch features.

## Files
- `steam_hit_analysis.py` – the whole analysis: checks, EDA, models, tuning, evaluation and figures
- `steam_game_hits.csv` – dataset (Kaggle, vedauv, CC0 Public Domain). The data is synthetic.
- `requirements.txt` – Python libraries
- `figures/` – figures 1 to 8 used in the report (created when the script runs)

## How to run
1. `pip install -r requirements.txt`
2. Put `steam_game_hits.csv` next to the script
3. `python steam_hit_analysis.py`

It takes about two minutes and prints the numbers used in the report. Random seed is 42, so results repeat.

## What it does
1. Loads and checks the data, drops the outcome columns to avoid leakage
2. Stratified 80/20 train and test split (done before any exploration)
3. EDA on the training data only (charts and statistical tests)
4. Pipelines for logistic regression, decision tree, random forest and gradient boosting, tuned with 5 fold cross validation on PR AUC
5. Feature engineering test and a sensitivity test without the review scores
6. Final model chosen by cross validation, threshold chosen from out of fold training predictions, bootstrap intervals and permutation importance
