# Wine Quality Prediction

Basic machine learning project that predicts wine quality from physicochemical lab measurements.

A single self-contained Google Colab notebook loads the UCI Wine Quality dataset (red + white), explores the data, trains and compares a few standard models for **binary classification** (good vs not-good) and **regression** (numeric quality score), saves the best models, and shows an example prediction.

## Dataset
- **Source:** [UCI Machine Learning Repository — Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) (Cortez et al., 2009)
- **Local copy:** included in the repository under [`data/`](data/) (`winequality-red.csv` and `winequality-white.csv`) so the exact dataset used is visible in the repo; the notebook loads these files directly
- **Samples:** 1,599 red + 4,898 white vinho verde wines
- **Features:** 11 physicochemical properties + wine type
- **Target:** `quality` score (3–9)
- **Classification label:** `good` if `quality >= 7`, else `not good`

## Models compared
- **Classification:** Logistic Regression, KNN, SVM (RBF), Decision Tree, Random Forest, Gradient Boosting, XGBoost
- **Regression:** Linear Regression, KNN, SVR (RBF), Decision Tree, Random Forest, Gradient Boosting, XGBoost
- Distance/margin-based models use scaled features; tree-based models use raw features

## Results (current run)
| Task | Best model (selection rule) | Key test metrics |
|---|---|---|
| Classification — good vs not good | **KNN** (best F1) | F1 **0.520** · ROC-AUC 0.813 · Accuracy 0.844 |
| Classification — ranking | **Random Forest** (best ROC-AUC) | ROC-AUC **0.870** |
| Regression — numeric quality | **Random Forest** (best R²) | R² **0.413** · RMSE 0.651 · MAE 0.504 |

With only ~19% of wines labeled "good", accuracy is misleading for classification: KNN has the best F1 (0.52) at the default threshold, while Random Forest ranks wines best (ROC-AUC 0.87). For regression, a single Decision Tree overfits (R² ≈ −0.25); the ensembles and SVR reach R² ≈ 0.39–0.41.

## Repository structure
```
wine-quality-prediction/
├── README.md
├── data/
│   ├── winequality-red.csv         # 1,599 red wine samples
│   └── winequality-white.csv       # 4,898 white wine samples
├── wine_quality_prediction.ipynb   # main deliverable (M2-M3 complete)
├── checks/
│   ├── check_m2.py                 # blocker: verifies M2 is reached
│   └── check_m3.py                 # blocker: verifies M3 is reached
├── models/                         # trained artifacts (generated, git-ignored)
└── .gitignore
```

## Run in Colab
Open `wine_quality_prediction.ipynb` in Google Colab and choose **Runtime → Run all** — no uploads or setup needed. The notebook loads the dataset from `data/` inside this repo; if it is opened as a standalone copy without the repo files, the loader downloads raw copies automatically.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/debangshuc/wine-quality-prediction/blob/main/wine_quality_prediction.ipynb)

## Milestone blockers
Each milestone has a blocker script that validates the notebook and exits non-zero if the milestone is not reached. Run locally from the repo root (requires the packages listed above):

```bash
python checks/check_m2.py
python checks/check_m3.py
```

| Milestone | Blocker | What it checks |
|---|---|---|
| M2 — setup, data loading, EDA, preprocessing | `checks/check_m2.py` | Notebook structure, top-to-bottom execution, data shapes, duplicate removal, stratified split, scaler fitted on train only, rendered charts |
| M3 — classification & regression comparisons | `checks/check_m3.py` | Section order, all models present and fitted on the right feature set, valid/consistent metric tables, correct F1/R² sorting and best-model selection, performance floors, XGBoost availability handling, evaluation charts |

## Status
- [x] Project setup, README and dataset
- [x] M2 — Notebook: setup, data loading, EDA, preprocessing (`checks/check_m2.py` passes, 17 checks)
- [x] M3 — Notebook: classification & regression comparisons (`checks/check_m3.py` passes, 22 checks)
- [ ] M4 — Notebook: model saving, example prediction, conclusion
- [ ] M5 — Full Colab run, README update, push
