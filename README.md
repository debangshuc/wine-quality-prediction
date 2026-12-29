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
- **Regression:** Linear Regression, KNN, SVM, Decision Tree, Random Forest, Gradient Boosting, XGBoost

## Repository structure
```
wine-quality-prediction/
├── README.md
├── data/
│   ├── winequality-red.csv         # 1,599 red wine samples
│   └── winequality-white.csv       # 4,898 white wine samples
├── wine_quality_prediction.ipynb   # main deliverable (M2 complete)
├── checks/
│   └── check_m2.py                 # blocker: verifies M2 is reached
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
```

| Milestone | Blocker | What it checks |
|---|---|---|
| M2 — setup, data loading, EDA, preprocessing | `checks/check_m2.py` | Notebook structure, top-to-bottom execution, data shapes, duplicate removal, stratified split, scaler fitted on train only, rendered charts |

## Status
- [x] Project setup, README and dataset
- [x] M2 — Notebook: setup, data loading, EDA, preprocessing (`checks/check_m2.py` passes, 17 checks)
- [ ] M3 — Notebook: classification & regression comparisons
- [ ] M4 — Notebook: model saving, example prediction, conclusion
- [ ] M5 — Full Colab run, README update, push
