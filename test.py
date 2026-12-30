"""End-to-end verification for the Wine Quality Prediction project.

Run from anywhere inside the repository with the local Python 3.15.3:

    python test.py

Checks:
  * notebook structure, saved outputs, and top-to-bottom execution
  * data loading/cleaning, EDA charts, train/test split, scaling
  * classification and regression comparisons, selection rules, metric consistency
  * saved joblib artifacts, example prediction, input validation, conclusion
  * standalone Colab-style run in an empty folder using the GitHub data fallback

Exit code 0 means every check passed.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NOTEBOOK_PATH = ROOT / "wine_quality_prediction.ipynb"
MODEL_DIR = ROOT / "models"
ARTIFACTS = {
    "classifier": "best_classifier.joblib",
    "regressor": "best_regressor.joblib",
    "scaler": "scaler.joblib",
}

EXPECTED_FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
EXPECTED_COLUMNS = EXPECTED_FEATURES + ["quality", "wine_type"]
EXPECTED_MODEL_FEATURES = EXPECTED_FEATURES + ["wine_type"]

RAW_ROWS = 6497
RAW_DUPLICATES = 1177
CLEAN_ROWS = 5320
RED_ROWS = 1359
WHITE_ROWS = 3961
GOOD_ROWS = 1009
TRAIN_ROWS = 4256
TEST_ROWS = 1064
MIN_CHARTS = 10

CLF_MODELS = {
    "Logistic Regression": "scaled",
    "KNN": "scaled",
    "SVM (RBF)": "scaled",
    "Decision Tree": "raw",
    "Random Forest": "raw",
    "Gradient Boosting": "raw",
    "XGBoost": "raw",
}
REG_MODELS = {
    "Linear Regression": "scaled",
    "KNN": "scaled",
    "SVR (RBF)": "scaled",
    "Decision Tree": "raw",
    "Random Forest": "raw",
    "Gradient Boosting": "raw",
    "XGBoost": "raw",
}

BEST_F1_FLOOR = 0.45
BEST_AUC_FLOOR = 0.75
BEST_R2_FLOOR = 0.30
BEST_RMSE_CEILING = 0.80
BEST_MAE_CEILING = 0.70

results: list[tuple[str, bool]] = []


def record(name: str, passed: bool, detail: str = "") -> bool:
    status = "PASS" if passed else "FAIL"
    line = f"[{status}] {name}"
    if detail:
        line += f" - {detail}"
    print(line, flush=True)
    results.append((name, bool(passed)))
    return bool(passed)


def group(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def summarize() -> int:
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    failed = [name for name, ok in results if not ok]
    print("\n" + "=" * 72)
    if failed:
        print(f"CHECKS FAILED: {passed}/{total} passed; {len(failed)} failed")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"ALL CHECKS PASSED: {total}/{total} - project is release-ready")
    return 0


def tail(text: str, chars: int = 1200) -> str:
    text = (text or "").strip()
    return text[-chars:] if len(text) > chars else text


def positive_scores(model, features):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features))[:, 1]
    return np.asarray(model.decision_function(features))


# --------------------------------------------------------------------- data
def check_data(ns: dict) -> None:
    value = ns.get

    record("RANDOM_STATE == 42", value("RANDOM_STATE") == 42, repr(value("RANDOM_STATE")))
    record("TEST_SIZE == 0.2", value("TEST_SIZE") == 0.2, repr(value("TEST_SIZE")))
    record(
        "GOOD_QUALITY_THRESHOLD == 7",
        value("GOOD_QUALITY_THRESHOLD") == 7,
        repr(value("GOOD_QUALITY_THRESHOLD")),
    )

    pd = value("pd")
    raw_df, df = value("raw_df"), value("df")

    raw_ok = (
        raw_df is not None
        and raw_df.shape == (RAW_ROWS, 13)
        and list(raw_df.columns) == EXPECTED_COLUMNS
        and int(raw_df.isna().sum().sum()) == 0
        and raw_df["wine_type"].value_counts().to_dict() == {"white": 4898, "red": 1599}
        and int(raw_df.duplicated().sum()) == RAW_DUPLICATES
    )
    raw_detail = (
        f"shape={raw_df.shape}, missing={int(raw_df.isna().sum().sum())}, "
        f"duplicates={int(raw_df.duplicated().sum())}"
        if raw_df is not None else "raw_df missing"
    )
    record("raw data combined correctly (red 1,599 + white 4,898 = 6,497 rows)", raw_ok, raw_detail)

    clean_ok = (
        df is not None
        and df.shape == (CLEAN_ROWS, 13)
        and list(df.columns) == EXPECTED_COLUMNS
        and int(df.duplicated().sum()) == 0
        and int((df["wine_type"] == 0).sum()) == RED_ROWS
        and int((df["wine_type"] == 1).sum()) == WHITE_ROWS
    )
    clean_detail = (
        f"shape={df.shape}, duplicates={int(df.duplicated().sum())}, "
        f"red={(df['wine_type'] == 0).sum()}, white={(df['wine_type'] == 1).sum()}"
        if df is not None else "df missing"
    )
    record("duplicates removed and wine_type encoded (5,320 rows: 1,359 red / 3,961 white)", clean_ok, clean_detail)

    feature_cols = value("FEATURE_COLS")
    target_col = value("TARGET_COL")
    X, y_reg, y_cls = value("X"), value("y_reg"), value("y_cls")

    features_ok = (
        feature_cols == EXPECTED_MODEL_FEATURES
        and target_col == "quality"
        and X is not None
        and X.shape == (CLEAN_ROWS, len(EXPECTED_MODEL_FEATURES))
        and list(X.columns) == EXPECTED_MODEL_FEATURES
        and int(X.isna().sum().sum()) == 0
    )
    record(
        "feature matrix X has 12 columns (11 physicochemical + wine_type)",
        features_ok,
        f"cols={feature_cols}" if feature_cols is not None else "FEATURE_COLS missing",
    )

    targets_ok = (
        y_reg is not None
        and y_cls is not None
        and len(y_reg) == CLEAN_ROWS
        and len(y_cls) == CLEAN_ROWS
        and set(pd.unique(y_cls)) == {0, 1}
        and int(y_cls.sum()) == GOOD_ROWS
        and y_cls.equals((y_reg >= 7).astype(int))
    )
    record(
        "classification target is quality >= 7 (1,009 good / 4,311 not good)",
        targets_ok,
        f"good={int(y_cls.sum()) if y_cls is not None else 'n/a'}",
    )

    split_names = ["X_train", "X_test", "y_train_reg", "y_test_reg", "y_train_cls", "y_test_cls"]
    split_ok = all(value(name) is not None for name in split_names)
    split_detail = "missing split variables"
    if split_ok:
        X_train, X_test = value("X_train"), value("X_test")
        y_train_reg, y_test_reg = value("y_train_reg"), value("y_test_reg")
        y_train_cls, y_test_cls = value("y_train_cls"), value("y_test_cls")

        shapes_ok = (
            X_train.shape == (TRAIN_ROWS, len(EXPECTED_MODEL_FEATURES))
            and X_test.shape == (TEST_ROWS, len(EXPECTED_MODEL_FEATURES))
            and list(X_train.columns) == EXPECTED_MODEL_FEATURES
            and list(X_test.columns) == EXPECTED_MODEL_FEATURES
        )
        no_overlap = X_train.index.intersection(X_test.index).empty
        covers_all = len(X_train) + len(X_test) == CLEAN_ROWS
        targets_aligned = all(
            target.index.equals(feature.index) and len(target) == len(feature)
            for feature, target in [
                (X_train, y_train_reg), (X_test, y_test_reg),
                (X_train, y_train_cls), (X_test, y_test_cls),
            ]
        )
        positive_total = int(y_train_cls.sum() + y_test_cls.sum())
        rate_gap = abs(float(y_train_cls.mean()) - float(y_test_cls.mean()))
        no_missing = int(X_train.isna().sum().sum() + X_test.isna().sum().sum()) == 0

        split_ok = all([
            shapes_ok, no_overlap, covers_all, targets_aligned,
            positive_total == GOOD_ROWS, rate_gap < 0.01, no_missing,
        ])
        split_detail = (
            f"train={X_train.shape}, test={X_test.shape}, overlap={len(X_train.index.intersection(X_test.index))}, "
            f"positive rate gap={rate_gap:.4f}, positives kept={positive_total}/{GOOD_ROWS}"
        )
    record("80/20 stratified split (4,256 train / 1,064 test, no overlap, same good-wine share)", split_ok, split_detail)

    scaler = value("scaler")
    X_train_scaled, X_test_scaled = value("X_train_scaled"), value("X_test_scaled")
    scaling_ok = all(v is not None for v in [scaler, X_train_scaled, X_test_scaled, value("X_train"), value("X_test")])
    scaling_detail = "scaling variables missing"
    if scaling_ok:
        X_train, X_test = value("X_train"), value("X_test")

        shapes_ok = (
            X_train_scaled.shape == X_train.shape
            and X_test_scaled.shape == X_test.shape
            and list(X_train_scaled.columns) == EXPECTED_MODEL_FEATURES
            and list(X_test_scaled.columns) == EXPECTED_MODEL_FEATURES
            and X_train_scaled.index.equals(X_train.index)
            and X_test_scaled.index.equals(X_test.index)
        )
        train_means_zero = bool(np.allclose(X_train_scaled.mean(axis=0).values, 0.0, atol=1e-8))
        train_stds_one = bool(np.allclose(X_train_scaled.std(axis=0, ddof=0).values, 1.0, atol=1e-6))
        scaler_on_train = bool(
            np.allclose(scaler.mean_, X_train.mean(axis=0).values)
            and np.allclose(scaler.var_, X_train.var(axis=0, ddof=0).values)
        )
        not_full_data = bool(not np.allclose(scaler.mean_, X.mean(axis=0).values))
        test_transformed_not_refit = bool(
            np.allclose(X_test_scaled.values, np.asarray(scaler.transform(X_test)))
        )

        scaling_ok = all([
            shapes_ok, train_means_zero, train_stds_one,
            scaler_on_train, not_full_data, test_transformed_not_refit,
        ])
        std_range = (
            float(X_train_scaled.std(axis=0, ddof=0).min()),
            float(X_train_scaled.std(axis=0, ddof=0).max()),
        )
        scaling_detail = (
            f"train mean max abs={float(np.abs(X_train_scaled.mean(axis=0)).max()):.2e}, "
            f"train std range=({std_range[0]:.4f}, {std_range[1]:.4f}), "
            f"scaler fit on train only={scaler_on_train and not_full_data}, "
            f"test transformed with train scaler={test_transformed_not_refit}"
        )
    record("StandardScaler fitted on training data only (no leakage)", scaling_ok, scaling_detail)


# ------------------------------------------------------------------- models
def check_models(ns: dict) -> None:
    value = ns.get
    pd = value("pd")
    X_train, X_test = value("X_train"), value("X_test")
    X_train_scaled, X_test_scaled = value("X_train_scaled"), value("X_test_scaled")
    y_test_cls, y_test_reg = value("y_test_cls"), value("y_test_reg")

    prep_ok = (
        value("df") is not None
        and len(value("df")) == CLEAN_ROWS
        and X_train is not None and X_train.shape == (TRAIN_ROWS, 12)
        and X_test is not None and X_test.shape == (TEST_ROWS, 12)
        and X_train_scaled is not None and X_train_scaled.shape == (TRAIN_ROWS, 12)
        and X_test_scaled is not None and X_test_scaled.shape == (TEST_ROWS, 12)
        and y_test_cls is not None and len(y_test_cls) == TEST_ROWS
        and y_test_reg is not None and len(y_test_reg) == TEST_ROWS
    )
    record(
        "prepared data feeds the models correctly (5,320 rows; 4,256/1,064 split; raw + scaled features)",
        prep_ok,
        "expected shapes present" if prep_ok else "preprocessing variables missing or changed",
    )
    if not prep_ok:
        return

    xgb_installed = importlib.util.find_spec("xgboost") is not None

    # ------------------------------------------------------- classification
    clf_results = value("clf_results")
    clf_table_ok = isinstance(clf_results, pd.DataFrame)
    expected_clf_models = {k for k in CLF_MODELS if k != "XGBoost" or xgb_installed}
    if clf_table_ok:
        required = {"Features", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"}
        missing_cols = sorted(required - set(clf_results.columns))
        missing_models = sorted(expected_clf_models - set(clf_results.index))
        extra_models = sorted(set(clf_results.index) - expected_clf_models)
        present_cols = list(required & set(clf_results.columns))
        no_nan = not bool(clf_results[present_cols].isna().any().any()) if present_cols else False
        clf_table_ok = not missing_cols and not missing_models and not extra_models and no_nan
        detail = (
            f"models={len(clf_results)}"
            if clf_table_ok
            else f"missing cols={missing_cols}, missing models={missing_models}, extra models={extra_models}, has NaN={not no_nan}"
        )
    else:
        detail = "clf_results missing or not a DataFrame"
    record("classification table has every required model and metric column", clf_table_ok, detail)

    clf_models = value("clf_models")
    clf_values_ok = False
    clf_detail = "clf_results missing"
    if clf_table_ok:
        metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
        values = clf_results[metric_cols].to_numpy(dtype=float)
        in_range = bool(np.all(values >= 0.0) and np.all(values <= 1.0))
        p = clf_results["Precision"].to_numpy(dtype=float)
        r = clf_results["Recall"].to_numpy(dtype=float)
        f1 = clf_results["F1"].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            expected_f1 = np.where(p + r > 0, 2 * p * r / (p + r), 0.0)
        f1_consistent = bool(np.allclose(f1, expected_f1, atol=1e-6))
        feature_map_ok = all(
            clf_results.loc[name, "Features"] == feature_set
            for name, feature_set in CLF_MODELS.items()
            if name in clf_results.index
        )
        accuracy_ok = bool(np.all(clf_results["Accuracy"].to_numpy(dtype=float) > 0.5))
        clf_values_ok = all([in_range, f1_consistent, feature_map_ok, accuracy_ok])
        clf_detail = (
            f"metrics in [0,1]={in_range}, F1=2PR/(P+R)={f1_consistent}, "
            f"feature sets match={feature_map_ok}, accuracy > 0.5={accuracy_ok}"
        )
    record("classification metrics are valid (in range, F1 = harmonic mean of precision/recall)", clf_values_ok, clf_detail)

    if clf_table_ok:
        clf_f1 = clf_results["F1"].to_numpy(dtype=float)
        clf_auc = clf_results["ROC-AUC"].to_numpy(dtype=float)
        f1_desc = bool(np.all(np.diff(clf_f1) <= 1e-12))
        tie_ok = bool(np.all((np.abs(np.diff(clf_f1)) > 1e-12) | (np.diff(clf_auc) <= 1e-12)))
        record(
            "classification table sorted by F1 (ROC-AUC tie-break) and best_clf is the top row",
            f1_desc and tie_ok and value("best_clf_name") == clf_results.index[0],
            f"top={clf_results.index[0]}, best_clf_name={value('best_clf_name')!r}, F1 descending={f1_desc}, tie-break={tie_ok}",
        )
    else:
        record("classification table sorted by F1 (ROC-AUC tie-break) and best_clf is the top row", False, "clf_results missing")

    clf_models_ok = (
        isinstance(clf_models, dict)
        and clf_table_ok
        and set(clf_models) == set(clf_results.index)
        and value("best_clf") is clf_models.get(value("best_clf_name"))
    )
    if clf_models_ok:
        fitted_checks = []
        for name, model in clf_models.items():
            feature_set = CLF_MODELS[name]
            sample = (X_test_scaled if feature_set == "scaled" else X_test).iloc[:5]
            try:
                fitted_checks.append(len(model.predict(sample)) == 5)
            except Exception:
                fitted_checks.append(False)
        clf_models_ok = all(fitted_checks)
        clf_models_detail = f"{sum(fitted_checks)}/{len(fitted_checks)} models predict on test features"
    else:
        clf_models_detail = "clf_models missing, incomplete, or best_clf is not the top model"
    record("all classification models are fitted and best_clf matches the top table row", clf_models_ok, clf_models_detail)

    clf_best_ok = False
    clf_best_detail = "clf outputs missing"
    if clf_table_ok and clf_models_ok:
        best_name = value("best_clf_name")
        best_model = value("best_clf")
        best_pred = value("best_clf_pred")
        best_score = value("best_clf_score")
        feature_set = clf_results.loc[best_name, "Features"]
        X_te = X_test_scaled if feature_set == "scaled" else X_test
        try:
            pred = np.asarray(best_model.predict(X_te))
            score = positive_scores(best_model, X_te)
            from sklearn.metrics import (
                accuracy_score,
                average_precision_score,
                f1_score,
                precision_score,
                recall_score,
                roc_auc_score,
            )

            recomputed = {
                "Accuracy": accuracy_score(y_test_cls, pred),
                "Precision": precision_score(y_test_cls, pred),
                "Recall": recall_score(y_test_cls, pred),
                "F1": f1_score(y_test_cls, pred),
                "ROC-AUC": roc_auc_score(y_test_cls, score),
                "PR-AUC": average_precision_score(y_test_cls, score),
            }
            row = clf_results.loc[best_name]
            table_match = all(abs(float(row[col]) - float(recomputed[col])) < 1e-9 for col in recomputed)
            if best_pred is None or best_score is None:
                stored_match = False
            else:
                stored_metrics = {
                    "Accuracy": accuracy_score(y_test_cls, best_pred),
                    "Precision": precision_score(y_test_cls, best_pred),
                    "Recall": recall_score(y_test_cls, best_pred),
                    "F1": f1_score(y_test_cls, best_pred),
                    "ROC-AUC": roc_auc_score(y_test_cls, best_score),
                    "PR-AUC": average_precision_score(y_test_cls, best_score),
                }
                stored_match = all(
                    abs(float(row[col]) - float(stored_metrics[col])) < 1e-9 for col in stored_metrics
                )
            stored_pred_ok = (
                best_pred is not None
                and best_score is not None
                and len(best_pred) == TEST_ROWS
                and len(best_score) == TEST_ROWS
                and set(np.unique(best_pred)) <= {0, 1}
                and np.array_equal(pred, np.asarray(best_pred))
                and np.allclose(score, np.asarray(best_score))
            )
            clf_best_ok = table_match and stored_match and stored_pred_ok
            clf_best_detail = (
                f"{best_name}: " + ", ".join(f"{k}={v:.3f}" for k, v in recomputed.items())
                + f", stored predictions match={stored_pred_ok}"
            )
        except Exception as error:
            clf_best_detail = f"could not recompute best classifier metrics: {error!r}"
    record("best classifier predictions and reported metrics match the fitted model", clf_best_ok, clf_best_detail)

    if clf_table_ok:
        best_f1 = float(clf_results["F1"].max())
        best_auc = float(clf_results["ROC-AUC"].max())
        min_auc = float(clf_results["ROC-AUC"].min())
        clf_floor_ok = best_f1 >= BEST_F1_FLOOR and best_auc >= BEST_AUC_FLOOR and min_auc > 0.5
        record(
            f"classification performance floors met (best F1 >= {BEST_F1_FLOOR}, best ROC-AUC >= {BEST_AUC_FLOOR}, every model AUC > 0.5)",
            clf_floor_ok,
            f"best F1={best_f1:.3f}, best ROC-AUC={best_auc:.3f}, lowest model AUC={min_auc:.3f}",
        )
    else:
        record(
            f"classification performance floors met (best F1 >= {BEST_F1_FLOOR}, best ROC-AUC >= {BEST_AUC_FLOOR}, every model AUC > 0.5)",
            False,
            "clf_results missing",
        )

    # ------------------------------------------------------------ regression
    reg_results = value("reg_results")
    reg_table_ok = isinstance(reg_results, pd.DataFrame)
    expected_reg_models = {k for k in REG_MODELS if k != "XGBoost" or xgb_installed}
    if reg_table_ok:
        required = {"Features", "MAE", "RMSE", "R2"}
        missing_cols = sorted(required - set(reg_results.columns))
        missing_models = sorted(expected_reg_models - set(reg_results.index))
        extra_models = sorted(set(reg_results.index) - expected_reg_models)
        present_cols = list(required & set(reg_results.columns))
        no_nan = not bool(reg_results[present_cols].isna().any().any()) if present_cols else False
        reg_table_ok = not missing_cols and not missing_models and not extra_models and no_nan
        detail = (
            f"models={len(reg_results)}"
            if reg_table_ok
            else f"missing cols={missing_cols}, missing models={missing_models}, extra models={extra_models}, has NaN={not no_nan}"
        )
    else:
        detail = "reg_results missing or not a DataFrame"
    record("regression table has every required model and metric column", reg_table_ok, detail)

    reg_models = value("reg_models")
    reg_values_ok = False
    reg_detail = "reg_results missing"
    if reg_table_ok:
        mae = reg_results["MAE"].to_numpy(dtype=float)
        rmse = reg_results["RMSE"].to_numpy(dtype=float)
        r2 = reg_results["R2"].to_numpy(dtype=float)
        non_negative = bool(np.all(mae >= 0) and np.all(rmse >= 0))
        rmse_ge_mae = bool(np.all(rmse >= mae - 1e-9))
        r2_valid = bool(np.all(r2 <= 1.0 + 1e-9) and np.all(r2 > -5.0))
        feature_map_ok = all(
            reg_results.loc[name, "Features"] == feature_set
            for name, feature_set in REG_MODELS.items()
            if name in reg_results.index
        )
        reg_values_ok = all([non_negative, rmse_ge_mae, r2_valid, feature_map_ok])
        reg_detail = (
            f"MAE/RMSE >= 0={non_negative}, RMSE >= MAE={rmse_ge_mae}, "
            f"R2 <= 1={r2_valid}, feature sets match={feature_map_ok}"
        )
    record("regression metrics are valid (MAE/RMSE >= 0, RMSE >= MAE, R2 <= 1)", reg_values_ok, reg_detail)

    if reg_table_ok:
        reg_r2 = reg_results["R2"].to_numpy(dtype=float)
        reg_rmse = reg_results["RMSE"].to_numpy(dtype=float)
        r2_desc = bool(np.all(np.diff(reg_r2) <= 1e-12))
        tie_ok = bool(np.all((np.abs(np.diff(reg_r2)) > 1e-12) | (np.diff(reg_rmse) >= -1e-12)))
        record(
            "regression table sorted by R2 (RMSE tie-break) and best_reg is the top row",
            r2_desc and tie_ok and value("best_reg_name") == reg_results.index[0],
            f"top={reg_results.index[0]}, best_reg_name={value('best_reg_name')!r}, R2 descending={r2_desc}, tie-break={tie_ok}",
        )
    else:
        record("regression table sorted by R2 (RMSE tie-break) and best_reg is the top row", False, "reg_results missing")

    reg_models_ok = (
        isinstance(reg_models, dict)
        and reg_table_ok
        and set(reg_models) == set(reg_results.index)
        and value("best_reg") is reg_models.get(value("best_reg_name"))
    )
    if reg_models_ok:
        fitted_checks = []
        for name, model in reg_models.items():
            feature_set = REG_MODELS[name]
            sample = (X_test_scaled if feature_set == "scaled" else X_test).iloc[:5]
            try:
                fitted_checks.append(len(model.predict(sample)) == 5)
            except Exception:
                fitted_checks.append(False)
        reg_models_ok = all(fitted_checks)
        reg_models_detail = f"{sum(fitted_checks)}/{len(fitted_checks)} models predict on test features"
    else:
        reg_models_detail = "reg_models missing, incomplete, or best_reg is not the top model"
    record("all regression models are fitted and best_reg matches the top table row", reg_models_ok, reg_models_detail)

    reg_best_ok = False
    reg_best_detail = "reg outputs missing"
    if reg_table_ok and reg_models_ok:
        best_name = value("best_reg_name")
        best_model = value("best_reg")
        best_pred = value("best_reg_pred")
        best_res = value("best_reg_residuals")
        feature_set = reg_results.loc[best_name, "Features"]
        X_te = X_test_scaled if feature_set == "scaled" else X_test
        try:
            pred = np.asarray(best_model.predict(X_te), dtype=float)
            from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

            recomputed = {
                "MAE": mean_absolute_error(y_test_reg, pred),
                "RMSE": float(np.sqrt(mean_squared_error(y_test_reg, pred))),
                "R2": r2_score(y_test_reg, pred),
            }
            row = reg_results.loc[best_name]
            table_match = all(abs(float(row[col]) - float(recomputed[col])) < 1e-9 for col in recomputed)
            stored_pred_ok = (
                best_pred is not None
                and best_res is not None
                and len(best_pred) == TEST_ROWS
                and len(best_res) == TEST_ROWS
                and np.all(np.isfinite(np.asarray(best_pred, dtype=float)))
                and np.array_equal(pred, np.asarray(best_pred, dtype=float))
                and np.allclose(np.asarray(best_res, dtype=float), y_test_reg.to_numpy() - pred)
            )
            reg_best_ok = table_match and stored_pred_ok
            reg_best_detail = (
                f"{best_name}: " + ", ".join(f"{k}={v:.3f}" for k, v in recomputed.items())
                + f", stored predictions/residuals match={stored_pred_ok}"
            )
        except Exception as error:
            reg_best_detail = f"could not recompute best regressor metrics: {error!r}"
    record("best regressor predictions, residuals, and reported metrics match the fitted model", reg_best_ok, reg_best_detail)

    if reg_table_ok:
        best_r2 = float(reg_results["R2"].max())
        best_rmse = float(reg_results.loc[reg_results["R2"].idxmax(), "RMSE"])
        best_mae = float(reg_results["MAE"].min())
        reg_floor_ok = (
            best_r2 >= BEST_R2_FLOOR
            and best_rmse <= BEST_RMSE_CEILING
            and best_mae <= BEST_MAE_CEILING
        )
        record(
            f"regression performance floors met (best R2 >= {BEST_R2_FLOOR}, RMSE <= {BEST_RMSE_CEILING}, MAE <= {BEST_MAE_CEILING})",
            reg_floor_ok,
            f"best R2={best_r2:.3f}, RMSE at best R2={best_rmse:.3f}, lowest MAE={best_mae:.3f}",
        )
    else:
        record(
            f"regression performance floors met (best R2 >= {BEST_R2_FLOOR}, RMSE <= {BEST_RMSE_CEILING}, MAE <= {BEST_MAE_CEILING})",
            False,
            "reg_results missing",
        )

    # --------------------------------------------------------------- xgboost
    xgb_flag = bool(value("XGB_AVAILABLE"))
    xgb_ok = xgb_flag == xgb_installed
    if xgb_installed:
        xgb_ok = xgb_ok and clf_table_ok and reg_table_ok and "XGBoost" in clf_results.index and "XGBoost" in reg_results.index
    else:
        xgb_ok = xgb_ok and clf_table_ok and reg_table_ok and "XGBoost" not in clf_results.index and "XGBoost" not in reg_results.index
    record(
        "XGBoost availability flag matches the environment and the comparison tables",
        xgb_ok,
        f"installed={xgb_installed}, XGB_AVAILABLE={xgb_flag}",
    )

    # ------------------------------------------------ cross-validation summaries
    def cv_summary_ok(summary, metrics):
        return (
            isinstance(summary, pd.DataFrame)
            and {"Mean", "Std"} <= set(summary.columns)
            and set(metrics) <= set(summary.index)
            and np.isfinite(summary.loc[metrics, ["Mean", "Std"]].to_numpy(dtype=float)).all()
        )

    cv_clf = value("cv_clf_summary")
    clf_cv_metrics = ["Accuracy", "F1", "ROC-AUC", "PR-AUC"]
    clf_cv_ok = cv_summary_ok(cv_clf, clf_cv_metrics)
    if clf_cv_ok:
        means = cv_clf.loc[clf_cv_metrics, "Mean"].to_numpy(dtype=float)
        stds = cv_clf.loc[clf_cv_metrics, "Std"].to_numpy(dtype=float)
        clf_cv_ok = bool(np.all(means >= 0.0) and np.all(means <= 1.0) and np.all(stds >= 0.0))
        clf_cv_detail = ", ".join(
            f"{metric}={cv_clf.loc[metric, 'Mean']:.3f}+/-{cv_clf.loc[metric, 'Std']:.3f}"
            for metric in ["F1", "ROC-AUC", "PR-AUC"]
        )
    else:
        clf_cv_detail = "cv_clf_summary missing or invalid"
    record(
        "5-fold CV summary for the best classifier is valid (Accuracy, F1, ROC-AUC, PR-AUC)",
        clf_cv_ok,
        clf_cv_detail,
    )

    cv_reg = value("cv_reg_summary")
    reg_cv_metrics = ["MAE", "RMSE", "R2"]
    reg_cv_ok = cv_summary_ok(cv_reg, reg_cv_metrics)
    if reg_cv_ok:
        means = cv_reg.loc[reg_cv_metrics, "Mean"].to_numpy(dtype=float)
        stds = cv_reg.loc[reg_cv_metrics, "Std"].to_numpy(dtype=float)
        reg_cv_ok = bool(
            means[0] >= 0.0 and means[1] >= 0.0 and means[2] <= 1.0
            and np.all(stds >= 0.0)
        )
        reg_cv_detail = ", ".join(
            f"{metric}={cv_reg.loc[metric, 'Mean']:.3f}+/-{cv_reg.loc[metric, 'Std']:.3f}"
            for metric in reg_cv_metrics
        )
    else:
        reg_cv_detail = "cv_reg_summary missing or invalid"
    record(
        "5-fold CV summary for the best regressor is valid (MAE, RMSE, R2)",
        reg_cv_ok,
        reg_cv_detail,
    )


# ------------------------------------- artifacts, example prediction, conclusion
def check_artifacts(ns: dict, markdown_cells: list[str]) -> None:
    value = ns.get
    pd = value("pd")

    required_names = [
        "clf_results", "reg_results", "best_clf_name", "best_reg_name",
        "best_clf_feature_set", "best_reg_feature_set", "best_clf_pred",
        "best_clf_score", "best_reg_pred", "scaler", "X_train", "X_test",
        "X_test_scaled", "y_test_reg", "numeric_features", "FEATURE_COLS",
        "predict_wine_quality", "example_wine", "prediction", "X_test",
    ]
    missing_names = [name for name in required_names if ns.get(name) is None]
    state_ok = (
        not missing_names
        and len(value("clf_results")) >= 6
        and len(value("reg_results")) >= 6
        and value("best_clf_feature_set") in {"raw", "scaled"}
        and value("best_reg_feature_set") in {"raw", "scaled"}
    )
    record(
        "model state is ready for saving and prediction",
        state_ok,
        ", ".join(missing_names) if missing_names else (
            f"best classifier={value('best_clf_name')} ({value('best_clf_feature_set')}), "
            f"best regressor={value('best_reg_name')} ({value('best_reg_feature_set')})"
        ),
    )
    if not state_ok:
        return

    # ------------------------------------------------------ artifact files
    artifact_paths = {kind: MODEL_DIR / filename for kind, filename in ARTIFACTS.items()}
    missing_files = [str(path.relative_to(ROOT)) for path in artifact_paths.values() if not path.is_file()]
    zero_files = [
        path.name for path in artifact_paths.values()
        if path.is_file() and path.stat().st_size == 0
    ]
    files_ok = not missing_files and not zero_files
    size_detail = (
        ", ".join(f"{path.name}={path.stat().st_size / 1024:.1f} KB" for path in artifact_paths.values())
        if files_ok else f"missing={missing_files}, empty={zero_files}"
    )
    record("saved artifacts exist in models/ (classifier, regressor, scaler)", files_ok, size_detail)

    artifact_clf = artifact_reg = artifact_scaler = None
    if files_ok:
        try:
            import joblib

            artifact_clf = joblib.load(artifact_paths["classifier"])
            artifact_reg = joblib.load(artifact_paths["regressor"])
            artifact_scaler = joblib.load(artifact_paths["scaler"])
            loaded_ok = all(
                hasattr(obj, method)
                for obj, method in [
                    (artifact_clf, "predict"),
                    (artifact_reg, "predict"),
                    (artifact_scaler, "transform"),
                ]
            )
            load_detail = (
                f"classifier={type(artifact_clf).__name__}, regressor={type(artifact_reg).__name__}, "
                f"scaler={type(artifact_scaler).__name__}"
            )
        except Exception as error:
            loaded_ok = False
            load_detail = f"joblib.load failed: {error!r}"
        record("all artifacts load with joblib into usable objects", loaded_ok, load_detail)

    artifacts_predict_ok = False
    if artifact_clf is not None:
        try:
            clf_features = value("best_clf_feature_set")
            reg_features = value("best_reg_feature_set")
            X_te_clf = value("X_test_scaled") if clf_features == "scaled" else value("X_test")
            X_te_reg = value("X_test_scaled") if reg_features == "scaled" else value("X_test")

            clf_pred = np.asarray(artifact_clf.predict(X_te_clf))
            stored_clf_pred = np.asarray(value("best_clf_pred"))
            if hasattr(artifact_clf, "predict_proba"):
                clf_score = np.asarray(artifact_clf.predict_proba(X_te_clf))[:, 1]
            else:
                clf_score = np.asarray(artifact_clf.decision_function(X_te_clf))
            stored_clf_score = np.asarray(value("best_clf_score"))

            reg_pred = np.asarray(artifact_reg.predict(X_te_reg), dtype=float)
            stored_reg_pred = np.asarray(value("best_reg_pred"), dtype=float)

            clf_ok = len(clf_pred) == TEST_ROWS and np.array_equal(clf_pred, stored_clf_pred)
            score_ok = np.allclose(clf_score, stored_clf_score, atol=1e-12)
            reg_ok = len(reg_pred) == TEST_ROWS and np.allclose(reg_pred, stored_reg_pred, atol=1e-12)

            artifacts_predict_ok = clf_ok and score_ok and reg_ok
            detail = f"classifier preds match={clf_ok}, scores match={score_ok}, regressor preds match={reg_ok}"
        except Exception as error:
            detail = f"prediction comparison failed: {error!r}"
        record("saved classifier and regressor reproduce the best-model test predictions", artifacts_predict_ok, detail)

    if artifact_scaler is not None:
        try:
            mean_ok = bool(np.allclose(artifact_scaler.mean_, value("scaler").mean_))
            var_ok = bool(np.allclose(artifact_scaler.var_, value("scaler").var_))
            transform_ok = bool(
                np.allclose(
                    np.asarray(artifact_scaler.transform(value("X_test"))),
                    value("X_test_scaled").to_numpy(),
                )
            )
            scaler_artifact_ok = mean_ok and var_ok and transform_ok
            detail = f"means match={mean_ok}, variances match={var_ok}, X_test transform matches={transform_ok}"
        except Exception as error:
            scaler_artifact_ok = False
            detail = f"scaler comparison failed: {error!r}"
        record("saved scaler matches the training scaler (no refit, correct transform)", scaler_artifact_ok, detail)

    # --------------------------------------------------- example prediction
    predict_fn = value("predict_wine_quality")
    example_wine = value("example_wine")
    example_pred = value("prediction")
    numeric_features = value("numeric_features")
    feature_cols = value("FEATURE_COLS")
    helper_ok = callable(predict_fn)
    record("predict_wine_quality helper is defined", helper_ok, type(predict_fn).__name__ if predict_fn else "missing")

    example_input_ok = (
        isinstance(example_wine, dict)
        and set(example_wine) == set(numeric_features) | {"wine_type"}
        and str(example_wine.get("wine_type", "")).lower() in {"red", "white"}
        and all(isinstance(example_wine[key], (int, float)) for key in numeric_features)
    )
    record(
        "example_wine contains all 11 features plus a valid wine_type",
        example_input_ok,
        f"keys={len(example_wine) if isinstance(example_wine, dict) else 'n/a'}",
    )

    example_output_ok = (
        isinstance(example_pred, dict)
        and set(example_pred) == {"label", "probability_good", "predicted_quality"}
        and example_pred["label"] in {"good", "not good"}
        and 0.0 <= float(example_pred["probability_good"]) <= 1.0
        and np.isfinite(float(example_pred["predicted_quality"]))
        and 0.0 <= float(example_pred["predicted_quality"]) <= 10.0
    )
    if example_output_ok:
        example_output_detail = (
            f"label={example_pred['label']}, probability_good={float(example_pred['probability_good']):.3f}, "
            f"predicted_quality={float(example_pred['predicted_quality']):.2f}"
        )
    else:
        example_output_detail = f"unexpected prediction object: {example_pred!r}"
    record(
        "example prediction returns a valid label, probability in [0,1], and quality score",
        example_output_ok,
        example_output_detail,
    )

    artifacts_ready = artifact_clf is not None and artifact_reg is not None and artifact_scaler is not None

    def expected_prediction(features: dict) -> dict:
        wine_type = str(features["wine_type"]).strip().lower()
        sample = pd.DataFrame(
            [
                {
                    **{col: float(features[col]) for col in numeric_features},
                    "wine_type": 0 if wine_type == "red" else 1,
                }
            ],
            columns=feature_cols,
        )
        clf_features = value("best_clf_feature_set")
        reg_features = value("best_reg_feature_set")
        row_clf = (
            pd.DataFrame(artifact_scaler.transform(sample), columns=feature_cols)
            if clf_features == "scaled" else sample
        )
        row_reg = (
            pd.DataFrame(artifact_scaler.transform(sample), columns=feature_cols)
            if reg_features == "scaled" else sample
        )
        pred_class = int(artifact_clf.predict(row_clf)[0])
        if hasattr(artifact_clf, "predict_proba"):
            prob = float(artifact_clf.predict_proba(row_clf)[0, 1])
        else:
            margin = float(artifact_clf.decision_function(row_clf)[0])
            prob = float(1.0 / (1.0 + np.exp(-margin)))
        quality = float(artifact_reg.predict(row_reg)[0])
        return {
            "label": "good" if pred_class == 1 else "not good",
            "probability_good": prob,
            "predicted_quality": quality,
        }

    def same_prediction(got: dict, expected: dict) -> bool:
        return (
            got.get("label") == expected["label"]
            and abs(float(got.get("probability_good", np.nan)) - expected["probability_good"]) < 1e-9
            and abs(float(got.get("predicted_quality", np.nan)) - expected["predicted_quality"]) < 1e-9
        )

    if helper_ok and artifacts_ready and example_input_ok and example_output_ok:
        try:
            expected_example = expected_prediction(example_wine)
            example_matches = same_prediction(example_pred, expected_example)
            detail = (
                f"matches saved artifacts={example_matches} "
                f"(expected {expected_example['label']}, {expected_example['probability_good']:.3f}, "
                f"{expected_example['predicted_quality']:.2f})"
            )
        except Exception as error:
            example_matches = False
            detail = f"recomputation failed: {error!r}"
    else:
        example_matches = False
        detail = "helper or artifacts not ready"
    record("example prediction matches the saved artifacts", example_matches, detail)

    if helper_ok and artifacts_ready and example_input_ok:
        try:
            parts = []
            arbitrary_ok = True
            for code, name in [(0, "red"), (1, "white")]:
                subset = value("X_test")[value("X_test")["wine_type"] == code]
                row = subset.iloc[0]
                features = {col: float(row[col]) for col in numeric_features}
                features["wine_type"] = name
                got = predict_fn(features)
                expected = expected_prediction(features)
                ok = (
                    isinstance(got, dict)
                    and set(got) == {"label", "probability_good", "predicted_quality"}
                    and same_prediction(got, expected)
                )
                arbitrary_ok = arbitrary_ok and ok
                parts.append(f"{name}: ok={ok}")
            detail = "; ".join(parts)
        except Exception as error:
            arbitrary_ok = False
            detail = f"helper call failed: {error!r}"
    else:
        arbitrary_ok = False
        detail = "helper or artifacts not ready"
    record("predict_wine_quality works for real test wines of both types", arbitrary_ok, detail)

    if helper_ok and example_input_ok:
        def raises_value_error(features: dict) -> bool:
            try:
                predict_fn(features)
                return False
            except ValueError:
                return True

        missing_feature = {key: val for key, val in example_wine.items() if key != "alcohol"}
        bad_type = dict(example_wine)
        bad_type["wine_type"] = "rose"
        missing_ok = raises_value_error(missing_feature)
        type_ok = raises_value_error(bad_type)
        validation_ok = missing_ok and type_ok
        validation_detail = f"missing feature raises ValueError={missing_ok}, bad wine_type raises ValueError={type_ok}"
    else:
        validation_ok = False
        validation_detail = "helper or example input not available"
    record("predict_wine_quality rejects missing features and unknown wine types", validation_ok, validation_detail)

    # --------------------------------------------------------------- conclusion
    conclusion_text = ""
    for text in markdown_cells:
        match = re.search(r"^#{1,6}\s+.*conclusion.*$", text, flags=re.IGNORECASE | re.MULTILINE)
        if match:
            conclusion_text = text[match.start():]
            break
    if conclusion_text:
        lower = conclusion_text.lower()
        has_findings = "key findings" in lower or "finding" in lower
        has_limitations = "limitation" in lower
        has_best_clf = str(value("best_clf_name")) in conclusion_text
        has_best_reg = str(value("best_reg_name")) in conclusion_text
        has_artifacts = "models/" in conclusion_text or "joblib" in lower
        conclusion_ok = (
            len(conclusion_text) >= 400
            and has_findings and has_limitations
            and has_best_clf and has_best_reg and has_artifacts
        )
        conclusion_detail = (
            f"{len(conclusion_text)} chars, findings={has_findings}, best_clf named={has_best_clf}, "
            f"best_reg named={has_best_reg}, limitations={has_limitations}, artifacts={has_artifacts}"
        )
    else:
        conclusion_ok = False
        conclusion_detail = "no conclusion heading found"
    record(
        "conclusion covers key findings, both best models, limitations, and reusable artifacts",
        conclusion_ok,
        conclusion_detail,
    )


# ------------------------------------------------- standalone Colab-style run
STANDALONE_RUNNER = r'''
import contextlib
import io
import json
import sys
import traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat

notebook = sys.argv[1]
nb = nbformat.read(notebook, as_version=4)
cells = [cell.source for cell in nb.cells if cell.cell_type == "code"]

shown = []


def counting_show(*args, **kwargs):
    shown.append(1)
    plt.close("all")


plt.show = counting_show

namespace = {"__name__": "__main__"}
buffer = io.StringIO()
error = None
try:
    with contextlib.redirect_stdout(buffer):
        for index, source in enumerate(cells, start=1):
            exec(compile(source, f"<notebook cell {index}>", "exec"), namespace)
except Exception:
    error = traceback.format_exc()

result = {"images": len(shown), "error": error, "stdout": buffer.getvalue()}
sys.stdout.write("__RESULT_BEGIN__" + json.dumps(result) + "__RESULT_END__\n")
'''


def check_standalone() -> None:
    if not record("repo notebook exists for standalone test", NOTEBOOK_PATH.is_file(), NOTEBOOK_PATH.name):
        return

    temp_dir = tempfile.mkdtemp(prefix="wine_standalone_")
    try:
        shutil.copy2(NOTEBOOK_PATH, os.path.join(temp_dir, NOTEBOOK_PATH.name))
        initial_files = sorted(os.listdir(temp_dir))
        record(
            "standalone folder starts empty (notebook only, no data/ or models/)",
            initial_files == [NOTEBOOK_PATH.name],
            ", ".join(initial_files),
        )

        cmd = [sys.executable, "-c", STANDALONE_RUNNER, NOTEBOOK_PATH.name]
        started = time.perf_counter()
        proc = None
        result = None
        try:
            proc = subprocess.run(
                cmd,
                cwd=temp_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
            elapsed = time.perf_counter() - started
            marker = re.search(r"__RESULT_BEGIN__(.*?)__RESULT_END__", proc.stdout, flags=re.DOTALL)
            if proc.returncode == 0 and marker:
                try:
                    result = json.loads(marker.group(1))
                except Exception:
                    result = None
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - started

        executed_ok = result is not None and result.get("error") is None
        if executed_ok:
            exec_detail = f"completed in {elapsed:.1f}s"
        elif result is not None and result.get("error"):
            exec_detail = "execution raised: " + result["error"].strip().splitlines()[-1]
        else:
            exec_detail = f"runner failed after {elapsed:.1f}s"

        record("standalone notebook executes top-to-bottom in an empty folder", executed_ok, exec_detail)
        if not executed_ok:
            if result is not None and result.get("error"):
                print(result["error"])
            if proc is not None and proc.stderr.strip():
                print("--- stderr (tail) ---")
                print(tail(proc.stderr))
            record(f"standalone run output integrity (no errors, all {MIN_CHARTS} charts)", False, "execution failed")
            record("standalone run uses GitHub data fallback and creates full outputs", False, "execution failed")
            return

        stdout_text = result.get("stdout", "")
        image_count = int(result.get("images", 0))
        output_ok = image_count >= MIN_CHARTS
        record(
            f"standalone run output integrity (no errors, all {MIN_CHARTS} charts)",
            output_ok,
            f"errors=[], images={image_count}",
        )

        failed_downloads = [
            filename
            for filename in ["winequality-red.csv", "winequality-white.csv"]
            if f"downloaded from https://raw.githubusercontent.com/debangshuc/wine-quality-prediction/main/data/{filename}"
            not in stdout_text
        ]
        shape_markers = ["Red wines:   1,599 rows", "White wines: 4,898 rows", "Combined:    6,497 rows"]
        missing_shapes = [marker for marker in shape_markers if marker not in stdout_text]
        required_markers = [
            "Best classifier:",
            "Best regressor:",
            "Saved model artifacts:",
            "Prediction from the saved artifacts:",
        ]
        missing_markers = [marker for marker in required_markers if marker not in stdout_text]

        downloaded_data = (
            sorted(os.listdir(os.path.join(temp_dir, "data")))
            if os.path.isdir(os.path.join(temp_dir, "data")) else []
        )
        required_files = [
            os.path.join(temp_dir, "data", "winequality-red.csv"),
            os.path.join(temp_dir, "data", "winequality-white.csv"),
            os.path.join(temp_dir, "models", "best_classifier.joblib"),
            os.path.join(temp_dir, "models", "best_regressor.joblib"),
            os.path.join(temp_dir, "models", "scaler.joblib"),
        ]
        missing_files = [
            os.path.relpath(path, temp_dir).replace("\\", "/")
            for path in required_files
            if not (os.path.isfile(path) and os.path.getsize(path) > 0)
        ]

        fallback_ok = not any([failed_downloads, missing_shapes, missing_markers, missing_files])
        fallback_detail = (
            f"downloaded {downloaded_data}, data + 3 model artifacts created"
            if fallback_ok
            else f"missing downloads={failed_downloads}, missing shapes={missing_shapes}, "
                 f"missing markers={missing_markers}, missing files={missing_files}"
        )
        record("standalone run uses GitHub data fallback and creates full outputs", fallback_ok, fallback_detail)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ----------------------------------------------------------------------- main
def execute_notebook(code_cells: list[str]) -> tuple[dict, int, str | None, float]:
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    shown_figures: list[int] = []

    def counting_show(*args, **kwargs):
        shown_figures.append(len(shown_figures) + 1)
        plt.close("all")

    plt.show = counting_show

    namespace: dict = {"__name__": "__main__"}
    started = time.perf_counter()
    exec_error = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for index, source in enumerate(code_cells, start=1):
                code = compile(source, f"<notebook code cell {index}>", "exec")
                exec(code, namespace)
    except Exception:
        exec_error = traceback.format_exc()
    return namespace, len(shown_figures), exec_error, time.perf_counter() - started


def main() -> int:
    os.chdir(ROOT)

    group("Environment & notebook structure")
    version = ".".join(str(part) for part in sys.version_info[:3])
    record(
        "interpreter is Python 3.15.x",
        sys.version_info[:2] == (3, 15),
        f"running on Python {version} ({sys.executable})",
    )

    if not record("notebook file exists", NOTEBOOK_PATH.is_file(), NOTEBOOK_PATH.name):
        return summarize()

    try:
        import nbformat

        nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
        nbformat.validate(nb)
        record("notebook is valid nbformat v4", True, f"{len(nb.cells)} cells")
    except Exception as error:
        record("notebook is valid nbformat v4", False, repr(error))
        return summarize()

    markdown_cells = [c.source for c in nb.cells if c.cell_type == "markdown"]
    code_cells = [c.source for c in nb.cells if c.cell_type == "code"]

    headings: list[tuple[int, str]] = []
    for cell_index, text in enumerate(markdown_cells):
        for heading in re.findall(r"^#{1,6}\s+(.+)$", text, flags=re.MULTILINE):
            headings.append((cell_index, heading))

    section_patterns = [
        ("setup", r"setup"),
        ("load data", r"load\s+data"),
        ("eda", r"exploratory\s+data\s+analysis"),
        ("preprocessing", r"preprocessing"),
        ("classification", r"classification"),
        ("regression", r"regression"),
        ("save models", r"save\s+models"),
        ("example prediction", r"example\s+prediction"),
        ("conclusion", r"conclusion"),
    ]
    positions: dict[str, int] = {}
    for name, pattern in section_patterns:
        index = next(
            (i for i, (_, heading) in enumerate(headings) if re.search(pattern, heading, flags=re.IGNORECASE)),
            None,
        )
        if index is not None:
            positions[name] = index
    missing_sections = [name for name, _ in section_patterns if name not in positions]
    order_ok = not missing_sections and list(positions.values()) == sorted(positions.values())
    record(
        "all 9 sections present and ordered (setup ... conclusion)",
        not missing_sections and order_ok,
        "missing: " + ", ".join(missing_sections) if missing_sections else ", ".join(positions),
    )

    syntax_errors = []
    for index, source in enumerate(code_cells, start=1):
        try:
            ast.parse(source)
        except SyntaxError as error:
            syntax_errors.append(f"code cell {index}: {error}")
    record(
        "all code cells parse as Python",
        not syntax_errors,
        "; ".join(syntax_errors) if syntax_errors else f"{len(code_cells)} code cells",
    )

    saved_images = 0
    saved_errors = []
    for index, cell in enumerate(nb.cells, start=1):
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            if output.output_type == "error":
                saved_errors.append(f"cell {index}: {output.ename}")
            elif output.output_type in ("display_data", "execute_result"):
                if "image/png" in output.get("data", {}):
                    saved_images += 1
    record(
        "saved notebook contains no error outputs",
        not saved_errors,
        "; ".join(saved_errors) if saved_errors else "clean",
    )
    record(
        f"saved notebook contains all charts (>= {MIN_CHARTS} images)",
        saved_images >= MIN_CHARTS,
        f"{saved_images} image outputs",
    )

    if syntax_errors:
        return summarize()

    group("Notebook execution")
    namespace, figures_shown, exec_error, elapsed = execute_notebook(code_cells)
    record(
        "notebook executes top-to-bottom without errors",
        exec_error is None,
        f"{len(code_cells)} cells in {elapsed:.1f}s" if exec_error is None else "execution raised an exception",
    )
    if exec_error:
        print(exec_error)
        return summarize()
    record(
        f"notebook renders all charts (>= {MIN_CHARTS} figures)",
        figures_shown >= MIN_CHARTS,
        f"{figures_shown} figures shown",
    )

    group("Data, EDA & preprocessing")
    check_data(namespace)

    group("Classification & regression")
    check_models(namespace)

    group("Saved artifacts, example prediction & conclusion")
    check_artifacts(namespace, markdown_cells)

    group("Standalone Colab-style run")
    check_standalone()

    return summarize()


if __name__ == "__main__":
    sys.exit(main())
