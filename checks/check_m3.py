"""Blocker for Milestone M3: classification and regression model comparisons.

Run from anywhere inside the repository:

    python checks/check_m3.py

The blocker statically validates the notebook, executes every code cell
top-to-bottom in a clean namespace, and verifies that:
  * M2 preparation state is still intact,
  * every candidate classifier / regressor was trained on the right feature set,
  * classification metrics (accuracy, precision, recall, F1, ROC-AUC) and
    regression metrics (MAE, RMSE, R2) are valid and internally consistent,
  * tables are sorted by the documented selection rules (F1 for classification,
    R2 for regression, with ROC-AUC / RMSE as tie-breaks),
  * the selected best models reproduce their reported metrics,
  * performance floors are met (the models actually learned something),
  * evaluation charts are rendered and saved.

Exit code 0 means M3 is reached.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import io
import os
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "wine_quality_prediction.ipynb"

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

MIN_SAVED_IMAGES = 9   # 5 EDA charts + confusion matrix + ROC + 2 regression charts
MIN_FIGURES_SHOWN = 9
TEST_ROWS = 1064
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
    print(line)
    results.append((name, bool(passed)))
    return bool(passed)


def summarize() -> int:
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    failed = [name for name, ok in results if not ok]
    print("\n" + "=" * 72)
    if failed:
        print(f"M3 BLOCKED: {passed}/{total} checks passed; {len(failed)} failed")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"M3 REACHED: all {total} checks passed")
    return 0


def positive_scores(model, features):
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(features))[:, 1]
    return np.asarray(model.decision_function(features))


def main() -> int:
    os.chdir(ROOT)

    # ------------------------------------------------------------------ static
    if not record("notebook file exists", NOTEBOOK_PATH.is_file(), str(NOTEBOOK_PATH.relative_to(ROOT))):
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

    headings: list[str] = []
    for text in markdown_cells:
        headings.extend(re.findall(r"^#{1,6}\s+(.+)$", text, flags=re.MULTILINE))

    section_patterns = [
        ("setup", r"setup"),
        ("load data", r"load\s+data"),
        ("eda", r"exploratory\s+data\s+analysis"),
        ("preprocessing", r"preprocessing"),
        ("classification", r"classification"),
        ("regression", r"regression"),
    ]
    positions: dict[str, int] = {}
    for name, pattern in section_patterns:
        index = next(
            (i for i, heading in enumerate(headings) if re.search(pattern, heading, flags=re.IGNORECASE)),
            None,
        )
        if index is not None:
            positions[name] = index
    missing_sections = [name for name, _ in section_patterns if name not in positions]
    order_ok = not missing_sections and list(positions.values()) == sorted(positions.values())
    record(
        "sections present and ordered (setup, load data, EDA, preprocessing, classification, regression)",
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
        f"saved notebook contains all evaluation charts (>= {MIN_SAVED_IMAGES} images)",
        saved_images >= MIN_SAVED_IMAGES,
        f"{saved_images} image outputs",
    )

    if syntax_errors:
        return summarize()

    # --------------------------------------------------------------- execution
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib.pyplot as plt

    shown_figures: list[int] = []

    def counting_show(*args, **kwargs):
        shown_figures.append(len(shown_figures) + 1)
        plt.close("all")

    plt.show = counting_show

    namespace: dict = {"__name__": "__main__"}
    stdout_buffer = io.StringIO()
    started = time.perf_counter()
    exec_error = None
    try:
        with contextlib.redirect_stdout(stdout_buffer):
            for index, source in enumerate(code_cells, start=1):
                code = compile(source, f"<notebook code cell {index}>", "exec")
                exec(code, namespace)
    except Exception:
        exec_error = traceback.format_exc()
    elapsed = time.perf_counter() - started

    record(
        "notebook executes top-to-bottom without errors",
        exec_error is None,
        f"{len(code_cells)} cells in {elapsed:.1f}s" if exec_error is None else "execution raised an exception",
    )
    if exec_error:
        print(exec_error)
        return summarize()

    record(
        f"notebook renders all charts (>= {MIN_FIGURES_SHOWN} figures)",
        len(shown_figures) >= MIN_FIGURES_SHOWN,
        f"{len(shown_figures)} figures shown",
    )

    def value(name: str, default=None):
        return namespace.get(name, default)

    pd = value("pd")
    X_train, X_test = value("X_train"), value("X_test")
    X_train_scaled, X_test_scaled = value("X_train_scaled"), value("X_test_scaled")
    y_test_cls, y_test_reg = value("y_test_cls"), value("y_test_reg")

    # --------------------------------------------- M2 state still feeds the models
    prep_ok = (
        value("df") is not None
        and len(value("df")) == 5320
        and X_train is not None and X_train.shape == (4256, 12)
        and X_test is not None and X_test.shape == (TEST_ROWS, 12)
        and X_train_scaled is not None and X_train_scaled.shape == (4256, 12)
        and X_test_scaled is not None and X_test_scaled.shape == (TEST_ROWS, 12)
        and y_test_cls is not None and len(y_test_cls) == TEST_ROWS
        and y_test_reg is not None and len(y_test_reg) == TEST_ROWS
    )
    record(
        "M2 preparation state intact (5,320 rows; 4,256/1,064 split; raw + scaled features)",
        prep_ok,
        "expected shapes present" if prep_ok else "upstream M2 variables are missing or changed",
    )
    if not prep_ok:
        return summarize()

    xgb_installed = importlib.util.find_spec("xgboost") is not None

    # ======================================================= classification checks
    clf_results = value("clf_results")
    clf_table_ok = clf_results is not None and isinstance(clf_results, pd.DataFrame)
    if clf_table_ok:
        required_cols = {"Features", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"}
        expected_models = {k for k in CLF_MODELS if k != "XGBoost" or xgb_installed}
        missing_cols = sorted(required_cols - set(clf_results.columns))
        missing_models = sorted(expected_models - set(clf_results.index))
        extra_models = sorted(set(clf_results.index) - expected_models)
        no_nan = not bool(clf_results[list(required_cols & set(clf_results.columns))].isna().any().any())
        clf_table_ok = not missing_cols and not missing_models and not extra_models and no_nan
        detail = (
            f"models={len(clf_results)}"
            if clf_table_ok
            else f"missing cols={missing_cols}, missing models={missing_models}, extra models={extra_models}, has NaN={not no_nan}"
        )
    else:
        detail = "clf_results missing or not a DataFrame"
    record("classification results table has every required model and metric column", clf_table_ok, detail)

    clf_models = value("clf_models")
    clf_values_ok = False
    clf_detail = "clf_results missing"
    if clf_table_ok:
        metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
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

    clf_sorted_ok = False
    if clf_table_ok:
        clf_f1 = clf_results["F1"].to_numpy(dtype=float)
        clf_auc = clf_results["ROC-AUC"].to_numpy(dtype=float)
        f1_desc = bool(np.all(np.diff(clf_f1) <= 1e-12))
        tie_ok = bool(np.all((np.abs(np.diff(clf_f1)) > 1e-12) | (np.diff(clf_auc) <= 1e-12)))
        clf_sorted_ok = f1_desc and tie_ok
        record(
            "classification table sorted by F1 (ROC-AUC as tie-break) and best model is the top row",
            clf_sorted_ok and value("best_clf_name") == clf_results.index[0],
            f"top={clf_results.index[0]}, best_clf_name={value('best_clf_name')!r}, F1 descending={f1_desc}, tie-break={tie_ok}",
        )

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
    record("best classifier predictions and reported metrics are consistent with the fitted model", clf_best_ok, clf_best_detail)

    clf_floor_ok = False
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

    # ============================================================ regression checks
    reg_results = value("reg_results")
    reg_table_ok = reg_results is not None and isinstance(reg_results, pd.DataFrame)
    if reg_table_ok:
        required_cols = {"Features", "MAE", "RMSE", "R2"}
        expected_models = {k for k in REG_MODELS if k != "XGBoost" or xgb_installed}
        missing_cols = sorted(required_cols - set(reg_results.columns))
        missing_models = sorted(expected_models - set(reg_results.index))
        extra_models = sorted(set(reg_results.index) - expected_models)
        no_nan = not bool(reg_results[list(required_cols & set(reg_results.columns))].isna().any().any())
        reg_table_ok = not missing_cols and not missing_models and not extra_models and no_nan
        detail = (
            f"models={len(reg_results)}"
            if reg_table_ok
            else f"missing cols={missing_cols}, missing models={missing_models}, extra models={extra_models}, has NaN={not no_nan}"
        )
    else:
        detail = "reg_results missing or not a DataFrame"
    record("regression results table has every required model and metric column", reg_table_ok, detail)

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
            "regression table sorted by R2 (RMSE as tie-break) and best model is the top row",
            r2_desc and tie_ok and value("best_reg_name") == reg_results.index[0],
            f"top={reg_results.index[0]}, best_reg_name={value('best_reg_name')!r}, R2 descending={r2_desc}, tie-break={tie_ok}",
        )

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
    record("best regressor predictions, residuals, and reported metrics are consistent", reg_best_ok, reg_best_detail)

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

    # ================================================================ xgboost gate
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

    return summarize()


if __name__ == "__main__":
    sys.exit(main())
