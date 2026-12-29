"""Blocker for Milestone M2: notebook setup, data loading, EDA, and preprocessing.

Run from anywhere inside the repository:

    python checks/check_m2.py

The script performs static checks on the notebook, executes every code cell
top-to-bottom in a clean namespace, and asserts the expected data state
(6,497 raw rows -> 5,320 unique wines, 80/20 stratified split, scaler fitted on
the training set only, charts rendered). Exit code 0 means M2 is reached.
"""

from __future__ import annotations

import ast
import contextlib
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
MIN_CHARTS = 4

results: list[tuple[str, bool]] = []


def record(name: str, passed: bool, detail: str = "") -> bool:
    status = "PASS" if passed else "FAIL"
    line = f"[{status}] {name}"
    if detail:
        line += f" - {detail}"
    print(line)
    results.append((name, bool(passed)))
    return bool(passed)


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

    headings = []
    for text in markdown_cells:
        headings.extend(re.findall(r"^#{1,6}\s+(.+)$", text, flags=re.MULTILINE))

    required_sections = {
        "setup": r"setup",
        "load data": r"load\s+data",
        "exploratory data analysis": r"exploratory\s+data\s+analysis",
        "preprocessing": r"preprocessing",
    }
    missing_sections = [
        name for name, pattern in required_sections.items()
        if not any(re.search(pattern, heading, flags=re.IGNORECASE) for heading in headings)
    ]
    record(
        "required sections present (setup, load data, EDA, preprocessing)",
        not missing_sections,
        "missing: " + ", ".join(missing_sections) if missing_sections else f"{len(headings)} headings found",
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

    # Saved outputs should be present with charts so the notebook is presentable.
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
        f"saved notebook contains rendered charts (>= {MIN_CHARTS} images)",
        saved_images >= MIN_CHARTS,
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
        f"EDA renders at least {MIN_CHARTS} charts",
        len(shown_figures) >= MIN_CHARTS,
        f"{len(shown_figures)} figures shown",
    )

    def value(name: str, default=None):
        return namespace.get(name, default)

    # ---------------------------------------------------------------- constants
    record("RANDOM_STATE == 42", value("RANDOM_STATE") == 42, repr(value("RANDOM_STATE")))
    record("TEST_SIZE == 0.2", value("TEST_SIZE") == 0.2, repr(value("TEST_SIZE")))
    record("GOOD_QUALITY_THRESHOLD == 7", value("GOOD_QUALITY_THRESHOLD") == 7, repr(value("GOOD_QUALITY_THRESHOLD")))

    # --------------------------------------------------------------- data checks
    pd = value("pd")
    raw_df = value("raw_df")
    df = value("df")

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

    # ------------------------------------------------------- features and targets
    feature_cols = value("FEATURE_COLS")
    target_col = value("TARGET_COL")
    X = value("X")
    y_reg = value("y_reg")
    y_cls = value("y_cls")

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

    # -------------------------------------------------------------------- split
    split_names = [
        "X_train", "X_test", "y_train_reg", "y_test_reg", "y_train_cls", "y_test_cls",
    ]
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

        split_ok = all([shapes_ok, no_overlap, covers_all, targets_aligned, positive_total == GOOD_ROWS, rate_gap < 0.01, no_missing])
        split_detail = (
            f"train={X_train.shape}, test={X_test.shape}, overlap={len(X_train.index.intersection(X_test.index))}, "
            f"positive rate gap={rate_gap:.4f}, positives kept={positive_total}/{GOOD_ROWS}"
        )
    record("80/20 stratified split (4,256 train / 1,064 test, no overlap, same good-wine share)", split_ok, split_detail)

    # ------------------------------------------------------------------ scaling
    scaler = value("scaler")
    X_train_scaled = value("X_train_scaled")
    X_test_scaled = value("X_test_scaled")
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
        test_transformed_not_refit = bool(np.allclose(X_test_scaled.values, np.asarray(scaler.transform(X_test))))

        scaling_ok = all([
            shapes_ok, train_means_zero, train_stds_one,
            scaler_on_train, not_full_data, test_transformed_not_refit,
        ])
        train_std_range = (
            float(X_train_scaled.std(axis=0, ddof=0).min()),
            float(X_train_scaled.std(axis=0, ddof=0).max()),
        )
        scaling_detail = (
            f"train mean max abs={float(np.abs(X_train_scaled.mean(axis=0)).max()):.2e}, "
            f"train std range=({train_std_range[0]:.4f}, {train_std_range[1]:.4f}), "
            f"scaler fit on train only={scaler_on_train and not_full_data}, "
            f"test transformed with train scaler={test_transformed_not_refit}"
        )
    record("StandardScaler fitted on training data only (no leakage)", scaling_ok, scaling_detail)

    return summarize()


def summarize() -> int:
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    failed = [name for name, ok in results if not ok]
    print("\n" + "=" * 72)
    if failed:
        print(f"M2 BLOCKED: {passed}/{total} checks passed; {len(failed)} failed")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"M2 REACHED: all {total} checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
