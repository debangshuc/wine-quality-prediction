"""Blocker for Milestone M4: saved models, example prediction, and conclusions.

Run from anywhere inside the repository:

    python checks/check_m4.py

The blocker statically validates the notebook, executes every code cell
top-to-bottom in a clean namespace, and verifies that:
  * all nine notebook sections are present and in order,
  * upstream M2/M3 state is still intact,
  * the three joblib artifacts exist in models/, load cleanly, and reproduce
    the reported test-set predictions and scaling,
  * the example prediction and `predict_wine_quality` helper work and match an
    independent recomputation from the freshly loaded artifacts (red + white),
  * invalid helper inputs raise ValueError,
  * the conclusion section covers key findings, best models, and limitations.

Exit code 0 means M4 (and therefore the full project notebook) is reached.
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
MODEL_DIR = ROOT / "models"
ARTIFACTS = {
    "classifier": "best_classifier.joblib",
    "regressor": "best_regressor.joblib",
    "scaler": "scaler.joblib",
}

MIN_SAVED_IMAGES = 9
MIN_FIGURES_SHOWN = 9
TEST_ROWS = 1064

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
        print(f"M4 BLOCKED: {passed}/{total} checks passed; {len(failed)} failed")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"M4 REACHED: all {total} checks passed")
    return 0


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
            (i for i, heading in headings if re.search(pattern, heading, flags=re.IGNORECASE)),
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
        f"saved notebook contains all charts (>= {MIN_SAVED_IMAGES} images)",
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
    _ = pd  # pandas is used through the notebook namespace

    # ----------------------------------------------- upstream state (M2 + M3)
    required_names = [
        "df", "X_train", "X_test", "X_train_scaled", "X_test_scaled",
        "clf_results", "reg_results", "best_clf_name", "best_reg_name",
        "best_clf", "best_reg", "best_clf_pred", "best_reg_pred",
        "best_clf_feature_set", "best_reg_feature_set", "scaler", "X_test",
        "numeric_features", "FEATURE_COLS", "y_test_cls", "y_test_reg",
    ]
    missing_names = [name for name in required_names if namespace.get(name) is None]
    upstream_ok = (
        not missing_names
        and len(value("df")) == 5320
        and value("X_train").shape == (4256, 12)
        and value("X_test").shape == (TEST_ROWS, 12)
        and value("X_test_scaled").shape == (TEST_ROWS, 12)
        and len(value("clf_results")) >= 6
        and len(value("reg_results")) >= 6
        and value("best_clf_name") == value("clf_results").index[0]
        and value("best_reg_name") == value("reg_results").index[0]
        and value("best_clf_feature_set") in {"raw", "scaled"}
        and value("best_reg_feature_set") in {"raw", "scaled"}
    )
    record(
        "upstream M2/M3 state intact (data split, comparison tables, best models)",
        upstream_ok,
        ", ".join(missing_names) if missing_names else (
            f"best classifier={value('best_clf_name')} ({value('best_clf_feature_set')}), "
            f"best regressor={value('best_reg_name')} ({value('best_reg_feature_set')})"
        ),
    )
    if not upstream_ok:
        return summarize()

    # -------------------------------------------------------------- artifact files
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
    load_detail = "files missing"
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

    # ------------------------------------------------- artifact reproduces models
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

    scaler_artifact_ok = False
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
            detail = f"scaler comparison failed: {error!r}"
        record("saved scaler matches the training scaler (no refit, correct transform)", scaler_artifact_ok, detail)

    # ----------------------------------------------------------- example prediction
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
    record("example_wine contains all 11 features plus a valid wine_type", example_input_ok, f"keys={len(example_wine) if isinstance(example_wine, dict) else 'n/a'}")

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
    record("example prediction returns a valid label, probability in [0,1], and quality score", example_output_ok, example_output_detail)

    # --------------------------------------- independent recomputation helper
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

    # --------------------------------------------- helper on real red/white wines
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
                ok = isinstance(got, dict) and set(got) == {"label", "probability_good", "predicted_quality"} and same_prediction(got, expected)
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

    # ---------------------------------------------------- helper input validation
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
            and has_findings and has_limitations and has_best_clf and has_best_reg and has_artifacts
        )
        conclusion_detail = (
            f"{len(conclusion_text)} chars, findings={has_findings}, best_clf named={has_best_clf}, "
            f"best_reg named={has_best_reg}, limitations={has_limitations}, artifacts={has_artifacts}"
        )
    else:
        conclusion_ok = False
        conclusion_detail = "no conclusion heading found"
    record("conclusion covers key findings, both best models, limitations, and reusable artifacts", conclusion_ok, conclusion_detail)

    return summarize()


if __name__ == "__main__":
    sys.exit(main())
