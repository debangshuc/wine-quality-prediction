"""Blocker for Milestone M5: final release verification.

Run from anywhere inside the repository with the upgraded local Python:

    python checks/check_m5.py

Steps:
  1. Verify the interpreter is Python 3.15.x (the upgraded local toolchain).
  2. Run the M2, M3, and M4 blockers in fresh subprocesses with the same
     interpreter and require all of them to exit 0.
  3. Colab-style standalone test: copy ONLY the notebook into an empty temp
     directory (no data/ folder, no checks/, no models/) and execute it
     top-to-bottom. It must download the bundled dataset from the raw GitHub
     fallback URLs, complete without errors, render all 9 charts, and create
     the dataset cache plus the three model artifacts.
  4. Clean up the temp directory.

Exit code 0 means M5 is reached and the project is release-ready.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import nbformat  # noqa: E402

PYTHON = sys.executable
NOTEBOOK_NAME = "wine_quality_prediction.ipynb"
EXPECTED_PYTHON = (3, 15)
MIN_IMAGES = 9

results: list[tuple[str, bool]] = []


def record(name: str, passed: bool, detail: str = "") -> bool:
    status = "PASS" if passed else "FAIL"
    line = f"[{status}] {name}"
    if detail:
        line += f" - {detail}"
    print(line, flush=True)
    results.append((name, bool(passed)))
    return bool(passed)


def summarize() -> int:
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    failed = [name for name, ok in results if not ok]
    print("\n" + "=" * 72)
    if failed:
        print(f"M5 BLOCKED: {passed}/{total} checks passed; {len(failed)} failed")
        for name in failed:
            print(f"  - {name}")
        return 1
    print(f"M5 REACHED: all {total} checks passed - project is release-ready")
    return 0


def tail(text: str, chars: int = 1200) -> str:
    text = (text or "").strip()
    return text[-chars:] if len(text) > chars else text


def run_blocker(script_name: str, label: str, timeout: int = 900) -> bool:
    script = os.path.join(ROOT, "checks", script_name)
    if not os.path.isfile(script):
        return record(f"{label} blocker passes", False, f"{script_name} not found")

    started = time.perf_counter()
    try:
        proc = subprocess.run(
            [PYTHON, script],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return record(f"{label} blocker passes", False, f"timed out after {timeout}s")
    elapsed = time.perf_counter() - started

    if proc.returncode != 0:
        print(f"--- {script_name} output (tail) ---")
        print(tail(proc.stdout))
        if proc.stderr.strip():
            print("--- stderr (tail) ---")
            print(tail(proc.stderr))
        return record(f"{label} blocker passes", False, f"exit code {proc.returncode} after {elapsed:.1f}s")

    summary_line = ""
    for line in proc.stdout.splitlines():
        if line.strip().startswith(f"{label} REACHED"):
            summary_line = line.strip()
    return record(f"{label} blocker passes", True, f"{summary_line or 'exit code 0'} ({elapsed:.1f}s)")


def main() -> int:
    os.chdir(ROOT)

    # ------------------------------------------------------------ 1. toolchain
    version = ".".join(str(part) for part in sys.version_info[:3])
    record(
        "local interpreter is Python 3.15.x",
        sys.version_info[:2] == EXPECTED_PYTHON,
        f"running on Python {version} ({PYTHON})",
    )

    # ------------------------------------------------- 2. existing blockers pass
    blockers_ok = True
    blockers_ok &= run_blocker("check_m2.py", "M2")
    blockers_ok &= run_blocker("check_m3.py", "M3")
    blockers_ok &= run_blocker("check_m4.py", "M4")
    if not blockers_ok:
        return summarize()

    # ------------------------------------- 3. Colab-style standalone execution
    notebook_src = os.path.join(ROOT, NOTEBOOK_NAME)
    if not record("repo notebook exists for standalone test", os.path.isfile(notebook_src), NOTEBOOK_NAME):
        return summarize()

    temp_dir = tempfile.mkdtemp(prefix="wine_colab_standalone_")
    standalone_ok = False
    try:
        shutil.copy2(notebook_src, os.path.join(temp_dir, NOTEBOOK_NAME))
        before_has_data = os.path.exists(os.path.join(temp_dir, "data"))
        record(
            "standalone folder starts empty (no data/, checks/, or models/)",
            not before_has_data and sorted(os.listdir(temp_dir)) == [NOTEBOOK_NAME],
            ", ".join(sorted(os.listdir(temp_dir))),
        )

        cmd = [
            PYTHON,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            NOTEBOOK_NAME,
            "--ExecutePreprocessor.timeout=600",
            "--ExecutePreprocessor.startup_timeout=240",
        ]
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=temp_dir,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1200,
            )
            elapsed = time.perf_counter() - started
            executed_ok = proc.returncode == 0
            detail = f"nbconvert exit {proc.returncode} in {elapsed:.1f}s"
        except subprocess.TimeoutExpired:
            executed_ok = False
            detail = "nbconvert timed out after 1200s"
            proc = None

        record("standalone notebook executes top-to-bottom (Colab-style folder)", executed_ok, detail)
        if not executed_ok and proc is not None:
            print("--- nbconvert stderr (tail) ---")
            print(tail(proc.stderr))
            print("--- nbconvert stdout (tail) ---")
            print(tail(proc.stdout))

        # Inspect the executed standalone notebook and generated files.
        executed_path = os.path.join(temp_dir, NOTEBOOK_NAME)
        nb = nbformat.read(executed_path, as_version=4)
        error_outputs = []
        image_count = 0
        stdout_text_parts = []
        for index, cell in enumerate(nb.cells, start=1):
            if cell.cell_type != "code":
                continue
            for output in cell.get("outputs", []):
                if output.output_type == "error":
                    error_outputs.append(f"cell {index}: {output.ename}")
                elif output.output_type in ("display_data", "execute_result"):
                    if "image/png" in output.get("data", {}):
                        image_count += 1
                elif output.output_type == "stream" and output.name == "stdout":
                    stdout_text_parts.append(output.text)
        stdout_text = "\n".join(stdout_text_parts)

        failed_downloads = [
            filename
            for filename in ["winequality-red.csv", "winequality-white.csv"]
            if f"downloaded from https://raw.githubusercontent.com/debangshuc/wine-quality-prediction/main/data/{filename}"
            not in stdout_text
        ]
        shape_markers = ["Red wines:   1,599 rows", "White wines: 4,898 rows", "Combined:    6,497 rows"]
        missing_shapes = [marker for marker in shape_markers if marker not in stdout_text]
        required_output_markers = [
            "Best classifier:",
            "Best regressor:",
            "Saved model artifacts:",
            "Prediction from the saved artifacts:",
        ]
        missing_markers = [marker for marker in required_output_markers if marker not in stdout_text]

        downloaded_data = sorted(os.listdir(os.path.join(temp_dir, "data"))) if os.path.isdir(os.path.join(temp_dir, "data")) else []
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

        checks = {
            "no error outputs": not error_outputs,
            "all charts rendered": image_count >= MIN_IMAGES,
            "dataset downloaded via GitHub fallback": not failed_downloads,
            "expected data shapes printed": not missing_shapes,
            "key result markers present": not missing_markers,
            "data and model artifacts created": not missing_files,
        }
        standalone_ok = all(checks.values())
        failed_labels = [label for label, ok in checks.items() if not ok]
        if standalone_ok:
            detail = (
                f"{image_count} images, downloaded {downloaded_data}, "
                f"models created: {len(required_files) - 2} artifacts"
            )
        else:
            detail = (
                f"failed: {', '.join(failed_labels)}; errors={error_outputs}, images={image_count}, "
                f"missing downloads={failed_downloads}, missing shapes={missing_shapes}, "
                f"missing markers={missing_markers}, missing files={missing_files}"
            )
        record("standalone run uses GitHub data fallback and produces full results", standalone_ok, detail)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    return summarize()


if __name__ == "__main__":
    sys.exit(main())
