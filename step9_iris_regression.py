"""Step 9: Iris regression comparison (manual baseline, sklearn, nuget-ai, ML.NET OLS)."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[3]
NUGET_REGRESSION_PROJECT = (
    ROOT
    / "artifacts"
    / "assessment"
    / "restaurant-toolchains"
    / "dotnet-iris-nuget-ai-regression-eval"
    / "NugetAiIrisRegressionEval.csproj"
)
MLNET_REGRESSION_PROJECT = (
    ROOT
    / "artifacts"
    / "assessment"
    / "restaurant-toolchains"
    / "dotnet-iris-mlnet-regression-eval"
    / "MlnetOlsIrisRegressionEval.csproj"
)


def _regression_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _write_csv(path: Path, X, y) -> None:
    lines = [f"{float(x):.6f},{float(target):.6f}" for x, target in zip(X, y)]
    path.write_text("\n".join(lines), encoding="utf-8")


def _evaluate_manual_baseline(X_train, y_train, X_test, y_test):
    x_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    x_test = np.asarray(X_test, dtype=float)

    slope = np.cov(x_train, y_train, bias=True)[0, 1] / np.var(x_train)
    intercept = float(y_train.mean() - slope * x_train.mean())
    pred = intercept + slope * x_test
    return _regression_metrics(y_test, pred)


def _evaluate_sklearn(X_train, y_train, X_test, y_test):
    model = LinearRegression()
    model.fit(np.asarray(X_train).reshape(-1, 1), y_train)
    pred = model.predict(np.asarray(X_test).reshape(-1, 1))
    return _regression_metrics(y_test, pred)


def _parse_dotnet_metrics(text: str) -> dict[str, float]:
    match = re.search(
        r"rmse=(?P<rmse>[0-9.]+)\s+mae=(?P<mae>[0-9.]+)\s+r2=(?P<r2>-?[0-9.]+)",
        text,
    )
    if not match:
        raise RuntimeError(f"Unexpected evaluator output: {text}")
    return {
        "rmse": float(match.group("rmse")),
        "mae": float(match.group("mae")),
        "r2": float(match.group("r2")),
    }


def _evaluate_nuget_ai(X_train, y_train, X_test, y_test):
    with tempfile.TemporaryDirectory(prefix="iris-regression-nuget-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_csv = tmp_path / "iris_regression_train.csv"
        test_csv = tmp_path / "iris_regression_test.csv"
        _write_csv(train_csv, X_train, y_train)
        _write_csv(test_csv, X_test, y_test)

        completed = subprocess.run(
            [
                "dotnet",
                "run",
                "--project",
                str(NUGET_REGRESSION_PROJECT),
                "--",
                str(train_csv),
                str(test_csv),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )

    return _parse_dotnet_metrics(completed.stdout.strip())


def _evaluate_mlnet_ols(X_train, y_train, X_test, y_test):
    with tempfile.TemporaryDirectory(prefix="iris-regression-mlnet-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        train_csv = tmp_path / "iris_regression_train.csv"
        test_csv = tmp_path / "iris_regression_test.csv"
        _write_csv(train_csv, X_train, y_train)
        _write_csv(test_csv, X_test, y_test)

        completed = subprocess.run(
            [
                "dotnet",
                "run",
                "--project",
                str(MLNET_REGRESSION_PROJECT),
                "--",
                str(train_csv),
                str(test_csv),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )

    return _parse_dotnet_metrics(completed.stdout.strip())


def evaluate_iris_regression() -> dict[str, dict[str, float] | str]:
    iris = load_iris(as_frame=True)
    df = iris.frame

    X = df["sepal length (cm)"].to_numpy()
    y = df["petal length (cm)"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
    )

    return {
        "dataset": "iris",
        "task": "predict petal length from sepal length",
        "split": "train=70% / test=30% (random_state=42)",
        "manual_baseline": _evaluate_manual_baseline(X_train, y_train, X_test, y_test),
        "sklearn_linear_regression": _evaluate_sklearn(X_train, y_train, X_test, y_test),
        "nuget_ai_linear_regression": _evaluate_nuget_ai(X_train, y_train, X_test, y_test),
        "mlnet_ols": _evaluate_mlnet_ols(X_train, y_train, X_test, y_test),
    }


if __name__ == "__main__":
    result = evaluate_iris_regression()
    out_file = ROOT / "artifacts" / "assessment" / "restaurant-toolchains" / "iris_regression_metrics.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))