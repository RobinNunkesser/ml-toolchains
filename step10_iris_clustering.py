"""Step 10: Iris clustering comparison (manual baseline, sklearn, nuget-ai, ML.NET KMeans)."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[3]
NUGET_CLUSTERING_PROJECT = (
    ROOT
    / "artifacts"
    / "assessment"
    / "restaurant-toolchains"
    / "dotnet-iris-nuget-ai-clustering-eval"
    / "NugetAiIrisClusteringEval.csproj"
)
MLNET_CLUSTERING_PROJECT = (
    ROOT
    / "artifacts"
    / "assessment"
    / "restaurant-toolchains"
    / "dotnet-iris-mlnet-clustering-eval"
    / "MlnetKMeansIrisEval.csproj"
)


def _write_csv(path: Path, X, y) -> None:
    lines = []
    for row, label in zip(X, y):
        values = ",".join(f"{float(value):.6f}" for value in row)
        lines.append(f"{values},{label}")
    path.write_text("\n".join(lines), encoding="utf-8")


def _purity_score(y_true, cluster_labels) -> float:
    y_true = np.asarray(y_true)
    cluster_labels = np.asarray(cluster_labels)
    correct = 0
    for cluster_id in np.unique(cluster_labels):
        cluster_truth = y_true[cluster_labels == cluster_id]
        if cluster_truth.size == 0:
            continue
        _, counts = np.unique(cluster_truth, return_counts=True)
        correct += int(counts.max())
    return float(correct / len(y_true))


def _cluster_metrics(X, y_true, labels) -> dict[str, float]:
    return {
        "silhouette": float(silhouette_score(X, labels)),
        "purity": _purity_score(y_true, labels),
    }


def _manual_kmeans_labels(X, n_clusters: int = 3, max_iter: int = 100, seed: int = 42):
    rng = np.random.default_rng(seed)
    centroids = X[rng.choice(len(X), size=n_clusters, replace=False)].copy()
    labels = np.zeros(len(X), dtype=int)

    for _ in range(max_iter):
        distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = distances.argmin(axis=1)

        if np.array_equal(labels, new_labels):
            break

        labels = new_labels
        new_centroids = centroids.copy()
        for cluster_id in range(n_clusters):
            members = X[labels == cluster_id]
            if len(members) > 0:
                new_centroids[cluster_id] = members.mean(axis=0)
        centroids = new_centroids

    return labels


def _load_labels(path: Path) -> np.ndarray:
    return np.asarray([int(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()])


def _evaluate_nuget_ai(X, y_true):
    with tempfile.TemporaryDirectory(prefix="iris-clustering-nuget-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_csv = tmp_path / "iris_clustering.csv"
        output_labels = tmp_path / "nuget_labels.txt"
        _write_csv(input_csv, X, y_true)

        subprocess.run(
            [
                "dotnet",
                "run",
                "--project",
                str(NUGET_CLUSTERING_PROJECT),
                "--",
                str(input_csv),
                str(output_labels),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )

        labels = _load_labels(output_labels)

    return _cluster_metrics(X, y_true, labels)


def _evaluate_mlnet(X, y_true):
    with tempfile.TemporaryDirectory(prefix="iris-clustering-mlnet-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_csv = tmp_path / "iris_clustering.csv"
        output_labels = tmp_path / "mlnet_labels.txt"
        _write_csv(input_csv, X, y_true)

        subprocess.run(
            [
                "dotnet",
                "run",
                "--project",
                str(MLNET_CLUSTERING_PROJECT),
                "--",
                str(input_csv),
                str(output_labels),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )

        labels = _load_labels(output_labels)

    return _cluster_metrics(X, y_true, labels)


def evaluate_iris_clustering() -> dict[str, dict[str, float] | str]:
    iris = load_iris(as_frame=True)
    X = iris.data.to_numpy(dtype=float)
    y = np.asarray([iris.target_names[int(label)] for label in iris.target])

    manual_labels = _manual_kmeans_labels(X)
    sklearn_labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X)

    return {
        "dataset": "iris",
        "task": "cluster 150 flowers with 4 numeric features",
        "setup": "full dataset, k=3, random_state/seed=42",
        "manual_baseline": _cluster_metrics(X, y, manual_labels),
        "sklearn_kmeans": _cluster_metrics(X, y, sklearn_labels),
        "nuget_ai_kmeans": _evaluate_nuget_ai(X, y),
        "mlnet_kmeans": _evaluate_mlnet(X, y),
    }


if __name__ == "__main__":
    result = evaluate_iris_clustering()
    out_file = ROOT / "artifacts" / "assessment" / "restaurant-toolchains" / "iris_clustering_metrics.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))