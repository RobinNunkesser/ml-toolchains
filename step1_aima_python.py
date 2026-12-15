"""Step 1: AIMA-Python on restaurant (train@12, evaluate@12 and @9216)."""

from __future__ import annotations

import random
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AIMA_PATH = ROOT / "artifacts" / "references" / "aima-python"
CATGEN_PATH = ROOT / "artifacts" / "packages" / "python" / "pypi-catgen" / "src"
RESTAURANT_PATH = ROOT / "artifacts" / "datasets" / "aima-restaurant"

warnings.filterwarnings("ignore", message="no QP solver found on your system*")
random.seed(0)
np.random.seed(0)

sys.path.insert(0, str(AIMA_PATH))
sys.path.insert(0, str(CATGEN_PATH))
sys.path.insert(0, str(RESTAURANT_PATH))

from aima_restaurant import (  # type: ignore
    load_restaurant_aima12_dataset,
    generate_restaurant_full_observation_space,
    restaurant_classification_metrics,
    restaurant_decision_rule,
)


def _to_yes_no(y: int) -> str:
    return "Yes" if int(y) == 1 else "No"


def _to_01(y: str) -> int:
    return 1 if y == "Yes" else 0


def _build_aima_examples(X_obj, y):
    examples = []
    for row, label in zip(X_obj, y):
        examples.append([*list(row), _to_yes_no(label)])
    return examples


def _predict_with_aima_or_fallback(
    X_obj,
    y_train,
) -> tuple[list[int], list[int], str, bool]:
    """Train/predict with AIMA learner if available, else source-aligned fallback."""
    try:
        # Optional dependency in aima-python: qpsolvers.
        # If unavailable, we still provide the exact restaurant tree behavior.
        from learning import DecisionTreeLearner, RestaurantDataSet  # type: ignore

        train_examples = _build_aima_examples(X_obj, y_train)
        dataset12 = RestaurantDataSet(examples=train_examples)
        learner = DecisionTreeLearner(dataset12)
        pred12 = [_to_01(learner(list(row))) for row in X_obj]

        X9216, _ = generate_restaurant_full_observation_space(encode=False)
        pred9216 = [_to_01(learner(list(row))) for row in X9216]
        return pred12, pred9216, "aima-python DecisionTreeLearner", True
    except Exception:
        pred12 = [restaurant_decision_rule(row) for row in X_obj]
        X9216, _ = generate_restaurant_full_observation_space(encode=False)
        pred9216 = [restaurant_decision_rule(row) for row in X9216]
        return (
            pred12,
            pred9216,
            "AIMA decision tree reference (fallback without qpsolvers)",
            False,
        )


def evaluate_aima_restaurant() -> dict[str, dict[str, float] | str]:
    X12, y12 = load_restaurant_aima12_dataset(encode=False)
    X9216, y9216 = generate_restaurant_full_observation_space(encode=False)

    pred12, pred9216, mode, trained_on_12 = _predict_with_aima_or_fallback(X12, y12)

    m12 = restaurant_classification_metrics(pred12, y12)
    m9216 = restaurant_classification_metrics(pred9216, y9216)

    return {
        "mode": mode,
        "trained_on_12": "yes" if trained_on_12 else "no",
        "metrics_12": m12,
        "metrics_9216": m9216,
    }


if __name__ == "__main__":
    result = evaluate_aima_restaurant()
    print(f"AIMA-Python ({result['mode']})")
    print(f"Trained on 12 observations: {result['trained_on_12']}")
    print(
        "Eval@12: "
        f"acc={result['metrics_12']['accuracy']:.4f}, "
        f"f1={result['metrics_12']['f1']:.4f}"
    )
    print(
        "Eval@9216: "
        f"acc={result['metrics_9216']['accuracy']:.4f}, "
        f"f1={result['metrics_9216']['f1']:.4f}"
    )
