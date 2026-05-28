"""Step 4: scoredrulesets backend=rulekit on restaurant (train@12, evaluate@12 and @9216)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CATGEN_PATH = ROOT / "artifacts" / "packages" / "python" / "pypi-catgen" / "src"
SRS_PATH = ROOT / "artifacts" / "packages" / "python" / "pypi-scoredrulesets" / "src"

sys.path.insert(0, str(CATGEN_PATH))
sys.path.insert(0, str(SRS_PATH))

from catgen import (  # type: ignore
    generate_restaurant_full_observation_space,
    load_restaurant_aima12_dataset,
    restaurant_classification_metrics,
)
from scoredrulesets import ScoredRuleSetClassifier  # type: ignore


def evaluate_rulekit_restaurant() -> dict[str, dict[str, float] | str]:
    X12, y12 = load_restaurant_aima12_dataset(encode=True)
    X9216, y9216 = generate_restaurant_full_observation_space(encode=True)

    model = ScoredRuleSetClassifier(backend="rulekit", random_state=42)
    model.fit(X12, y12)

    pred12 = model.predict(X12)
    pred9216 = model.predict(X9216)

    m12 = restaurant_classification_metrics(pred12, y12)
    m9216 = restaurant_classification_metrics(pred9216, y9216)

    return {
        "mode": "scoredrulesets ScoredRuleSetClassifier(backend=rulekit)",
        "trained_on_12": "yes",
        "metrics_12": m12,
        "metrics_9216": m9216,
    }


if __name__ == "__main__":
    result = evaluate_rulekit_restaurant()
    print(f"scoredrulesets ({result['mode']})")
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
