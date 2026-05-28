"""Step 5: scoredrulesets backend=rulegp on restaurant (train@12, evaluate@12 and @9216)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CATGEN_PATH = ROOT / "artifacts" / "packages" / "python" / "pypi-catgen" / "src"
SRS_PATH = ROOT / "artifacts" / "packages" / "python" / "pypi-scoredrulesets" / "src"

sys.path.insert(0, str(CATGEN_PATH))
sys.path.insert(0, str(SRS_PATH))

from catgen import (  # type: ignore
    RESTAURANT_FEATURE_NAMES,
    generate_restaurant_full_observation_space,
    load_restaurant_aima12_dataset,
    restaurant_classification_metrics,
)
from scoredrulesets import (  # type: ignore
    ScoredRuleSetClassifier,
    dump_ruleset_latex,
    dump_ruleset_markdown,
)


def evaluate_rulegp_restaurant() -> dict[str, dict[str, float] | str]:
    X12, y12 = load_restaurant_aima12_dataset(encode=True)
    X9216, y9216 = generate_restaurant_full_observation_space(encode=True)

    # Use the shortest zero-training-MCR selector to mirror the GPAS-style stop-at-perfect-fit mode.
    model = ScoredRuleSetClassifier(
        backend="rulegp",
        backend_params={
            "feature_names": list(RESTAURANT_FEATURE_NAMES),
            "validation_fraction": 0.0,
            "model_selection": "shortest_zero_train_mcr",
            "zero_mcr_followup_ratio": 1.0,
            "max_generations": 2500,
            "population_size": 300,
            "n_adaptations_per_gen": 80,
            "stagnation_generations": 300,
        },
        random_state=42,
    )
    model.fit(X12, y12)

    ruleset = model.to_ruleset()
    dump_ruleset_markdown(
        ruleset,
        ROOT / "artifacts" / "assessment" / "restaurant-toolchains" / "rulegp_model.md",
    )
    dump_ruleset_latex(
        ruleset,
        ROOT / "artifacts" / "assessment" / "restaurant-toolchains" / "rulegp_model.tex",
    )

    pred12 = model.predict(X12)
    pred9216 = model.predict(X9216)

    m12 = restaurant_classification_metrics(pred12, y12)
    m9216 = restaurant_classification_metrics(pred9216, y9216)

    return {
        "mode": "scoredrulesets ScoredRuleSetClassifier(backend=rulegp, validation_fraction=0.0, model_selection=shortest_zero_train_mcr, zero_mcr_followup_ratio=1.0, max_generations=2500)",
        "trained_on_12": "yes",
        "metrics_12": m12,
        "metrics_9216": m9216,
    }


if __name__ == "__main__":
    result = evaluate_rulegp_restaurant()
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
