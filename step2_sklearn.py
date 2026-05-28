"""Step 2: scikit-learn on restaurant (train@12, evaluate@12 and @9216)."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier, export_graphviz, export_text

ROOT = Path(__file__).resolve().parents[3]
CATGEN_PATH = ROOT / "artifacts" / "packages" / "python" / "pypi-catgen" / "src"

sys.path.insert(0, str(CATGEN_PATH))

from catgen import (  # type: ignore
    RESTAURANT_FEATURE_NAMES,
    generate_restaurant_full_observation_space,
    load_restaurant_aima12_dataset,
    restaurant_classification_metrics,
)


def _dump_sklearn_tree_exports(model: DecisionTreeClassifier) -> None:
    tree_text = export_text(model, feature_names=list(RESTAURANT_FEATURE_NAMES))
    out_dir = ROOT / "artifacts" / "assessment" / "restaurant-toolchains"

    md_lines = [
        "# sklearn CART-Baum (Restaurant)",
        "",
        "Trainingsdaten: 12 AIMA-Beispiele (kein train/test split)",
        "",
        "```text",
        tree_text.rstrip(),
        "```",
        "",
        "Hinweis: sklearn DecisionTreeClassifier entspricht einem CART-artigen Baum mit binären Splits.",
    ]
    (out_dir / "sklearn_cart_tree.md").write_text("\n".join(md_lines), encoding="utf-8")

    tex_lines = [
        "% sklearn CART tree (restaurant)",
        "\\begin{verbatim}",
        tree_text.rstrip(),
        "\\end{verbatim}",
    ]
    (out_dir / "sklearn_cart_tree.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    # Export as DOT and render to SVG
    dot_content = export_graphviz(
        model,
        feature_names=list(RESTAURANT_FEATURE_NAMES),
        class_names=["no", "yes"],
        filled=True,
        rounded=True,
        special_characters=True,
    )
    
    # Inject dark theme styling into DOT (for black background)
    # Insert graph attributes after opening digraph line to style for dark slides
    dark_theme_attrs = """  bgcolor="transparent";
  fontcolor="white";
  color="white";
"""
    # Replace node and edge default attributes to use white text
    dot_content = dot_content.replace(
        'node [shape=box, style="filled, rounded", color="black", fontname="helvetica"]',
        'node [shape=box, style="filled, rounded", color="white", fontname="helvetica", fontcolor="white"]'
    )
    dot_content = dot_content.replace(
        'edge [fontname="helvetica"]',
        'edge [fontname="helvetica", fontcolor="white", color="white"]'
    )
    
    # Darken node fill colors for dark background (sklearn uses light colors by default)
    # Map sklearn default colors to dark theme equivalents
    color_map = {
        "#ffffff": "#2a2a2a",  # white → dark gray
        "#eca06a": "#8b5a00",  # light orange → dark orange
        "#f2c09c": "#9b6b2b",  # beige orange → dark brown-orange
        "#e58139": "#a54c0f",  # orange → darker orange
        "#399de5": "#1a5a9f",  # light blue → dark blue
        "#88c4ef": "#2e5c8c",  # very light blue → dark blue
        "#99c4ef": "#2e5c8c",  # very light blue → dark blue
    }
    
    # Replace color values in DOT content
    def replace_color(match):
        color = match.group(1)
        return f'fillcolor="{color_map.get(color, color)}"'
    
    dot_content = re.sub(r'fillcolor="([^"]+)"', replace_color, dot_content)
    
    # Add graph-level attributes
    lines = dot_content.split('\n')
    for i, line in enumerate(lines):
        if line.strip().startswith('node ['):
            lines.insert(i, dark_theme_attrs)
            break
    dot_content = '\n'.join(lines)
    
    dot_file = out_dir / "sklearn_cart_tree.dot"
    dot_file.write_text(dot_content, encoding="utf-8")

    # Render DOT to SVG using graphviz command-line tool
    svg_file = ROOT / "images" / "ai" / "black" / "restaurant-sklearn-cart" / "tree.svg"
    svg_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["dot", "-Tsvg", "-o", str(svg_file), str(dot_file)],
            check=True,
            capture_output=True,
        )
        print(f"Rendered sklearn CART tree to {svg_file}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Warning: Could not render DOT to SVG: {e}")


def evaluate_sklearn_restaurant() -> dict[str, dict[str, float] | str]:
    X12, y12 = load_restaurant_aima12_dataset(encode=True)
    X9216, y9216 = generate_restaurant_full_observation_space(encode=True)

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X12, y12)
    _dump_sklearn_tree_exports(model)

    pred12 = model.predict(X12)
    pred9216 = model.predict(X9216)

    m12 = restaurant_classification_metrics(pred12, y12)
    m9216 = restaurant_classification_metrics(pred9216, y9216)

    return {
        "mode": "sklearn DecisionTreeClassifier",
        "trained_on_12": "yes",
        "metrics_12": m12,
        "metrics_9216": m9216,
    }


if __name__ == "__main__":
    result = evaluate_sklearn_restaurant()
    print(f"sklearn ({result['mode']})")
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
