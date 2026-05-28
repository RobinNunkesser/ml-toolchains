"""Step 7: ML.NET manual pipeline on restaurant (no train/test split)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJECT = (
    ROOT
    / "artifacts"
    / "assessment"
    / "restaurant-toolchains"
    / "dotnet-mlnet-manual-eval"
    / "MlNetManualRestaurantEval.csproj"
)
EXPORT_ROOT = PROJECT.parent / "exports"
GRAPHVIZ_EXPORT_DIR = EXPORT_ROOT / "graphviz"
PLANTUML_EXPORT_DIR = EXPORT_ROOT / "plantuml"
SVG_EXPORT_DIR = EXPORT_ROOT / "svg"
CENTRAL_IMAGE_DIR = ROOT / "images" / "ai" / "black" / "restaurant-fasttree"


def _run_dot_to_svg(dot_files: list[Path]) -> int:
    dot_binary = shutil.which("dot")
    if dot_binary is None:
        return 0

    SVG_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for dot_file in dot_files:
        svg_file = SVG_EXPORT_DIR / f"{dot_file.stem}.svg"
        subprocess.run(
            [dot_binary, "-Tsvg", "-o", str(svg_file), str(dot_file)],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        rendered += 1

    return rendered


def _copy_svgs_to_central_images() -> int:
    svg_files = sorted(SVG_EXPORT_DIR.glob("*.svg"))
    if not svg_files:
        return 0

    CENTRAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    for svg_file in svg_files:
        shutil.copy2(svg_file, CENTRAL_IMAGE_DIR / svg_file.name)

    return len(svg_files)


def evaluate_mlnet_manual_restaurant() -> str:
    completed = subprocess.run(
        ["dotnet", "run", "--project", str(PROJECT)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    dot_files = sorted(GRAPHVIZ_EXPORT_DIR.glob("*.dot"))
    rendered_svg_count = _run_dot_to_svg(dot_files)
    copied_svg_count = _copy_svgs_to_central_images()
    plantuml_count = len(list(PLANTUML_EXPORT_DIR.glob("*.puml")))

    summary = [
        completed.stdout.strip(),
        f"FastTree files: dot={len(dot_files)}, puml={plantuml_count}, svg={rendered_svg_count}",
        f"FastTree SVG copy: {copied_svg_count} -> {CENTRAL_IMAGE_DIR}",
    ]
    return "\n".join(summary)


if __name__ == "__main__":
    print(evaluate_mlnet_manual_restaurant())
