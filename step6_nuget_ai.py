"""Step 6: nuget-ai on restaurant (train@12, evaluate@12 and @9216)."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PROJECT = (
    ROOT
    / "artifacts"
    / "assessment"
    / "restaurant-toolchains"
    / "dotnet-nuget-ai-eval"
    / "NugetAiRestaurantEval.csproj"
)


def evaluate_nuget_ai_restaurant() -> str:
    completed = subprocess.run(
        ["dotnet", "run", "--project", str(PROJECT)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


if __name__ == "__main__":
    print(evaluate_nuget_ai_restaurant())
