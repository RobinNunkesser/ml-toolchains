# Restaurant Toolchains (12 vs 9216)

Dieses Verzeichnis dokumentiert den Vergleich des AIMA-Restaurantbeispiels über mehrere Toolchains.

## Einheitliches Evaluationsschema

- Training: immer auf den 12 kanonischen AIMA-Beobachtungen
- Evaluation A: Metriken auf den 12 Trainingsbeobachtungen
- Evaluation B: Metriken auf dem vollständigen Beobachtungsraum mit 9216 Fällen
- Metriken: Accuracy, Precision, Recall, F1 sowie TP/TN/FP/FN

## Toolchain-Status

- [x] AIMA-Python: Lern- und Evaluationsskript vorhanden (`step1_aima_python.py`)
- [x] sklearn: Lern- und Evaluationsskript vorhanden (`step2_sklearn.py`)
- [x] pypi-scoredrulesets: Lern- und Evaluationsskript vorhanden (`step3_scoredrulesets.py`)
- [x] pypi-scoredrulesets rulekit: Lern- und Evaluationsskript vorhanden (`step4_scoredrulesets_rulekit.py`)
- [x] pypi-scoredrulesets rulegp: Lern- und Evaluationsskript vorhanden (`step5_scoredrulesets_rulegp.py`)
- [x] ML.NET (manuell, ohne train/test split): Evaluationsskript vorhanden (`step7_mlnet_manual.py`)
- [x] artifacts/packages/dotnet/nuget-ai: Lern- und Evaluationsskript vorhanden (`step6_nuget_ai.py`)

## Ergebnisformat (verbindlich)

Alle Schritte müssen dieselbe Ergebnistabelle ausgeben:

- Toolchain
- Modellansatz
- Trained on 12 observations (yes/no)
- Accuracy@12
- Accuracy@9216
- F1@12
- F1@9216

Nur damit ist der Toolchain-Vergleich aussagekräftig.

## Zwischenstand (Train@12)

- AIMA-Python (DecisionTreeLearner): Accuracy@12 = 1.0000, Accuracy@9216 = 0.8420, F1@12 = 1.0000, F1@9216 = 0.8315
- sklearn DecisionTreeClassifier: Accuracy@12 = 1.0000, Accuracy@9216 = 0.6029, F1@12 = 1.0000, F1@9216 = 0.5922
- scoredrulesets (backend=cart): Accuracy@12 = 1.0000, Accuracy@9216 = 0.6029, F1@12 = 1.0000, F1@9216 = 0.5922

## nuget-ai (ID3-artiger DecisionTreeLearner)

- Evaluationsskript: `step6_nuget_ai.py`
- Interner .NET Evaluator: `dotnet-nuget-ai-eval/NugetAiRestaurantEval.csproj`
- Ergebnis (Train@12): Accuracy@12 = 1.0000, Accuracy@9216 = 0.8125, F1@12 = 1.0000, F1@9216 = 0.7955

## ML.NET (manuelle Pipeline ohne Split)

- Evaluationsskript: `step7_mlnet_manual.py`
- Interner .NET Evaluator: `dotnet-mlnet-manual-eval/MlNetManualRestaurantEval.csproj`
- FastTree (reines ML.NET): Accuracy@12 = 1.0000, Accuracy@9216 = 0.7994, F1@12 = 1.0000, F1@9216 = 0.7765
- DecisionTreeBinaryTrainer (ML.NET Pipeline mit nuget-ai Trainer): Accuracy@12 = 1.0000, Accuracy@9216 = 0.8125, F1@12 = 1.0000, F1@9216 = 0.7955

## Model Export (sklearn)

Der Schritt `step2_sklearn.py` erzeugt zusätzlich:

- `sklearn_cart_tree.md` (Markdown-Darstellung des gelernten CART-Baums)
- `sklearn_cart_tree.tex` (LaTeX-Export desselben Baums)

## Scoredrulesets Backends

- rulekit: Accuracy@12 = 0.8333, Accuracy@9216 = 0.6215, F1@12 = 0.8571, F1@9216 = 0.6717
- rulegp (validation_fraction=0.0, no split): Accuracy@12 = 0.8333, Accuracy@9216 = 0.7917, F1@12 = 0.8000, F1@9216 = 0.7619

## Model Export (RuleGP)

Der Schritt `step5_scoredrulesets_rulegp.py` erzeugt zusätzlich:

- `rulegp_model.md` (Markdown-Tabelle des gelernten Modells)
- `rulegp_model.tex` (LaTeX-Tabellenblock desselben Modells)
