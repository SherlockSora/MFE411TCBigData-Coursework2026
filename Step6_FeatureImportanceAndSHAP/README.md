# Step 6. How the early models use inputs

[Source code](step6_feature_importance_and_shap.py) · [Report evidence](../REPORT_MAP.md) · [Setup](../README.md)

Measure prediction changes when an input is shuffled, attribute individual predictions using TreeSHAP and refit after dropping inputs.

## Method

Permutation acts on a fitted model. Refitting lets correlated channels substitute for one another. Mean absolute SHAP quantifies contribution magnitude for the fitted prediction function. None of these measurements identifies the effect of changing a physical setpoint.

## Local evidence

Paths below are relative to the output root under `Step6_FeatureImportanceAndSHAP/`.

`f08_explanation/checks.csv` records verification checks. `f08_interpretation/random_forest_shap_summary.png` supports Fig. 6. `f08_ablation/ablation_scores.csv` summarises refits. These results explain the 15-input development models.

## Interface

The root runner supplies the output root and executes the actions in order. Individual actions are `explain`, `ablate`, `plot`. Use the following from the repository root to inspect the command without executing it.

```powershell
.\.venv\Scripts\python.exe Step6_FeatureImportanceAndSHAP/step6_feature_importance_and_shap.py --help
```
