# Step 5. Initial model comparison

[Source code](step5_model_comparison.py) · [Report evidence](../REPORT_MAP.md) · [Setup](../README.md)

Compare the two baselines, Ridge regression, a random forest and XGBoost on the original 15 inputs.

## Method

Use three grouped inner folds within each outer training set for tuning. Pool absolute errors over records, preserving their relative weights across unequal folds. Compare the resulting outer predictions on the same five folds. Step 8 repeats the tree comparison with common groups for the two input sets.

## Local evidence

Paths below are relative to the output root under `Step5_ModelComparison/`.

Read `f08_comparison/scores.csv` for pooled metrics, `fold_scores.csv` for variation by fold and `tuning.csv` for the candidate settings. `oof_predictions.csv` records the local predictions used in Step 6.

## Interface

The root runner supplies the output root and executes the actions in order. Individual actions are `compare`, `plot`. Use the following from the repository root to inspect the command without executing it.

```powershell
.\.venv\Scripts\python.exe Step5_ModelComparison/step5_model_comparison.py --help
```
