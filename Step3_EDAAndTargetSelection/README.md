# Step 3. Exploration and response

[Source code](step3_eda_and_target_selection.py) · [Report evidence](../REPORT_MAP.md) · [Setup](../README.md)

Use Pearson and Spearman correlations to examine the screened fields. The approved response is F08 (X11), downwind knife 1 pressure. Its engineering identity is clearer than the original Y label.

## Method

The symmetric display threshold affects plots only. Exclude F01 from regression. X22 was already removed because it copies the response. Retain 15 inputs and flag unusual observations for diagnosis. Any later screening experiment estimates its thresholds from training rows.

## Local evidence

Paths below are relative to the output root under `Step3_EDAAndTargetSelection/`.

Use `correlations/feature_dictionary.csv` to decode F01–F17. `outcome_review/pressure_detail.csv` supplies the F08 comparison. `f08_preprocessing/field_roles.csv` identifies the response and predictors. `f08_preprocessing/F08_regression.csv` feeds Step 4.

## Interface

The root runner supplies the output root and executes the actions in order. Individual actions are `correlations`, `heatmaps`, `outcomes`, `prepare`. Use the following from the repository root to inspect the command without executing it.

```powershell
.\.venv\Scripts\python.exe Step3_EDAAndTargetSelection/step3_eda_and_target_selection.py --help
```
