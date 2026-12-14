# Step 4. Grouped split and baselines

[Source code](step4_validation_and_baseline.py) · [Report evidence](../REPORT_MAP.md) · [Setup](../README.md)

Keep identical 15-input combinations together. Reserve 20% of the distinct profiles with GroupShuffleSplit. The fraction of records can differ from the fraction of profiles.

## Method

Seed 42 assigns 2,241 records to development and 557 to the internal test. Five grouped development folds compare a training-mean predictor with ordinary least squares. Both use the same validation rows. Mean absolute error is the primary measure in the response scale.

## Local evidence

Paths below are relative to the output root under `Step4_ValidationAndBaseline/`.

`f08_split/split.json` stores hashes and counts. `f08_split/assignments.csv` links each record to its partition and validation fold. `f08_baseline/fold_scores.csv` provides the paired comparison in Fig. 5.

## Interface

The root runner supplies the output root and executes the actions in order. Individual actions are `split`, `baseline`. Use the following from the repository root to inspect the command without executing it.

```powershell
.\.venv\Scripts\python.exe Step4_ValidationAndBaseline/step4_validation_and_baseline.py --help
```
