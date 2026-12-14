# Step 1. Source audit

[Source code](step1_data_understanding.py) · [Report evidence](../REPORT_MAP.md) · [Setup](../README.md)

Audit the numeric export and review the 23 X fields before assigning an engineering response. In this step Y refers to the original binary label.

## Method

The audit checks numeric validity, pairwise Pearson and Spearman coefficients, and identical columns. Perfect correlation alone cannot establish equality. The review compares values across rows. A repeated column can still have a different physical meaning.

## Local evidence

Paths below are relative to the output root under `Step1_DataUnderstanding/`.

`pairwise/data_audit.json` records the source digest. `pairwise/pearson_matrix.csv` and `x_field_review/X_field_evidence.csv` support Fig. 1. A new `X_field_review.csv` contains blank decision cells. Step 2 reads the saved configuration independently.

## Interface

The root runner supplies the output root and executes the actions in order. Individual actions are `audit`, `review`. Use the following from the repository root to inspect the command without executing it.

```powershell
.\.venv\Scripts\python.exe Step1_DataUnderstanding/step1_data_understanding.py --help
```
