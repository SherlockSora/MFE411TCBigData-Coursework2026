# Step 7. Error analysis and robustness

[Source code](step7_error_and_robustness.py) · [Report evidence](../REPORT_MAP.md) · [Setup](../README.md)

Test whether repeated records, extreme readings or four disc counters explain the initial performance.

## Method

Compare the reference run with unique training records, training-target screening, screening seven pressure inputs and omitting F12–F15. Keep the validation rows fixed. Removing the counters produced 21 validation rows matching training profiles on the remaining inputs. This finding motivated the regrouping in Step 8.

## Local evidence

Paths below are relative to the output root under `Step7_ErrorAndRobustness/`.

Inspect `f08_robustness/scores.csv` for row-weighted and group-weighted errors and reduced-profile overlap. `robustness_comparison.png` supports Fig. 7. `fences.csv` and `fit_audit.csv` document the training decisions.

## Interface

The root runner supplies the output root and executes the actions in order. Individual actions are `analyse`, `plot`. Use the following from the repository root to inspect the command without executing it.

```powershell
.\.venv\Scripts\python.exe Step7_ErrorAndRobustness/step7_error_and_robustness.py --help
```
