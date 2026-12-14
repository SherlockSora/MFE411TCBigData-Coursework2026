# Step 8. Final comparison and internal evaluation

[Source code](step8_final_evaluation.py) · [Report evidence](../REPORT_MAP.md) · [Setup](../README.md)

## Selection protocol

1. Form 2,031 development profiles from the eleven shared inputs after excluding F12–F15. Use the same five grouped outer folds for the 11- and 15-input versions of both XGBoost and random forest. Keep the two baselines for comparison.
2. Within each training fold, compare six settings per tree candidate over three grouped inner folds. Select the candidate with the lowest pooled outer mean absolute error. The five-fold development search fixes the final parameters in `results/selection.json` before evaluation.
3. Compare the locked model with the baselines on the reserved records. The `unseen_11` subset excludes records sharing a reduced profile with development data. The low-pressure threshold comes from the development sample. The 2,000 paired bootstrap samples resample reduced test profiles with predictions held fixed, so the intervals omit refitting uncertainty.
4. Explain the selected specification on development folds with 20 permutations per feature, fixed-setting refits and TreeSHAP. The SHAP reconstruction check compares the summed contributions and base value with the earlier fold predictions.

## Continue an existing development-only run

Skip this section if you already ran the main command with `--include-final`. After Steps 1–7 have completed in `local_runs/development`, the following runs selection, evaluation and explanation once. Start in the repository root.

```powershell
$py = ".\.venv\Scripts\python.exe"
$run = "local_runs/development"
& $py Step8_FinalEvaluation/step8_final_evaluation.py --output-root $run --phase both
& $py run_project.py --check --output-root $run --include-final
```

For a staged review, the phases are `development`, `evaluate` and `explain` in that order. Use one route per run. If a phase fails, inspect its message and retain its output for diagnosis. The evaluation phase refuses to overwrite saved predictions.

## Files under Step8_FinalEvaluation/results

- `development.csv`, `folds.csv` and `search.csv` contain pooled validation errors, fold-level performance and inner search records.
- `refit_search.csv` and `selection.json` record the final search and locked specification. The reference forest uses 250 trees, max_features 0.6 and min_samples_leaf 1.
- `test_metrics.csv` and `evaluation.json` contain the test summaries and conditional percentile intervals.
- `importance.csv`, `shap.csv` and `ablation.csv` support the final engineering interpretation.
- `development_predictions.csv` and `test_predictions.csv` are local row-level records. Profile identifiers are file-specific. Use the source record number for any authorised joins.
