# Estimating downwind knife pressure from manufacturing records

**MFE411TC · Big Data Analysis for Manufacturing**

Which measurements help estimate the pressure at downwind knife 1 (F08) when all signals come from the same record? F09 has the strongest individual correlation with F08. In the selected random forest, shuffling F10 produces the largest increase in validation error. Correlated pressure channels can carry overlapping information, so the two comparisons answer different questions.

[Report evidence by figure and table](REPORT_MAP.md) · [中文复现说明](README_zh.md) · [Analysis runner](run_project.py) · [Package versions](requirements.txt)

## 1. Prepare the environment

The reference environment uses 64-bit Python 3.14.6 on Windows and a CPU. Run the following in PowerShell from the directory containing `run_project.py`. If your Python launcher uses a different name, use that name for the first two lines. Create a fresh virtual environment on each machine.

```powershell
python --version
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py run_project.py --preflight
```

The last command compiles the eight analysis scripts and shared module, checks the configuration and compares installed package versions with the pins. It works without manufacturing records. In a new PowerShell window, set `$py` again. On macOS or Linux, use `.venv/bin/python` in a compatible environment. The reference environment was checked on Windows only.

## 2. Supply the authorised export locally

Obtain the original `Cut.csv` through the module's approved channel. This repository contains code, field definitions and documentation. The data must be supplied separately. Leave the file unchanged, including headers, order, encoding and line endings.

Set `$data` to a permitted location on your computer. The example uses the ignored `data/raw` directory. An external path containing spaces also works.

```powershell
$data = "data/raw/Cut.csv"
& $py run_project.py --preflight --data $data
```

The runner compares the file's SHA-256 digest with the approved value in [field_selection.json](Step2_DataPreprocessing/field_selection.json). It stops on a mismatch before producing any output. Without `--data`, an analysis uses `data/raw/Cut.csv` relative to the repository. Explicit relative paths resolve from the current shell directory.

## 3. Reproduce the numerical results

Use a new output directory. The full command runs Steps 1–8, including the locked internal evaluation. The second command inspects the saved files without training, predicting or recalculating scores.

```powershell
$run = "local_runs/replay"
& $py run_project.py --data $data --output-root $run --include-final
& $py run_project.py --check --output-root $run --include-final
```

For a development-only run, use the next commands **instead**. They stop after Step 7 and leave the reserved rows unscored.

```powershell
& $py run_project.py --data $data --output-root local_runs/development
& $py run_project.py --check --output-root local_runs/development
```

To finish an existing development-only run, follow the [Step 8 instructions](Step8_FinalEvaluation/README.md). The `--check` mode follows the saved file digests, fold memberships, development coverage, model choice and reserved record identifiers. It checks the provenance of a run. Compare the reported numbers with the [evidence guide](REPORT_MAP.md) separately.

## 4. Follow the analysis

| Step | Main decision | Review the code and local outputs |
| --- | --- | --- |
| 1 | Identify repeated columns and possible settings | [Source audit](Step1_DataUnderstanding/README.md) |
| 2 | Apply approved decisions and combine two identical speeds | [Field selection](Step2_DataPreprocessing/README.md) |
| 3 | Select F08 and exclude the label and target copy | [Exploration and leakage checks](Step3_EDAAndTargetSelection/README.md) |
| 4 | Keep repeated profiles together and establish reference errors | [Grouped split and baselines](Step4_ValidationAndBaseline/README.md) |
| 5 | Compare five methods on shared development folds | [Nested validation](Step5_ModelComparison/README.md) |
| 6 | Separate model reliance from the effect of refitting | [Permutation, SHAP and ablation](Step6_FeatureImportanceAndSHAP/README.md) |
| 7 | Check repeated rows, screening and disc counters | [Error analysis](Step7_ErrorAndRobustness/README.md) |
| 8 | Regroup, lock the model, then inspect the internal test | [Final comparison](Step8_FinalEvaluation/README.md) |

The original binary label Y is retained during the audit as F01. F08 (X11) is the regression response. Removing X22 prevents an exact copy from entering the model. Seed 42 controls the split and stochastic estimators. The final comparison uses common groups and pooled out-of-fold mean absolute error (MAE). The report's engineering interpretation draws on the outputs above. Report, slides and recording are separate deliverables.

## 5. Troubleshooting and data handling

| Symptom | Action |
| --- | --- |
| Package missing or version mismatch | Check `& $py --version`, install the pinned requirements in that environment and run `& $py -m pip check`. |
| Source file missing or checksum differs | Confirm the path and retrieve the original authorised export. Opening and saving the CSV in a spreadsheet can change the bytes. |
| Output directory exists | Use `--check` to inspect a completed run. For a fresh replay, choose a different directory. |
| Missing files in a check | Check the selected output root and the first failed stage. Use `--include-final` with a completed Step 8 run. |
| Values differ from the report | Check the source digest, versions, seed, feature set and fold definition. Compare unrounded CSV values before interpreting a difference. |

Keep access within the scope authorised for the module. The code includes the original column names. Store inputs and derived results only in permitted locations. The Git allowlist excludes unreviewed files, including local data, model artefacts, reports and credentials. It applies to normal Git operations. Browser uploads and forced additions can bypass it. Review the exact file list before sharing.
