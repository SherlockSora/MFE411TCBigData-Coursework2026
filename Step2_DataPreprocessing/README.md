# Step 2. Approved fields

[Source code](step2_data_preprocessing.py) · [Report evidence](../REPORT_MAP.md) · [Setup](../README.md)

Apply the [saved field decisions](field_selection.json) to the original export. The configuration key `target` identifies the source label Y at this stage.

## Method

Verify the headers and column order. Drop X03, X04, X08, X19, X21 and X22. Check that X02 and X06 are finite and identical on each record, then carry X02 forward as Grinding speed. Keeping a single copy prevents both speeds from competing for the same information.

## Local evidence

Paths below are relative to the output root under `Step2_DataPreprocessing/`.

`selected_fields/factor_mapping.csv` records the mapping. `selected_fields/field_selection_summary.json` links the input and output digests. The selected CSV retains all 2,798 records and stays local.

## Interface

The root runner supplies the output root and executes the actions in order. Individual actions are `select`. Use the following from the repository root to inspect the command without executing it.

```powershell
.\.venv\Scripts\python.exe Step2_DataPreprocessing/step2_data_preprocessing.py --help
```
