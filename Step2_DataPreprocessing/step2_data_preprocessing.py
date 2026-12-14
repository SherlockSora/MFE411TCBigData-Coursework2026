"""Step2 DataPreprocessing

This stage retains the original calculations in named functions.
Run --help for the stage workflow and --action for a single component.
"""

from pathlib import Path
import sys

_PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
if str(_PROJECT_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(_PROJECT_DIRECTORY))
from Shared.analysis_utils import PROJECT_ROOT, stage_path, configure_runtime, stage_cli, invoke

configure_runtime()


# SELECTION: Apply approved Cut.csv field decisions and save the selected records.
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from Step1_DataUnderstanding.step1_data_understanding import audit_locate_data


# The plan calls the original binary label the target for the audit only. Step 3 assigns F08.
def selection_select_fields(source, plan):
    """Validate the approved schema and retain every source record in order."""
    raw = source.read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    headers = next(reader, [])
    if len(headers) != len(set(headers)) or plan["target"] not in headers:
        raise ValueError("CSV must have unique headers and the approved target field.")
    decisions = plan["x_fields"]
    if [field for field in headers if field != plan["target"]] != [
        item["source_field"] for item in decisions
    ]:
        raise ValueError("Input columns or their order differ from the approved field list.")
    by_id = {item["x_id"]: item for item in decisions}
    positions = {field: index for index, field in enumerate(headers)}
    merge = plan["merge"]
    primary_id, secondary_id = merge["source_ids"]
    primary_field = by_id[primary_id]["source_field"]
    secondary_field = by_id[secondary_id]["source_field"]
    target = plan["target"]
    new_headers = [target]
    selected_positions = [positions[target]]
    mapping = [
        {
            "source_id": target,
            "source_field": target,
            "review_decision": "TARGET",
            "applied_action": "KEEP_TARGET",
            "selected_field": target,
        }
    ]
    for item in decisions:
        code = item["x_id"]
        field = item["source_field"]
        choice = item["decision"]
        if code in merge["source_ids"]:
            if choice != "KEEP":
                raise ValueError(f"Both merge inputs require KEEP approval. Check {code}.")
            action, selected_field = ("MERGE", merge["output_field"])
        elif choice == "DROP":
            action, selected_field = ("DROP", "")
        elif choice == "KEEP":
            action, selected_field = ("KEEP", field)
        else:
            raise ValueError(f"Unknown approved decision for {code}: {choice}.")
        mapping.append(
            {
                "source_id": code,
                "source_field": field,
                "review_decision": choice,
                "applied_action": action,
                "selected_field": selected_field,
            }
        )
        if selected_field and code != secondary_id:
            new_headers.append(selected_field)
            selected_positions.append(positions[field])
    if len(new_headers) != len(set(new_headers)):
        raise ValueError("The merged name conflicts with another output field.")
    selected = []
    for record in reader:
        if not record:
            continue
        if len(record) != len(headers):
            raise ValueError(
                f"CSV record width differs from the header near line {reader.line_num}."
            )
        first = float(record[positions[primary_field]])
        second = float(record[positions[secondary_field]])
        if not math.isfinite(first) or first != second:
            raise ValueError(
                f"Speed inputs are nonfinite or differ near CSV line {reader.line_num}."
            )
        selected.append([record[index] for index in selected_positions])
    if len(selected) < 3:
        raise ValueError("At least three source records are required for correlations.")
    return (hashlib.sha256(raw).hexdigest(), new_headers, selected, mapping)


def selection_write_outputs(staging, source, digest, headers, records, mapping, plan):
    """Save the projected data and provenance for the next EDA stage."""
    dataset = staging / "Cut_selected_fields.csv"
    with dataset.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(records)
    with (staging / "factor_mapping.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mapping[0]))
        writer.writeheader()
        writer.writerows(mapping)
    manifest = {
        "input_filename": source.name,
        "input_sha256": digest,
        "approved_source_sha256": plan["approved_source_sha256"],
        "selected_data_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "records": len(records),
        "target_counts": dict(sorted(Counter((row[0] for row in records)).items())),
        "selected_factors": headers[1:],
        "row_policy": "Retain every source record in its original order.",
        "merge": plan["merge"],
    }
    (staging / "field_selection_summary.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


# The repository runner also validates the source checksum before starting Step 1.
def selection_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to the authorized source CSV.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=stage_path("selected_fields"),
        help="New directory for the selected dataset and field mapping.",
    )
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        parser.error(f"Output already exists. Use --output-dir to choose a new folder: {output}")
    try:
        plan = json.loads(
            (PROJECT_ROOT / "Step2_DataPreprocessing/field_selection.json").read_text(
                encoding="utf-8"
            )
        )
        source = audit_locate_data(args.data)
        digest, headers, records, mapping = selection_select_fields(source, plan)
        if digest != plan["approved_source_sha256"]:
            print(
                "Input differs from the reviewed snapshot. The input hash is recorded in the summary."
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".field_selection_", dir=output.parent) as temp:
            working = Path(temp).resolve()
            staging = working / "result"
            staging.mkdir()
            selection_write_outputs(staging, source, digest, headers, records, mapping, plan)
            if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
                raise ValueError("The source file changed during analysis. Run again.")
            staging.rename(output)
    except (OSError, csv.Error, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"Field selection could not finish. {error}\n")
    print(f"Retained {len(records):,} records, {len(headers) - 1} X fields and Y.")
    print(f"Results: {output}")


def main():
    """Run this stage or one named component."""
    stage_cli(__doc__, {"select": lambda argv: invoke(selection_main, argv)})


if __name__ == "__main__":
    main()
