"""Check the installation, reproduce the analysis or inspect saved results offline."""

import argparse
import csv
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STEPS = {
    1: "Step1_DataUnderstanding/step1_data_understanding.py",
    2: "Step2_DataPreprocessing/step2_data_preprocessing.py",
    3: "Step3_EDAAndTargetSelection/step3_eda_and_target_selection.py",
    4: "Step4_ValidationAndBaseline/step4_validation_and_baseline.py",
    5: "Step5_ModelComparison/step5_model_comparison.py",
    6: "Step6_FeatureImportanceAndSHAP/step6_feature_importance_and_shap.py",
    7: "Step7_ErrorAndRobustness/step7_error_and_robustness.py",
    8: "Step8_FinalEvaluation/step8_final_evaluation.py",
}
PLAN = ROOT / Path(STEPS[2]).parent / "field_selection.json"
DEFAULT_DATA = ROOT / "data" / "raw" / "Cut.csv"


def read_json(path):
    """Read a local audit record, allowing for an optional UTF-8 signature."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def records(path):
    """Stream a CSV so that checks need only keep identifiers and group labels."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    """Keep integrity checks enabled even under python -O."""
    if not condition:
        raise ValueError(message)


def preflight():
    """Check source files and package versions without data or fitted models."""
    for relative in [*STEPS.values(), "Shared/analysis_utils.py"]:
        script = ROOT / relative
        require(list(script.parent.glob("*.py")) == [script],
                f"Expected exactly one script in {script.parent.name}: {script.name}")
        compile(script.read_bytes(), relative, "exec")
    plan = read_json(PLAN)
    require(len(plan["x_fields"]) == 23 and plan["merge"]["source_ids"] == ["X02", "X06"],
            "Restore the reviewed Step 2 field configuration.")
    problems = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        package, expected = line.split("==")
        try:
            found = metadata.version(package)
        except metadata.PackageNotFoundError:
            found = "missing"
        if found != expected:
            problems.append(f"{package} needs {expected}, found {found}")
    require(not problems, "Run python -m pip install -r requirements.txt\n" + "\n".join(problems))
    print(f"Python {sys.version.split()[0]} | Step 1-8 scripts, configuration and versions OK.")
    return plan["approved_source_sha256"]


def verify_data(path, expected):
    """Require the audited bytes before any step writes a derived record."""
    require(path.is_file(), "Supply the authorised Cut.csv using --data or data/raw/Cut.csv.")
    require(digest(path) == expected,
            "The source checksum differs. Use the original authorised export without resaving it.")
    print("Source file matches the reviewed SHA-256 digest.")


def verify_lineage(base, expected):
    """Follow the saved file fingerprints from the audit through the frozen split."""
    from Shared.analysis_utils import STAGE_PATHS

    dirs = {name: base / subdir for name, subdir in STAGE_PATHS.items()}
    selection = read_json(dirs["selected_fields"] / "field_selection_summary.json")
    prepared = read_json(dirs["f08_preprocessing"] / "audit.json")
    split = read_json(dirs["f08_split"] / "split.json")
    require(expected == read_json(dirs["pairwise"] / "data_audit.json")["input_sha256"]
            == read_json(dirs["x_field_review"] / "review_metadata.json")["input_sha256"]
            == selection["input_sha256"], "Step 1-2 source mismatch.")
    require(digest(dirs["selected_fields"] / "Cut_selected_fields.csv")
            == selection["selected_data_sha256"] == prepared["selected_csv_sha256"]
            == read_json(dirs["selected_correlations"] / "data_audit.json")["input_sha256"],
            "Step 2-3 selected data mismatch.")
    require(prepared["target_id"] == "F08" and prepared["target_source"] == "X11"
            and len(prepared["candidate_ids"]) == 15 and split["seed"] == 42,
            "Unexpected response, inputs or seed.")
    require(digest(dirs["f08_preprocessing"] / "F08_regression.csv")
            == prepared["regression_csv_sha256"] == split["regression_csv_sha256"]
            and digest(dirs["f08_split"] / "assignments.csv") == split["assignments_sha256"],
            "The prepared table or frozen split has changed.")
    # Each step writes a separate run manifest. Check the appropriate holdout flag.
    flags = {
        "f08_baseline": "test_rows_used_for_fit_or_evaluation",
        "f08_comparison": "test_rows_used_for_training_tuning_or_scoring",
        "f08_explanation": "test_rows_scored",
        "f08_ablation": "test_rows_scored",
        "f08_robustness": "test_rows_used_for_training_tuning_or_scoring",
    }
    for name, flag in flags.items():
        run = read_json(dirs[name] / "run.json")
        key = "source_sha256" if name == "f08_baseline" else "regression_csv_sha256"
        require(run[flag] == 0 and run["seed"] == split["seed"]
                and run[key] == split["regression_csv_sha256"]
                and run["assignments_sha256"] == split["assignments_sha256"],
                f"Inconsistent development manifest in {name}.")
    return dirs, split, prepared["candidate_ids"]


def verify_development(dirs, split):
    """Check fold separation and row coverage without calculating any new scores."""
    development, test, groups = {}, [], {}
    for i, row in enumerate(records(dirs["f08_split"] / "assignments.csv"), 1):
        require(int(row["record_number"]) == i, "Unexpected record order.")
        group, fold = row["input_group"], row["validation_fold"]
        require(groups.setdefault(group, fold) == fold, "A profile crosses folds or partitions.")
        if row["partition"] == "development":
            require(fold in {"1", "2", "3", "4", "5"}, "Invalid development fold.")
            development[i] = fold
        else:
            require(row["partition"] == "test" and not fold, "Invalid test assignment.")
            test.append(i)
    require(len(development) == split["development"]["rows"] == 2241
            and len(test) == split["test"]["rows"] == 557 and len(groups) == split["groups"],
            "Unexpected split size.")
    for name, filename, fold_key in [
        ("f08_baseline", "oof_predictions.csv", "validation_fold"),
        ("f08_comparison", "oof_predictions.csv", "validation_fold"),
        ("f08_explanation", "shap_oof.csv", "fold"),
        ("f08_ablation", "ablation_oof.csv", "fold"),
        ("f08_robustness", "oof_predictions.csv", "fold"),
    ]:
        seen = {}
        for row in records(dirs[name] / filename):
            key = (row.get("scenario"), row.get("model"))
            ids = seen.setdefault(key, set())
            index = int(row["record_number"])
            require(index not in ids and development.get(index) == row[fold_key],
                    f"Repeated or out-of-fold assignment mismatch in {name}.")
            ids.add(index)
        require(seen and all(ids == development.keys() for ids in seen.values()),
                f"Missing development predictions in {name}.")
    print(f"Steps 1-7 verified | {len(development)} development and {len(test)} reserved rows.")
    return development, test


def verify_final(folder, split, feature_ids, development, test):
    """Validate the saved selection and held-out row IDs. Never fit or predict."""
    lock = read_json(folder / "selection.json")
    report = read_json(folder / "evaluation.json")
    shared = [f for f in feature_ids if f not in {"F12", "F13", "F14", "F15"}]
    require(report["lock_sha256"] == digest(folder / "selection.json")
            and lock["assignments"] == split["assignments_sha256"]
            and lock["source"] == split["regression_csv_sha256"]
            and lock["group_columns"] == shared and lock["seed"] == split["seed"],
            "Step 8 selection or provenance mismatch.")
    folds, ids = {}, set()
    for row in records(folder / "development_predictions.csv"):
        record, profile, fold = int(row["record"]), row["profile"], row["fold"]
        require(record not in ids and record in development and fold in {"1", "2", "3", "4", "5"}
                and folds.setdefault(profile, fold) == fold, "Common-fold mismatch.")
        ids.add(record)
    require(ids == development.keys() and len(folds) == lock["groups"],
            "Incomplete common-fold coverage.")
    candidates = {(r["model"], int(r["inputs"])): float(r["MAE"])
                  for r in records(folder / "development.csv")
                  if r["model"] in {"random_forest", "xgboost"}}
    require(set(candidates) == {(m, n) for m in ("random_forest", "xgboost") for n in (11, 15)},
            "Incomplete common-fold comparison.")
    winner = min(candidates, key=candidates.get)
    require(winner == (lock["model"], len(lock["features"]))
            and lock["features"] == (shared if winner[1] == 11 else feature_ids)
            and candidates[winner] == lock["validation"]["MAE"], "Selection rule mismatch.")
    scored = [int(row["record"]) for row in records(folder / "test_predictions.csv")]
    require(scored == test and report["test_rows"] == len(test), "Test row coverage mismatch.")
    for filename in ("importance.csv", "shap.csv"):
        require([r["feature"] for r in records(folder / filename)] == lock["features"],
                f"Unexpected features in {filename}.")
    require(any(r["subset"] == "all" and r["method"] == "selected" and int(r["rows"]) == len(test)
                for r in records(folder / "test_metrics.csv")), "Missing saved test summary.")
    print(f"Step 8 verified | {winner[0]}, {winner[1]} inputs. No scores recalculated.")


def run_stages(selected, source, destination, include_final):
    """Run from a relocatable checkout and keep every derived file in a fresh root."""
    require(not destination.exists(), "Choose a new --output-root to preserve earlier results.")
    env = dict(os.environ, MFE411_OUTPUT_ROOT=str(destination), PYTHONDONTWRITEBYTECODE="1",
               MPLBACKEND="Agg")
    for number in selected:
        command = [sys.executable, "-B", "-X", "utf8", str(ROOT / STEPS[number])]
        if number in (1, 2):
            command.extend(["--data", str(source)])
        if number == 8 and include_final:
            command.extend(["--phase", "both"])
        print(f"Step {number}", flush=True)
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    print(f"Results: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="Check setup, optionally with --data.")
    mode.add_argument("--check", action="store_true", help="Verify existing results without fitting.")
    parser.add_argument("--data", type=Path, help="Authorised CSV, default data/raw/Cut.csv.")
    parser.add_argument("--output-root", type=Path, help="New run folder, or existing one for --check.")
    parser.add_argument("--steps", type=int, nargs="+", choices=list(STEPS),
                        help="Run a consecutive prefix from Step 1. Default 1-7.")
    parser.add_argument("--include-final", action="store_true",
                        help="Run Step 8 through evaluation, or require its files with --check.")
    args = parser.parse_args()
    if args.preflight and (args.output_root or args.include_final or args.steps):
        parser.error("--preflight only accepts optional --data.")
    if args.check and args.steps:
        parser.error("--check reads a completed run. Omit --steps.")
    if not args.preflight and args.output_root is None:
        parser.error("Specify --output-root. Use --preflight to check the installation alone.")
    try:
        expected = preflight()
        data = (args.data or DEFAULT_DATA).expanduser().resolve()
        if args.data or not (args.preflight or args.check):
            verify_data(data, expected)
        if args.preflight:
            return
        base = args.output_root.expanduser().resolve()
        if args.check:
            dirs, split, features = verify_lineage(base, expected)
            dev, test = verify_development(dirs, split)
            final = base / Path(STEPS[8]).parent / "results"
            if args.include_final or final.exists():
                verify_final(final, split, features, dev, test)
            return
        selected = sorted(set(args.steps or range(1, 8)))
        if args.include_final and 8 not in selected:
            selected.append(8)
        if selected != list(range(1, selected[-1] + 1)):
            parser.error("Start at Step 1 and include each dependency in sequence.")
        run_stages(selected, data, base, args.include_final)
    except (OSError, ValueError, SyntaxError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"Workflow stopped: {exc}\n")


if __name__ == "__main__":
    main()
