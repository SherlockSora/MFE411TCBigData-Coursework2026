"""Shared paths, command-line handling and safe stage execution for MFE411TC."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_PATHS = {
    "pairwise": "Step1_DataUnderstanding/pairwise",
    "x_field_review": "Step1_DataUnderstanding/x_field_review",
    "selected_fields": "Step2_DataPreprocessing/selected_fields",
    "selected_correlations": "Step3_EDAAndTargetSelection/correlations",
    "outcome_review": "Step3_EDAAndTargetSelection/outcome_review",
    "f08_preprocessing": "Step3_EDAAndTargetSelection/f08_preprocessing",
    "f08_split": "Step4_ValidationAndBaseline/f08_split",
    "f08_baseline": "Step4_ValidationAndBaseline/f08_baseline",
    "f08_comparison": "Step5_ModelComparison/f08_comparison",
    "f08_explanation": "Step6_FeatureImportanceAndSHAP/f08_explanation",
    "f08_ablation": "Step6_FeatureImportanceAndSHAP/f08_ablation",
    "f08_interpretation": "Step6_FeatureImportanceAndSHAP/f08_interpretation",
    "f08_robustness": "Step7_ErrorAndRobustness/f08_robustness",
}


def configure_runtime():
    """Read an optional output-root argument before stage constants are evaluated."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output-root", type=Path)
    args, _ = parser.parse_known_args()
    if args.output_root is not None:
        os.environ["MFE411_OUTPUT_ROOT"] = str(args.output_root.expanduser().resolve())


def stage_path(name):
    """Resolve all generated results under a relocatable project or fresh run root."""
    base = Path(os.environ.get("MFE411_OUTPUT_ROOT", str(PROJECT_ROOT))).expanduser().resolve()
    return base / STAGE_PATHS[name]


@contextmanager
def command_arguments(arguments):
    """Call a stage component with its own parser and restore the caller's arguments."""
    previous = sys.argv[:]
    sys.argv = [previous[0], *map(str, arguments)]
    try:
        yield
    finally:
        sys.argv = previous


def invoke(function, arguments=()):
    """Execute one component without shell interpolation or external services."""
    with command_arguments(arguments):
        return function()


def stage_cli(description, actions):
    """Choose one component or run the stage's ordered workflow."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--action", choices=["all", *actions], default="all")
    parser.add_argument(
        "--output-root", type=Path, help="Fresh root for all generated stage outputs."
    )
    parser.add_argument("--data", type=Path, help="Authorised raw Cut.csv, used by Steps 1 and 2.")
    args, remaining = parser.parse_known_args()
    if args.action == "all" and remaining:
        parser.error("Select a single --action when supplying component-specific arguments.")
    selected = list(actions) if args.action == "all" else [args.action]
    for name in selected:
        values = list(remaining)
        if args.data is not None and name in ("audit", "review", "select"):
            values = ["--data", str(args.data), *values]
        print(f"Running {name}", flush=True)
        actions[name](values)
