"""Step4 ValidationAndBaseline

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


# SPLIT: Create and check the fixed F08 validation design using only the 15 inputs.
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import sklearn
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from Step1_DataUnderstanding.step1_data_understanding import audit_read_numeric_csv
from Step1_DataUnderstanding.step1_data_understanding import audit_write_csv

split_PREPARED = stage_path("f08_preprocessing")
split_SPLIT_DIR = stage_path("f08_split")
split_TARGET = "Downwind knife 1 pressure"
split_SEED, split_N_FOLDS, split_TEST_FRACTION = (42, 5, 0.2)
split_FEATURE_IDS = [f"F{i:02d}" for i in range(2, 18) if i != 8]


def split_load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def split_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_load_prepared(folder):
    """Select inputs by role and reconstruct the exact-tuple groups independently."""
    manifest = json.loads((folder / "audit.json").read_text(encoding="utf-8-sig"))
    roles = split_load_rows(folder / "field_roles.csv")
    fields, data, audit = audit_read_numeric_csv(folder / "F08_regression.csv")
    if (
        manifest["regression_csv_sha256"] != audit["input_sha256"]
        or len(data) != manifest["records"]
        or fields != [split_TARGET, *manifest["candidate_fields"]]
        or (fields != [row["field"] for row in roles])
        or ([row["feature_id"] for row in roles] != ["F08", *split_FEATURE_IDS])
        or (
            [row["role"] for row in roles]
            != ["target"] + ["candidate_input"] * len(split_FEATURE_IDS)
        )
        or (roles[0]["source_ids"] != "X11")
        or (manifest["target_id"] != "F08")
        or (
            {"Y", "X22", "X21", "X11"}
            & {s for row in roles[1:] for s in row["source_ids"].split("+")}
        )
        or ({"Y", "Up Feeding knife pressure", "Down water knife 2 Pressure"} & set(fields))
    ):
        raise ValueError("The F08 table, manifest or approved roles do not agree.")
    x, y = (data[:, 1:], data[:, 0])
    if any((np.array_equal(v, y) for v in x.T)):
        raise ValueError("A candidate input exactly copies the target.")
    _, inverse, counts = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    groups = inverse.ravel() + 1
    audit_rows = split_load_rows(folder / "row_audit.csv")
    if len(audit_rows) != len(groups) or len(counts) != manifest["input_profiles"]:
        raise ValueError("Profile or record count has changed.")
    for i, (record, g) in enumerate(zip(audit_rows, groups), 1):
        if (
            int(record["record_number"]) != i
            or record["input_group"] != f"G{g:04d}"
            or int(record["group_size"]) != counts[g - 1]
        ):
            raise ValueError("Rebuilt groups differ from the original input-only group IDs.")
    return (x, y, groups, fields[1:], audit["input_sha256"])


# Reserve whole profiles first, then assign only development profiles to validation folds.
def split_assign(groups):
    """Zero denotes the holdout. Folds 1 through 5 denote held-out development groups."""
    blank = np.zeros((len(groups), 1))
    outer = GroupShuffleSplit(n_splits=1, test_size=split_TEST_FRACTION, random_state=split_SEED)
    dev, test = next(outer.split(blank, groups=groups))
    codes = np.full(len(groups), -1, dtype=int)
    codes[test] = 0
    cv = GroupKFold(n_splits=split_N_FOLDS, shuffle=True, random_state=split_SEED)
    for k, (_, val) in enumerate(cv.split(blank[dev], groups=groups[dev]), 1):
        codes[dev[val]] = k
    return codes


def split_check_assignment(groups, codes):
    """Check one outer partition and precisely one validation fold per input group."""
    if len(codes) != len(groups) or set(codes) != set(range(split_N_FOLDS + 1)):
        raise ValueError("Unexpected or incomplete fold labels.")
    pairs = np.unique(np.column_stack((groups, codes)), axis=0)
    if len(pairs) != len(np.unique(groups)):
        raise ValueError("An input group crosses a split boundary.")
    if np.sum(pairs[:, 1] == 0) != int(np.ceil(split_TEST_FRACTION * len(pairs))):
        raise ValueError("Incorrect number of reserved test groups.")


def split_write_split(source, folder):
    x, _, groups, fields, digest = split_load_prepared(source)
    codes = split_assign(groups)
    split_check_assignment(groups, codes)
    rows = [
        dict(
            record_number=i,
            input_group=f"G{g:04d}",
            partition="test" if fold == 0 else "development",
            validation_fold="" if fold == 0 else int(fold),
        )
        for i, (g, fold) in enumerate(zip(groups, codes), 1)
    ]
    path = folder / "assignments.csv"
    audit_write_csv(path, rows, list(rows[0]))

    def tally(mask):
        return {"rows": int(mask.sum()), "groups": len(np.unique(groups[mask]))}

    summary = dict(
        regression_csv_sha256=digest,
        assignments_sha256=split_sha256(path),
        target=split_TARGET,
        features=fields,
        rows=len(x),
        groups=len(np.unique(groups)),
        seed=split_SEED,
        test_group_fraction=split_TEST_FRACTION,
        folds=split_N_FOLDS,
        outer="GroupShuffleSplit",
        inner="GroupKFold(shuffle=True)",
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        development=tally(codes > 0),
        test=tally(codes == 0),
        groups_crossing_partitions_or_folds=0,
        by_fold=[
            dict(fold=k, fit=tally((codes > 0) & (codes != k)), validate=tally(codes == k))
            for k in range(1, split_N_FOLDS + 1)
        ],
    )
    info = json.dumps(summary, indent=2)
    (folder / "split.json").write_text(info + "\n", encoding="utf-8")
    print(info)


def split_load_development(source, split):
    """Validate the saved assignments. Reserve all test values outside model evaluation."""
    x, y, groups, names, digest = split_load_prepared(source)
    meta = json.loads((split / "split.json").read_text(encoding="utf-8"))
    path = split / "assignments.csv"
    if (
        meta["regression_csv_sha256"] != digest
        or meta["assignments_sha256"] != split_sha256(path)
        or meta["seed"] != split_SEED
        or (meta["folds"] != split_N_FOLDS)
        or (meta["test_group_fraction"] != split_TEST_FRACTION)
        or (meta["features"] != names)
    ):
        raise ValueError("Input data or split settings differ from the saved split.")
    rows = split_load_rows(path)
    if len(rows) != len(x):
        raise ValueError("Incomplete split file.")
    codes = np.empty(len(x), dtype=int)
    for i, row in enumerate(rows):
        codes[i] = int(row["validation_fold"] or 0)
        if (
            int(row["record_number"]) != i + 1
            or row["input_group"] != f"G{groups[i]:04d}"
            or row["partition"] != ("test" if codes[i] == 0 else "development")
        ):
            raise ValueError("Assignment row mismatch.")
    split_check_assignment(groups, codes)
    keep = codes > 0
    return (x[keep], y[keep], groups[keep], codes[keep], np.flatnonzero(keep) + 1, meta)


def split_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=split_PREPARED)
    parser.add_argument("--output-dir", type=Path, default=split_SPLIT_DIR)
    args = parser.parse_args()
    source, dest = (p.expanduser().resolve() for p in (args.input_dir, args.output_dir))
    if dest.exists():
        parser.error("Split already exists. Reuse it for baselines or choose a new --output-dir.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="split-stage-") as stage:
        folder = Path(stage) / "output"
        folder.mkdir()
        split_write_split(source, folder)
        split_load_development(source, folder)
        folder.rename(dest)
    print(dest)


# BASELINE: Evaluate a training-mean benchmark and ordinary least squares on frozen F08 folds.
import argparse
from decimal import Decimal
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import numpy as np
import sklearn
import scipy
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from Step1_DataUnderstanding.step1_data_understanding import plt
from Step1_DataUnderstanding.step1_data_understanding import audit_write_csv
from Step3_EDAAndTargetSelection.step3_eda_and_target_selection import outcome_quartile

baseline_MODELS = ("training_mean", "linear_regression")
baseline_MEASURES = ("MAE", "RMSE", "R2")


def baseline_new_models():
    """Create independent, unfitted estimators for each split."""
    return {
        "training_mean": DummyRegressor(strategy="mean"),
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression(fit_intercept=True)),
    }


def baseline_lower_fence(y_fit):
    """Define a descriptive low-value subgroup from the fitting fold only."""
    values = sorted((Decimal(str(float(v))) for v in y_fit))
    q1, q3 = (outcome_quartile(values, 1), outcome_quartile(values, 3))
    if q3 == q1:
        raise ValueError("The fitting target has zero IQR. Revisit the low-value diagnostic.")
    return float(q1 - Decimal("1.5") * (q3 - q1))


def baseline_metrics(actual, predicted):
    """Primary MAE, secondary RMSE and R2. Each observation has unit weight."""
    return dict(
        MAE=float(mean_absolute_error(actual, predicted)),
        RMSE=float(root_mean_squared_error(actual, predicted)),
        R2=float(r2_score(actual, predicted, force_finite=False)),
    )


# Fit both reference models on the same rows so their fold errors are comparable.
def baseline_cross_validate(x, y, groups, codes):
    """Generate one prediction for each development row from its excluded fold."""
    predictions = {name: np.full(len(y), np.nan) for name in baseline_MODELS}
    fences = np.full(len(y), np.nan)
    folds, seen = ([], np.zeros(len(y), dtype=int))
    for k in range(1, split_N_FOLDS + 1):
        fit, val = (codes != k, codes == k)
        if np.intersect1d(groups[fit], groups[val]).size:
            raise ValueError("Group overlap detected during validation.")
        seen[val] += 1
        fences[val] = baseline_lower_fence(y[fit])
        for name, estimator in baseline_new_models().items():
            estimator.fit(x[fit], y[fit])
            pred = estimator.predict(x[val])
            predictions[name][val] = pred
            rank = int(estimator[-1].rank_) if name == "linear_regression" else None
            folds.append(
                dict(
                    fold=k,
                    model=name,
                    fit_n=int(sum(fit)),
                    validation_n=int(sum(val)),
                    fit_groups=len(np.unique(groups[fit])),
                    validation_groups=len(np.unique(groups[val])),
                    low_threshold=float(fences[val][0]),
                    n_low=int(sum(y[val] < fences[val])),
                    centered_input_rank=rank,
                    **baseline_metrics(y[val], pred),
                )
            )
    if not (seen == 1).all() or not np.isfinite(fences).all():
        raise ValueError("Incomplete validation coverage.")
    if not all((np.isfinite(yhat).all() for yhat in predictions.values())):
        raise ValueError("Missing or non-finite validation prediction.")
    return (predictions, fences, folds)


def baseline_summarise(y, groups, preds, fences, folds):
    """Keep pooled OOF scores separate from the unweighted fold mean and sample SD."""
    results, segments = ([], [])
    low = y < fences
    for name, pred in preds.items():
        row = dict(
            model=name, rows=len(y), groups=len(np.unique(groups)), **baseline_metrics(y, pred)
        )
        for metric in baseline_MEASURES:
            vals = [r[metric] for r in folds if r["model"] == name]
            row[f"{metric}_fold_mean"] = float(np.mean(vals))
            row[f"{metric}_fold_sd"] = float(np.std(vals, ddof=1))
        results.append(row)
        for label, flag in (("below_training_fence", low), ("at_or_above_training_fence", ~low)):
            residual = pred[flag] - y[flag]
            segments.append(
                dict(
                    model=name,
                    segment=label,
                    rows=len(residual),
                    groups=len(np.unique(groups[flag])),
                    MAE=float(np.abs(residual).mean()) if len(residual) else None,
                    RMSE=float(np.sqrt(np.mean(residual**2))) if len(residual) else None,
                    mean_prediction_minus_actual=float(residual.mean()) if len(residual) else None,
                )
            )
    return (results, segments)


def baseline_plot_validation(path, y, preds, scores, folds):
    """Compare predictive agreement and validation error on identical excluded groups."""
    ink, muted, teal, slate = ("#173047", "#496176", "#117A79", "#839AB1")
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(14.6, 7.1), width_ratios=(1, 1.15))
    fig.subplots_adjust(left=0.066, right=0.963, bottom=0.206, top=0.74, wspace=0.35)
    fig.text(
        0.054,
        0.91,
        "F08    Grouped validation of two baselines",
        fontsize=22,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.054,
        0.851,
        f"{len(y):,} out-of-fold predictions per model     /     {split_N_FOLDS} folds     /     Internal test set reserved",
        fontsize=12.6,
        color=muted,
    )
    pred = preds["linear_regression"]
    bounds = [min(y.min(), pred.min()) - 0.008, max(y.max(), pred.max()) + 0.008]
    ax.plot(bounds, bounds, color="#B04D24", lw=1.35, linestyle="--", label="Perfect agreement")
    ax.scatter(y, pred, s=12, alpha=0.28, color=teal, linewidths=0)
    ax.set(xlim=bounds, ylim=bounds)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Recorded F08", color=muted, labelpad=7)
    ax.set_ylabel("Predicted F08", color=muted, labelpad=7)
    ax.set_title("Linear regression", loc="left", pad=15, fontsize=14, weight="bold", color=ink)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    ax.grid(color="#E3EAF0", linewidth=0.7)
    bar.set_title(
        "Mean absolute error by fold", loc="left", pad=15, color=ink, weight="bold", fontsize=14
    )
    positions = np.arange(split_N_FOLDS)
    largest = max((r["MAE"] for r in folds))
    for name, label, offset, colour in [
        ("training_mean", "Training mean", -0.17, slate),
        ("linear_regression", "Linear regression", 0.17, teal),
    ]:
        values = [r["MAE"] for r in folds if r["model"] == name]
        bars = bar.barh(positions + offset, values, height=0.29, color=colour, label=label)
        bar.bar_label(bars, labels=[f"{v:.5f}" for v in values], padding=5, color=ink, fontsize=9.4)
    bar.set_yticks(positions, [f"Fold {i + 1}" for i in positions])
    bar.set_xlim(0, 1.24 * largest)
    bar.set_xticks([])
    bar.invert_yaxis()
    bar.legend(loc="upper left", bbox_to_anchor=(0, -0.012), ncol=2, frameon=False, fontsize=10.4)
    for axis in (ax, bar):
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#C2D0D9")
        axis.tick_params(colors=muted, length=0, pad=6, labelsize=10)
    bar.spines["bottom"].set_visible(False)
    fig.text(
        0.054,
        0.045,
        f"Pooled MAE in recorded units     /     Training mean  {scores[0]['MAE']:.6f}     /     Linear regression  {scores[1]['MAE']:.6f}",
        color=ink,
        fontsize=12.2,
        weight="bold",
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


def baseline_run(source, split, out):
    x, y, groups, codes, ids, meta = split_load_development(source, split)
    with threadpool_limits(limits=1):
        preds, fences, folds = baseline_cross_validate(x, y, groups, codes)
    scores, segments = baseline_summarise(y, groups, preds, fences, folds)
    oof = [
        dict(
            record_number=i,
            input_group=f"G{g:04d}",
            validation_fold=fold,
            observed_F08=obs,
            training_mean=avg,
            linear_regression=linear,
            linear_prediction_minus_actual=linear - obs,
            training_lower_fence=lower,
            below_training_fence=bool(obs < lower),
        )
        for i, g, fold, obs, avg, linear, lower in zip(
            ids, groups, codes, y, preds["training_mean"], preds["linear_regression"], fences
        )
    ]
    for stem, rows in (
        ("scores", scores),
        ("fold_scores", folds),
        ("range_errors", segments),
        ("oof_predictions", oof),
    ):
        audit_write_csv(out / f"{stem}.csv", rows, list(rows[0]))
    baseline_plot_validation(out / "validation.png", y, preds, scores, folds)
    summary = dict(
        target=meta["target"],
        inputs=meta["features"],
        source_sha256=meta["regression_csv_sha256"],
        assignments_sha256=meta["assignments_sha256"],
        seed=split_SEED,
        rows_predicted_once=len(oof),
        validation_groups=len(np.unique(groups)),
        test_rows_used_for_fit_or_evaluation=0,
        groups_crossing_folds=0,
        folds=split_N_FOLDS,
        inputs_transform="StandardScaler fit separately within each OLS fitting fold",
        estimators=["DummyRegressor(strategy=mean)", "LinearRegression(fit_intercept=True)"],
        filtering="None. All development rows receive equal weight.",
        metrics="Pooled OOF MAE (primary), RMSE and R2. Fold SD uses ddof=1.",
        low_review="Observed F08 < fitting-fold Q1 - 1.5 IQR. Diagnostic only.",
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        sklearn=sklearn.__version__,
        numerical_threads=1,
    )
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pooled": scores, "segments": segments}, indent=2))


def baseline_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=split_PREPARED)
    parser.add_argument("--split-dir", type=Path, default=split_SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=stage_path("f08_baseline"))
    args = parser.parse_args()
    source, split, dest = (
        d.expanduser().resolve() for d in (args.input_dir, args.split_dir, args.output_dir)
    )
    if dest.exists():
        parser.error("Choose a fresh --output-dir to preserve the previous results.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="baseline-stage-") as stage:
        folder = Path(stage) / "output"
        folder.mkdir()
        baseline_run(source, split, folder)
        folder.rename(dest)
    print(dest)


def main():
    """Run this stage or one named component."""
    stage_cli(
        __doc__,
        {
            "split": lambda argv: invoke(split_main, argv),
            "baseline": lambda argv: invoke(baseline_main, argv),
        },
    )


if __name__ == "__main__":
    main()
