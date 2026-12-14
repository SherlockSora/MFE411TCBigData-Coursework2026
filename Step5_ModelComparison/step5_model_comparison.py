"""Step5 ModelComparison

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


# COMPARE: Compare five F08 regressors on fixed outer folds with grouped inner tuning.
import argparse
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import numpy as np
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import xgboost
from xgboost import XGBRegressor
from Step4_ValidationAndBaseline.step4_validation_and_baseline import baseline_cross_validate
from Step4_ValidationAndBaseline.step4_validation_and_baseline import baseline_metrics
from Step4_ValidationAndBaseline.step4_validation_and_baseline import baseline_summarise
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_PREPARED
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SPLIT_DIR
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_N_FOLDS
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SEED
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_load_development
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_sha256
from Step1_DataUnderstanding.step1_data_understanding import audit_write_csv

compare_DEST = stage_path("f08_comparison")
compare_INNER = 3
compare_FOREST = dict(
    n_estimators=250,
    criterion="squared_error",
    bootstrap=True,
    max_depth=None,
    random_state=split_SEED,
    n_jobs=1,
)
compare_BOOST = dict(
    objective="reg:squarederror",
    tree_method="hist",
    device="cpu",
    learning_rate=0.05,
    subsample=1.0,
    colsample_bytree=1.0,
    reg_lambda=1.0,
    reg_alpha=0.0,
    min_child_weight=1,
    random_state=split_SEED,
    n_jobs=1,
    verbosity=0,
)
compare_GRIDS = {
    "ridge": [dict(alpha=a) for a in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)],
    "random_forest": [
        dict(max_features=f, min_samples_leaf=m) for f in (0.6, 1.0) for m in (1, 3, 6)
    ],
    "xgboost": [dict(max_depth=d, n_estimators=t) for d in (2, 4, 6) for t in (150, 400)],
}


def compare_estimator(name, params):
    """Return an unfitted model. Scaling is fit inside each Ridge training split."""
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(solver="svd", fit_intercept=True, **params))
    if name == "random_forest":
        return RandomForestRegressor(**compare_FOREST, **params)
    if name == "xgboost":
        return XGBRegressor(**compare_BOOST, **params)
    raise ValueError(f"Unknown regressor {name}.")


# Build the inner partitions from the groups passed by the outer training fold.
def compare_inner_plan(groups):
    """Generate one input-group-only partition shared by all grids in an outer fold."""
    cv = GroupKFold(n_splits=compare_INNER, shuffle=True, random_state=split_SEED)
    folds = list(cv.split(np.zeros(len(groups)), groups=groups))
    labels = np.zeros(len(groups), dtype=int)
    for number, (train, val) in enumerate(folds, 1):
        if np.any(labels[val]) or np.intersect1d(groups[train], groups[val]).size:
            raise ValueError("Inner validation overlap.")
        labels[val] = number
    if not np.all(labels):
        raise ValueError("Incomplete inner validation coverage.")
    return (folds, labels)


# Pool the absolute errors over records so that small folds do not receive extra weight.
def compare_tune(name, x_fit, y_fit, folds, outer):
    """Choose hyperparameters by pooled inner out-of-fold MAE, weighted by row."""
    trials = []
    for number, params in enumerate(compare_GRIDS[name], 1):
        errors = np.full(len(y_fit), np.nan)
        for train, val in folds:
            model = compare_estimator(name, params)
            model.fit(x_fit[train], y_fit[train])
            errors[val] = np.abs(model.predict(x_fit[val]) - y_fit[val])
        if not np.isfinite(errors).all():
            raise ValueError("Incomplete or nonfinite inner predictions.")
        trials.append(
            dict(
                outer_fold=outer,
                model=name,
                candidate=number,
                parameters=json.dumps(params, sort_keys=True),
                n_inner=len(y_fit),
                inner_MAE=float(errors.mean()),
                **{
                    f"inner_{i}_MAE": float(errors[val].mean())
                    for i, (_, val) in enumerate(folds, 1)
                },
                selected=False,
            )
        )
    winner = min(range(len(trials)), key=lambda j: trials[j]["inner_MAE"])
    trials[winner]["selected"] = True
    return (compare_GRIDS[name][winner], trials)


# Every model predicts the same validation rows. Only inner folds determine settings.
def compare_compare(x, y, groups, codes, ids):
    """Reuse the two baselines and evaluate three tuned procedures on the same records."""
    preds, fences, fold_scores = baseline_cross_validate(x, y, groups, codes)
    for row in fold_scores:
        row["parameters"] = "{}"
    preds.update({name: np.full(len(y), np.nan) for name in compare_GRIDS})
    trials, assignments = ([], [])
    for k in range(1, split_N_FOLDS + 1):
        fit, val = (codes != k, codes == k)
        train_ids, train_groups = (ids[fit], groups[fit])
        if np.intersect1d(train_groups, groups[val]).size:
            raise ValueError("A group appears on both sides of an outer fold.")
        plan, labels = compare_inner_plan(train_groups)
        assignments.extend(
            (
                dict(
                    outer_fold=k, record_number=i, input_group=f"G{g:04d}", inner_validation_fold=j
                )
                for i, g, j in zip(train_ids, train_groups, labels)
            )
        )
        x_fit, y_fit = (x[fit], y[fit])
        for name in compare_GRIDS:
            params, trial = compare_tune(name, x_fit, y_fit, plan, k)
            trials.extend(trial)
            model = compare_estimator(name, params)
            model.fit(x_fit, y_fit)
            predicted = np.asarray(model.predict(x[val]), dtype=float)
            if not np.isfinite(predicted).all() or np.isfinite(preds[name][val]).any():
                raise ValueError("Invalid outer prediction or duplicate assignment.")
            preds[name][val] = predicted
            fold_scores.append(
                dict(
                    fold=k,
                    model=name,
                    fit_n=int(fit.sum()),
                    validation_n=int(val.sum()),
                    fit_groups=len(np.unique(train_groups)),
                    validation_groups=len(np.unique(groups[val])),
                    low_threshold=float(fences[val][0]),
                    n_low=int(sum(y[val] < fences[val])),
                    centered_input_rank=None,
                    **baseline_metrics(y[val], predicted),
                    parameters=json.dumps(params, sort_keys=True),
                )
            )
        print(f"Finished outer fold {k} of {split_N_FOLDS}", flush=True)
    if not all((np.isfinite(p).all() for p in preds.values())):
        raise ValueError("Incomplete outer prediction coverage.")
    fold_scores.sort(key=lambda row: (row["fold"], list(preds).index(row["model"])))
    scores, errors = baseline_summarise(y, groups, preds, fences, fold_scores)
    ols = next((row["MAE"] for row in scores if row["model"] == "linear_regression"))
    for row in scores:
        row["MAE_reduction_vs_OLS_pct"] = (1.0 - row["MAE"] / ols) * 100 if ols else None
    scores.sort(key=lambda r: r["MAE"])
    predictions = [
        dict(
            record_number=i,
            input_group=f"G{g:04d}",
            validation_fold=k,
            observed_F08=obs,
            training_lower_fence=lo,
            below_training_fence=bool(obs < lo),
            **{name: float(pred[j]) for name, pred in preds.items()},
        )
        for j, (i, g, k, obs, lo) in enumerate(zip(ids, groups, codes, y, fences))
    ]
    return {
        "scores": scores,
        "fold_scores": fold_scores,
        "range_errors": errors,
        "oof_predictions": predictions,
        "tuning": trials,
        "inner_folds": assignments,
    }


def compare_run(source, split, out):
    x, y, groups, codes, ids, meta = split_load_development(source, split)
    print(f"Development: {len(y)} rows, {len(np.unique(groups))} groups", flush=True)
    with threadpool_limits(limits=1):
        tables = compare_compare(x, y, groups, codes, ids)
    for name, rows in tables.items():
        audit_write_csv(out / f"{name}.csv", rows, list(rows[0]))
    if (
        split_sha256(split / "assignments.csv") != meta["assignments_sha256"]
        or split_sha256(source / "F08_regression.csv") != meta["regression_csv_sha256"]
    ):
        raise ValueError("Data or assignments changed during the comparison.")
    manifest = dict(
        target=meta["target"],
        inputs=meta["features"],
        regression_csv_sha256=meta["regression_csv_sha256"],
        assignments_sha256=meta["assignments_sha256"],
        inner_folds_sha256=split_sha256(out / "inner_folds.csv"),
        development=meta["development"],
        reserved_test=meta["test"],
        test_rows_used_for_training_tuning_or_scoring=0,
        seed=split_SEED,
        outer_folds=split_N_FOLDS,
        inner_folds=compare_INNER,
        inner_scheme="GroupKFold with shuffle, defined on each outer training subset",
        objective="Pooled inner out-of-fold MAE. First grid entry wins an exact tie.",
        evaluation="Pooled outer OOF MAE (primary), RMSE, R2. Fold SD uses ddof=1.",
        low_values="F08 below training Q1 - 1.5 IQR. Diagnostic only.",
        rows="All development records, including repeated and flagged readings, weighted equally.",
        grids=compare_GRIDS,
        fixed_settings=dict(
            ridge="StandardScaler, SVD, intercept",
            random_forest=compare_FOREST,
            xgboost=compare_BOOST,
        ),
        baselines=[
            "DummyRegressor(strategy=mean)",
            "StandardScaler + LinearRegression with intercept",
        ],
        inner_fits=len(tables["tuning"]) * compare_INNER,
        outer_fits=len(tables["fold_scores"]),
        sklearn=sklearn.__version__,
        xgboost=xgboost.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
        python=platform.python_version(),
        threads=1,
    )
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(tables["scores"], indent=2))


def compare_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=split_PREPARED)
    parser.add_argument("--split-dir", type=Path, default=split_SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=compare_DEST)
    args = parser.parse_args()
    source, split, dest = (
        p.expanduser().resolve() for p in (args.input_dir, args.split_dir, args.output_dir)
    )
    if dest.exists():
        parser.error("Use a fresh --output-dir to preserve earlier comparisons.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="comparison-stage-") as stage:
        folder = Path(stage) / "output"
        folder.mkdir()
        compare_run(source, split, folder)
        folder.rename(dest)
    print(dest)


# COMPARISON_PLOT: Plot aggregate F08 validation errors from the saved five-model comparison.
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

comparison_plot_LABELS = {
    "training_mean": "Training mean",
    "linear_regression": "Linear regression",
    "ridge": "Ridge",
    "random_forest": "Random forest",
    "xgboost": "XGBoost",
}
comparison_plot_INK, comparison_plot_SUB, comparison_plot_TEAL, comparison_plot_ORANGE = (
    "#152F46",
    "#476276",
    "#007973",
    "#BE531D",
)
comparison_plot_COLORS = {
    "xgboost": comparison_plot_TEAL,
    "random_forest": comparison_plot_ORANGE,
    "training_mean": "#A2B4C5",
}


def comparison_plot_read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def comparison_plot_plot(source, dest):
    scores = sorted(comparison_plot_read(source / "scores.csv"), key=lambda r: float(r["MAE"]))
    by_fold = comparison_plot_read(source / "fold_scores.csv")
    if len(scores) != 5 or set((r["model"] for r in scores)) != set(comparison_plot_LABELS):
        raise ValueError("The five model scores are required.")
    models = [s["model"] for s in scores]
    overall = np.array([float(s["MAE"]) * 1000 for s in scores])
    folds = sorted({int(r["fold"]) for r in by_fold})
    values = {}
    for model in models:
        rows = sorted((r for r in by_fold if r["model"] == model), key=lambda r: int(r["fold"]))
        if [int(r["fold"]) for r in rows] != folds:
            raise ValueError("The fold scores are incomplete.")
        values[model] = np.array([float(r["MAE"]) * 1000 for r in rows])
        if not np.isclose(
            np.average(values[model], weights=[int(r["validation_n"]) for r in rows]),
            overall[models.index(model)],
            atol=1e-10,
            rtol=0,
        ):
            raise ValueError("Pooled and fold MAE are inconsistent.")
    n = int(scores[0]["rows"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 6.95), gridspec_kw={"width_ratios": [1, 0.94]})
    fig.subplots_adjust(left=0.14, right=0.967, bottom=0.221, top=0.709, wspace=0.314)
    fig.text(
        0.041,
        0.9,
        "F08    Prediction error across five regression models",
        weight="bold",
        fontsize=22,
        color=comparison_plot_INK,
    )
    fig.text(
        0.041,
        0.836,
        f"{len(folds)} outer folds with grouped validation     /     {n:,} out-of-fold predictions per model     /     Lower MAE is better",
        fontsize=12.5,
        color=comparison_plot_SUB,
    )
    a.set_title(
        "Pooled mean absolute error",
        fontsize=14,
        weight="bold",
        color=comparison_plot_INK,
        loc="left",
        pad=18,
    )
    y = np.arange(len(models))
    a.barh(
        y, overall, color=[comparison_plot_COLORS.get(m, "#59758F") for m in models], height=0.52
    )
    for pos, metric in enumerate(overall):
        a.text(
            metric + 0.018 * overall.max(),
            pos,
            f"{metric:.3f}",
            ha="left",
            va="center",
            color=comparison_plot_INK,
            fontsize=11,
            weight="bold" if pos == 0 else "normal",
        )
    a.set_yticks(y, [comparison_plot_LABELS[m] for m in models])
    a.set_ylim(len(y) - 0.46, -0.54)
    a.set_xlim(0, max(overall) * 1.19)
    a.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    b.set_title(
        "Tree models by fold",
        fontsize=14,
        weight="bold",
        color=comparison_plot_INK,
        loc="left",
        pad=18,
    )
    rf, xgb = (values["random_forest"], values["xgboost"])
    ymin, ymax = (min(rf.min(), xgb.min()), max(rf.max(), xgb.max()))
    margin = max(0.1, (ymax - ymin) * 0.19)
    b.set_xlim(ymin - margin, ymax + margin)
    b.set_ylim(len(folds) - 0.46, -0.54)
    y = np.arange(len(folds))
    b.set_yticks(y, [f"Fold {k}" for k in folds])
    for j, (v, w) in enumerate(zip(xgb, rf)):
        b.plot([v, w], [j - 0.114, j + 0.114], color="#9AAEBC", lw=1.4, zorder=2)
        b.text(
            v - 0.018 * (b.get_xlim()[1] - b.get_xlim()[0]),
            j - 0.114,
            f"{v:.3f}",
            ha="right",
            va="center",
            fontsize=10.5,
            color=comparison_plot_TEAL,
            weight="bold",
        )
        b.text(
            w + 0.018 * (b.get_xlim()[1] - b.get_xlim()[0]),
            j + 0.114,
            f"{w:.3f}",
            ha="left",
            va="center",
            fontsize=10.5,
            color=comparison_plot_ORANGE,
            weight="bold",
        )
    b.scatter(xgb, y - 0.114, s=58, color=comparison_plot_TEAL, zorder=3, label="XGBoost")
    b.scatter(
        rf,
        y + 0.114,
        s=50,
        marker="D",
        color=comparison_plot_ORANGE,
        zorder=3,
        label="Random forest",
    )
    b.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.102),
        ncol=2,
        frameon=False,
        borderaxespad=0,
        handletextpad=0.35,
        fontsize=10.5,
    )
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E0E8ED", linewidth=0.75)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#BCD0DA")
        ax.tick_params(axis="x", length=0, labelsize=10, colors=comparison_plot_SUB, pad=6)
        ax.tick_params(axis="y", length=0, labelsize=11.5, colors=comparison_plot_INK, pad=9)
    fig.text(
        0.041,
        0.052,
        "Both axes show MAE in thousandths of the recorded F08 unit. The right panel uses a narrower scale. The internal test set is reserved.",
        color=comparison_plot_SUB,
        fontsize=11.2,
    )
    fig.savefig(dest, dpi=185, facecolor="white")
    plt.close(fig)


def comparison_plot_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=stage_path("f08_comparison"))
    args = parser.parse_args()
    folder = args.input_dir.expanduser().resolve()
    dest = folder / "model_comparison.png"
    comparison_plot_plot(folder, dest)
    print(dest)


def main():
    """Run this stage or one named component."""
    stage_cli(
        __doc__,
        {
            "compare": lambda argv: invoke(compare_main, argv),
            "plot": lambda argv: invoke(comparison_plot_main, argv),
        },
    )


if __name__ == "__main__":
    main()
