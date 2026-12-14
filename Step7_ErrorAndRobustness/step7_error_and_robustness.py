"""Step7 ErrorAndRobustness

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


# ROBUST: Diagnose F08 development errors and test fixed training sensitivities.
import argparse
from decimal import Decimal
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import numpy as np
import sklearn
import xgboost
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
from Step6_FeatureImportanceAndSHAP.step6_feature_importance_and_shap import explain_inputs
from Step5_ModelComparison.step5_model_comparison import compare_estimator
from Step6_FeatureImportanceAndSHAP.step6_feature_importance_and_shap import explain_permutation
from Step6_FeatureImportanceAndSHAP.step6_feature_importance_and_shap import explain_MODELS
from Step6_FeatureImportanceAndSHAP.step6_feature_importance_and_shap import explain_REPEATS
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_FEATURE_IDS
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_PREPARED
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SPLIT_DIR
from Step5_ModelComparison.step5_model_comparison import compare_DEST
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_N_FOLDS
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SEED
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_load_rows
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_sha256
from Step1_DataUnderstanding.step1_data_understanding import audit_write_csv
from Step6_FeatureImportanceAndSHAP.step6_feature_importance_and_shap import ablate_reduced_overlap
from Step3_EDAAndTargetSelection.step3_eda_and_target_selection import outcome_quartile

robust_OUTPUT = stage_path("f08_robustness")
robust_PRESSURES = ["F06", "F07", "F09", "F10", "F11", "F16", "F17"]
robust_COUNTERS = ["F12", "F13", "F14", "F15"]
robust_SCENARIOS = (
    "reference",
    "unique_training",
    "trim_target_training",
    "trim_pressure_training",
    "without_counters",
)


# Fold-specific screening uses the training distribution to avoid learning from validation.
def robust_fences(values):
    """Calculate Tukey fences on one fitting sample, preserving decimal ties."""
    ordered = sorted((Decimal(str(float(v))) for v in values))
    q1, q2, q3 = (outcome_quartile(ordered, k) for k in (1, 2, 3))
    width = q3 - q1
    return dict(
        q1=float(q1),
        median=float(q2),
        q3=float(q3),
        lower=float(q1 - Decimal("1.5") * width),
        upper=float(q3 + Decimal("1.5") * width),
        active=width > 0,
    )


def robust_outside(values, rule):
    return (
        (values < rule["lower"]) | (values > rule["upper"])
        if rule["active"]
        else np.zeros(len(values), dtype=bool)
    )


# Equal-profile weights provide a sensitivity check on frequently repeated measurements.
def robust_weights(groups):
    """Give each original input group equal total scoring weight."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / counts[inverse.reshape(-1)]


def robust_scores(y, pred, group):
    if len(y) == 0:
        return dict(
            n=0,
            groups=0,
            MAE=None,
            RMSE=None,
            R2=None,
            group_MAE=None,
            group_RMSE=None,
            group_R2=None,
            bias=None,
            p95_absolute_error=None,
        )
    residual = pred - y
    w = robust_weights(group)
    return dict(
        n=len(y),
        groups=len(np.unique(group)),
        MAE=float(np.abs(residual).mean()),
        RMSE=float(np.sqrt((residual**2).mean())),
        R2=float(r2_score(y, pred)) if len(y) > 1 and np.ptp(y) > 0 else None,
        group_MAE=float(np.average(np.abs(residual), weights=w)),
        group_RMSE=float(np.sqrt(np.average(residual**2, weights=w))),
        group_R2=(
            float(r2_score(y, pred, sample_weight=w)) if len(y) > 1 and np.ptp(y) > 0 else None
        ),
        bias=float(residual.mean()),
        p95_absolute_error=float(np.quantile(np.abs(residual), 0.95)),
    )


def robust_native_importance(model, name, width):
    if name == "xgboost":
        gain = model.get_booster().get_score(importance_type="gain")
        a = np.array([gain.get(f"f{i}", 0.0) for i in range(width)])
        return a / a.sum() if a.sum() else a
    return model.feature_importances_


# Keep the validation rows fixed. Track possible profile matches after removing counters.
def robust_run(source, split, comparison, explanation, ablation, folder):
    x, y, codes, ids, meta, saved, params = explain_inputs(source, split, comparison)
    raw = split_load_rows(comparison / "oof_predictions.csv")
    groups = np.array([int(row["input_group"][1:]) for row in raw])
    if len(np.unique(groups)) != meta["development"]["groups"]:
        raise ValueError("Unexpected development groups.")
    for group in np.unique(groups):
        subset = groups == group
        if not np.all(x[subset] == x[subset][0]) or not np.all(y[subset] == y[subset][0]):
            raise ValueError(
                "Unique-profile sensitivity requires identical targets in each profile."
            )
    hashes = {}
    for directory, files in [
        (comparison, ["oof_predictions.csv", "fold_scores.csv", "tuning.csv"]),
        (explanation, ["run.json", "fold_importance.csv", "permutation_repeats.csv"]),
        (ablation, ["run.json", "ablation_oof.csv"]),
    ]:
        for name in files:
            hashes[str(directory.name) + "/" + name] = split_sha256(directory / name)
    for directory in (explanation, ablation):
        config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if (
            config["regression_csv_sha256"] != meta["regression_csv_sha256"]
            or config["assignments_sha256"] != meta["assignments_sha256"]
            or config["source_predictions_sha256"]
            != split_sha256(comparison / "oof_predictions.csv")
            or (config["source_parameters_sha256"] != split_sha256(comparison / "fold_scores.csv"))
            or (config["test_rows_scored"] != 0)
        ):
            raise ValueError("Previous interpretation inputs differ.")
    old_folds = split_load_rows(explanation / "fold_importance.csv")
    old_repeats = split_load_rows(explanation / "permutation_repeats.csv")
    old_ablation = split_load_rows(ablation / "ablation_oof.csv")
    no_counter_saved = {}
    for name in explain_MODELS:
        rows = [r for r in old_ablation if r["model"] == name]
        if [int(r["record_number"]) for r in rows] != list(ids):
            raise ValueError("Ablation row mismatch.")
        no_counter_saved[name] = np.array([float(r["all_disc_counts"]) for r in rows])
    _, counts = np.unique(groups, return_counts=True)
    group_size = dict(zip(np.unique(groups), counts))
    repeated = np.array([group_size[g] > 1 for g in groups])
    low, high, pressure_flag = (np.zeros(len(y), dtype=bool) for _ in range(3))
    quartiles = np.zeros(len(y), dtype=int)
    fitting = {}
    limits, decisions = ([], [])
    for fold in range(1, split_N_FOLDS + 1):
        train, val = (codes != fold, codes == fold)
        if np.intersect1d(groups[train], groups[val]).size:
            raise ValueError("Group overlap.")
        target_rule = robust_fences(y[train])
        rules = {"F08": target_rule}
        pressure_train_flag = np.zeros(train.sum(), dtype=bool)
        pressure_val_flag = np.zeros(val.sum(), dtype=bool)
        for fid in robust_PRESSURES:
            j = split_FEATURE_IDS.index(fid)
            rule = robust_fences(x[train, j])
            rules[fid] = rule
            pressure_train_flag |= robust_outside(x[train, j], rule)
            pressure_val_flag |= robust_outside(x[val, j], rule)
        for fid, rule in rules.items():
            limits.append(dict(fold=fold, feature=fid, fit_n=int(train.sum()), **rule))
        low[val] = y[val] < target_rule["lower"]
        high[val] = y[val] > target_rule["upper"]
        quartiles[val] = (
            np.searchsorted(
                [target_rule["q1"], target_rule["median"], target_rule["q3"]], y[val], side="left"
            )
            + 1
        )
        pressure_flag[val] = pressure_val_flag
        _, unique_indices = np.unique(groups[train], return_index=True)
        unique = np.zeros(train.sum(), dtype=bool)
        unique[unique_indices] = True
        target_keep = ~robust_outside(y[train], target_rule)
        fitting[fold] = {
            "reference": np.ones(train.sum(), dtype=bool),
            "unique_training": unique,
            "trim_target_training": target_keep,
            "trim_pressure_training": ~pressure_train_flag,
            "without_counters": np.ones(train.sum(), dtype=bool),
        }
        for i, rid in enumerate(ids[train]):
            decisions.append(
                dict(
                    fold=fold,
                    record_number=rid,
                    input_group=f"G{groups[train][i]:04d}",
                    keep_unique=bool(unique[i]),
                    keep_target_screen=bool(target_keep[i]),
                    keep_pressure_screen=bool(~pressure_train_flag[i]),
                )
            )
    for i, row in enumerate(raw):
        if float(row["training_lower_fence"]) != limits[(codes[i] - 1) * 8]["lower"] or (
            row["below_training_fence"] == "True"
        ) != bool(low[i]):
            raise ValueError("Previous low-target diagnosis disagrees.")
    flags = [
        dict(
            record_number=rid,
            input_group=f"G{groups[i]:04d}",
            fold=codes[i],
            observed_F08=y[i],
            below_training_fence=bool(low[i]),
            above_training_fence=bool(high[i]),
            pressure_flag=bool(pressure_flag[i]),
            training_quartile=quartiles[i],
            group_size=group_size[groups[i]],
        )
        for i, rid in enumerate(ids)
    ]
    predictions = {
        (s, m): saved[m].copy() if s == "reference" else np.full(len(y), np.nan)
        for s in robust_SCENARIOS
        for m in explain_MODELS
    }
    importance, repeats, fit_audit = ([], [], [])
    for row in old_folds:
        if row["kind"] == "feature":
            importance.append(
                dict(
                    scenario="reference",
                    model=row["model"],
                    fold=int(row["fold"]),
                    feature=row["block"],
                    n=int(row["n"]),
                    native_importance=float(row["native_importance"]),
                    permutation_delta_MAE=float(row["permutation_delta_MAE"]),
                    permutation_repeat_sd=float(row["permutation_repeat_sd"]),
                )
            )
    for row in old_repeats:
        if row["block"] in split_FEATURE_IDS:
            repeats.append(
                dict(
                    scenario="reference",
                    model=row["model"],
                    fold=int(row["fold"]),
                    feature=row["block"],
                    repeat=int(row["repeat"]),
                    delta_MAE=float(row["delta_MAE"]),
                )
            )
    columns = {
        s: [
            i
            for i, f in enumerate(split_FEATURE_IDS)
            if s != "without_counters" or f not in robust_COUNTERS
        ]
        for s in robust_SCENARIOS
    }
    overlaps = {s: ablate_reduced_overlap(x[:, columns[s]], codes) for s in robust_SCENARIOS}
    for fold in range(1, split_N_FOLDS + 1):
        train, val = (codes != fold, codes == fold)
        rng = np.random.default_rng(np.random.SeedSequence([split_SEED, fold]))
        order = np.stack([rng.permutation(val.sum()) for _ in range(explain_REPEATS)])
        for scenario in robust_SCENARIOS:
            keep = fitting[fold][scenario]
            cols = columns[scenario]
            xt, yt, xv, yv = (x[train][:, cols][keep], y[train][keep], x[val][:, cols], y[val])
            if len(yt) < 2:
                raise ValueError("Too few training records.")
            for name in explain_MODELS:
                gap = None
                if scenario != "reference":
                    model = compare_estimator(name, params[name, fold]).fit(xt, yt)
                    pred = model.predict(xv).astype(float)
                    predictions[scenario, name][val] = pred
                    if scenario == "without_counters":
                        gap = float(np.max(np.abs(pred - no_counter_saved[name][val])))
                        if gap > 1e-08:
                            raise ValueError(
                                "Counter-removal predictions disagree with prior refits."
                            )
                    native = robust_native_importance(model, name, len(cols))
                    base = float(np.abs(pred - yv).mean())
                    for j, original_col in enumerate(cols):
                        fid = split_FEATURE_IDS[original_col]
                        delta = explain_permutation(model, xv, yv, order, [j], base)
                        importance.append(
                            dict(
                                scenario=scenario,
                                model=name,
                                fold=fold,
                                feature=fid,
                                n=len(yv),
                                native_importance=float(native[j]),
                                permutation_delta_MAE=float(delta.mean()),
                                permutation_repeat_sd=float(delta.std(ddof=1)),
                            )
                        )
                        repeats.extend(
                            (
                                dict(
                                    scenario=scenario,
                                    model=name,
                                    fold=fold,
                                    feature=fid,
                                    repeat=i,
                                    delta_MAE=float(v),
                                )
                                for i, v in enumerate(delta, 1)
                            )
                        )
                fit_audit.append(
                    dict(
                        scenario=scenario,
                        model=name,
                        fold=fold,
                        original_fit_n=int(train.sum()),
                        fit_n=len(yt),
                        removed_n=int(train.sum()) - len(yt),
                        fit_groups=len(np.unique(groups[train][keep])),
                        validation_n=int(val.sum()),
                        validation_groups=len(np.unique(groups[val])),
                        features=len(cols),
                        reduced_overlap_rows=int(overlaps[scenario][val].sum()),
                        previous_counter_prediction_max_gap=gap,
                        parameters=json.dumps(params[name, fold], sort_keys=True),
                    )
                )
        print(
            f"Completed robustness fits and permutations for fold {fold}/{split_N_FOLDS}",
            flush=True,
        )
    segments = {
        "all": np.ones(len(y), dtype=bool),
        "low_target": low,
        "high_target": high,
        "target_inside_fences": ~(low | high),
        "pressure_flag": pressure_flag,
        "pressure_inside_fences": ~pressure_flag,
        "repeated_profile": repeated,
        "single_profile": ~repeated,
        **{f"training_quartile_{i}": quartiles == i for i in range(1, 5)},
    }
    pooled, folds, errors, tail, outrows, feature_scores = ([], [], [], [], [], [])
    for (scenario, name), pred in predictions.items():
        if not np.isfinite(pred).all():
            raise ValueError("Missing development predictions.")
        base = saved[name]
        abs_error = np.abs(pred - y)
        delta = abs_error - np.abs(base - y)
        valid = ~overlaps[scenario]
        fold_delta = []
        for k in range(1, split_N_FOLDS + 1):
            mask = codes == k
            change = float(delta[mask].mean())
            fold_delta.append(change)
            folds.append(
                dict(
                    scenario=scenario,
                    model=name,
                    fold=k,
                    **robust_scores(y[mask], pred[mask], groups[mask]),
                    delta_MAE=change,
                )
            )
        pooled.append(
            dict(
                scenario=scenario,
                model=name,
                **robust_scores(y, pred, groups),
                delta_MAE=float(delta.mean()),
                delta_MAE_percent=float(100 * delta.mean() / np.abs(base - y).mean()),
                delta_group_MAE=float(np.average(delta, weights=robust_weights(groups))),
                worse_folds=int(sum((v > 1e-12 for v in fold_delta))),
                delta_fold_sd=float(np.std(fold_delta, ddof=1)),
                reduced_overlap_rows=int(overlaps[scenario].sum()),
                no_overlap_n=int(valid.sum()),
                MAE_no_overlap=float(abs_error[valid].mean()),
                reference_MAE_no_overlap=float(np.abs(base[valid] - y[valid]).mean()),
                delta_MAE_no_overlap=float(delta[valid].mean()),
            )
        )
        for label, mask in segments.items():
            errors.append(
                dict(
                    scenario=scenario,
                    model=name,
                    segment=label,
                    **robust_scores(y[mask], pred[mask], groups[mask]),
                    absolute_error_share=float(abs_error[mask].sum() / abs_error.sum()),
                )
            )
        order = np.argsort(-abs_error, kind="stable")
        for portion in (0.01, 0.05, 0.1):
            n = int(np.ceil(len(y) * portion))
            top = order[:n]
            tail.append(
                dict(
                    scenario=scenario,
                    model=name,
                    top_fraction=portion,
                    n=n,
                    absolute_error_share=float(abs_error[top].sum() / abs_error.sum()),
                    low_target_records=int(low[top].sum()),
                    pressure_flag_records=int(pressure_flag[top].sum()),
                )
            )
        outrows.extend(
            (
                dict(
                    scenario=scenario,
                    model=name,
                    record_number=rid,
                    input_group=f"G{groups[i]:04d}",
                    fold=codes[i],
                    observed_F08=y[i],
                    prediction=pred[i],
                    residual=pred[i] - y[i],
                    absolute_error=abs_error[i],
                )
                for i, rid in enumerate(ids)
            )
        )
        for fid in [split_FEATURE_IDS[i] for i in columns[scenario]]:
            rows = [
                r
                for r in importance
                if r["scenario"] == scenario and r["model"] == name and (r["feature"] == fid)
            ]
            if len(rows) != split_N_FOLDS:
                raise ValueError("Incomplete feature importance.")
            feature_scores.append(
                dict(
                    scenario=scenario,
                    model=name,
                    feature=fid,
                    n=sum((r["n"] for r in rows)),
                    native_importance=float(
                        np.average(
                            [r["native_importance"] for r in rows], weights=[r["n"] for r in rows]
                        )
                    ),
                    permutation_delta_MAE=float(
                        np.average(
                            [r["permutation_delta_MAE"] for r in rows],
                            weights=[r["n"] for r in rows],
                        )
                    ),
                    permutation_fold_sd=float(
                        np.std([r["permutation_delta_MAE"] for r in rows], ddof=1)
                    ),
                )
            )
    for row in feature_scores:
        peers = [
            r
            for r in feature_scores
            if r["scenario"] == row["scenario"] and r["model"] == row["model"]
        ]
        row["permutation_rank"] = 1 + sum(
            (r["permutation_delta_MAE"] > row["permutation_delta_MAE"] for r in peers)
        )
        row["native_rank"] = 1 + sum(
            (r["native_importance"] > row["native_importance"] for r in peers)
        )
        own = [
            r
            for r in importance
            if r["scenario"] == row["scenario"]
            and r["model"] == row["model"]
            and (r["feature"] == row["feature"])
        ]
        row["permutation_first_folds"] = sum(
            (
                all(
                    (
                        r["permutation_delta_MAE"] <= f["permutation_delta_MAE"]
                        for r in importance
                        if r["scenario"] == row["scenario"]
                        and r["model"] == row["model"]
                        and (r["fold"] == f["fold"])
                    )
                )
                for f in own
            )
        )
    tables = dict(
        scores=pooled,
        fold_scores=folds,
        range_errors=errors,
        error_concentration=tail,
        oof_predictions=outrows,
        feature_importance=feature_scores,
        fold_importance=importance,
        permutation_repeats=repeats,
        fit_audit=fit_audit,
        fences=limits,
        training_decisions=decisions,
        validation_flags=flags,
    )
    for title, rows in tables.items():
        audit_write_csv(folder / (title + ".csv"), rows, list(rows[0]))
    config = dict(
        target="F08",
        features=meta["features"],
        seed=split_SEED,
        folds=split_N_FOLDS,
        models=explain_MODELS,
        scenarios=robust_SCENARIOS,
        repeats=explain_REPEATS,
        refits=2 * (len(robust_SCENARIOS) - 1) * split_N_FOLDS,
        development_rows=len(y),
        development_groups=len(np.unique(groups)),
        test_rows_used_for_training_tuning_or_scoring=0,
        regression_csv_sha256=meta["regression_csv_sha256"],
        assignments_sha256=meta["assignments_sha256"],
        source_hashes=hashes,
        scenario_design={
            "reference": "Reuse original complete-data out-of-fold predictions and importance.",
            "unique_training": "One original record per identical full-input profile in training only. Targets checked identical.",
            "trim_target_training": "Exclude training F08 outside its training-fold 1.5-IQR fences.",
            "trim_pressure_training": "Exclude training records outside at least one training-fold 1.5-IQR fence for the seven pressure inputs. Zero IQR disables that screen.",
            "without_counters": "Remove F12-F15 and refit on all training records.",
        },
        validation="All development observations evaluated, with paired errors and subgroup scores. No validation exclusions.",
        tuning="Fixed original full-model parameters within each fold. No retuning or automatic model choice.",
        scoring="Row-weighted primary. Also give each original full-input group equal total scoring weight.",
        importance="Native and 20 validation permutations only. No new SHAP calculation for sensitivity fits.",
        limitations="Descriptive internal development sensitivities. Overlapping folds and subgroups are not independent statistical trials. Existing full-table target exploration limits confirmatory testing.",
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        xgboost=xgboost.__version__,
    )
    (folder / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def robust_main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, path in [
        ("input", split_PREPARED),
        ("split", split_SPLIT_DIR),
        ("comparison", compare_DEST),
        ("explanation", stage_path("f08_explanation")),
        ("ablation", stage_path("f08_ablation")),
        ("output", robust_OUTPUT),
    ]:
        parser.add_argument(f"--{key}-dir", type=Path, default=path)
    args = parser.parse_args()
    paths = [
        getattr(args, key + "_dir").expanduser().resolve()
        for key in ("input", "split", "comparison", "explanation", "ablation", "output")
    ]
    *src, dest = paths
    if dest.exists():
        parser.error("Choose a fresh --output-dir to preserve previous results.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="robustness-stage-") as temporary:
        result = Path(temporary) / "result"
        result.mkdir()
        with threadpool_limits(limits=1):
            robust_run(*src, result)
        result.rename(dest)
    print(dest)


# ROBUST_PLOT: Plot aggregate F08 sensitivities and reference development residuals.
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, BoundaryNorm
from Step1_DataUnderstanding.step1_data_understanding import plt
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_FEATURE_IDS

robust_plot_DEFAULT = stage_path("f08_robustness")
robust_plot_SCENARIOS = [
    "reference",
    "unique_training",
    "trim_target_training",
    "trim_pressure_training",
    "without_counters",
]
robust_plot_LABELS = [
    "Reference",
    "Unique profiles\nin training",
    "F08 screen\nin training",
    "Pressure screen\nin training",
    "Without\nF12-F15",
]
robust_plot_MODELS = ["xgboost", "random_forest"]
robust_plot_NAMES = ["XGBoost", "Random forest"]
robust_plot_COLORS = ["#007F80", "#D46B2F"]
robust_plot_INK, robust_plot_GREY = ("#183442", "#647583")


def robust_plot_read(folder, name):
    return pd.read_csv(folder / (name + ".csv"))


def robust_plot_finish(fig, folder, name):
    fig.savefig(folder / name, dpi=170, facecolor="white")
    plt.close(fig)


def robust_plot_style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CED7DC")
    ax.tick_params(colors=robust_plot_GREY, labelsize=9)
    ax.set_axisbelow(True)


def robust_plot_scores_plot(folder):
    df = robust_plot_read(folder, "scores")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.5))
    fig.subplots_adjust(left=0.16, right=0.94, top=0.8, bottom=0.2, wspace=0.29)
    fig.suptitle(
        "F08 prediction under four training sensitivities",
        x=0.04,
        y=0.97,
        ha="left",
        fontsize=18,
        color=robust_plot_INK,
    )
    fig.text(
        0.04,
        0.89,
        "All 2,241 development records are scored. Training settings and validation folds are fixed.",
        color=robust_plot_GREY,
        fontsize=10,
    )
    for ax, key, title in zip(
        axes,
        ["MAE", "group_MAE"],
        ["Each record has equal weight", "Each full-input profile has equal total weight"],
    ):
        peak = 0.0
        for m, (model, label, color) in enumerate(
            zip(robust_plot_MODELS, robust_plot_NAMES, robust_plot_COLORS)
        ):
            values = (
                np.array(
                    [
                        df.loc[(df.scenario == s) & (df.model == model), key].item()
                        for s in robust_plot_SCENARIOS
                    ]
                )
                * 1000
            )
            peak = max(peak, float(values.max()))
            pos = np.arange(5) + (m - 0.5) * 0.3
            ax.barh(pos, values, height=0.26, color=color, label=label)
            for y, v in zip(pos, values):
                ax.annotate(
                    f"{v:.3f}",
                    (v, y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color=robust_plot_INK,
                )
        ax.set_xlim(0, peak * 1.25)
        ax.set_yticks(np.arange(5), robust_plot_LABELS)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=11, pad=12, color=robust_plot_INK)
        ax.set_xlabel("Out-of-fold MAE × 1,000", color=robust_plot_INK)
        ax.grid(axis="x", color="#E6EBEF")
        robust_plot_style(ax)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.17), ncol=2, frameon=False, fontsize=9)
    fig.text(
        0.04,
        0.035,
        "Screens use training-fold 1.5-IQR fences. Pressure screening covers seven input channels. No final model was selected here.",
        fontsize=9,
        color=robust_plot_GREY,
    )
    robust_plot_finish(fig, folder, "robustness_comparison.png")


def robust_plot_residual_plot(folder):
    pred = robust_plot_read(folder, "oof_predictions")
    flags = robust_plot_read(folder, "validation_flags")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.0), sharex="col", sharey="col")
    for ax in axes.ravel():
        ax.tick_params(labelbottom=True)
    reference = pred.loc[pred.scenario == "reference"]
    residual_limit = float(reference.residual.abs().max() * 1050)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.82, bottom=0.11, wspace=0.31, hspace=0.4)
    fig.suptitle(
        "Where the reference models make errors",
        x=0.04,
        y=0.97,
        ha="left",
        fontsize=19,
        color=robust_plot_INK,
    )
    fig.text(
        0.04,
        0.9,
        "One prediction per held-out development record. Red points are below the F08 fence learned in that fold.",
        color=robust_plot_GREY,
        fontsize=10,
    )
    for r, (model, label, color) in enumerate(
        zip(robust_plot_MODELS, robust_plot_NAMES, robust_plot_COLORS)
    ):
        df = pred.loc[(pred.model == model) & (pred.scenario == "reference")].merge(
            flags[["record_number", "below_training_fence"]],
            on="record_number",
            validate="one_to_one",
        )
        low = df.below_training_fence.astype(bool).to_numpy()
        plots = [
            (df.observed_F08, df.prediction, "Recorded F08", "Predicted F08"),
            (df.prediction, df.residual * 1000, "Predicted F08", "Prediction − record, × 1,000"),
            (df.observed_F08, df.absolute_error * 1000, "Recorded F08", "Absolute error × 1,000"),
        ]
        for c, (xx, yy, xlabel, ylabel) in enumerate(plots):
            ax = axes[r, c]
            ax.scatter(
                xx[~low], yy[~low], s=9, color=color, alpha=0.3, edgecolors="none", rasterized=True
            )
            ax.scatter(
                xx[low],
                yy[low],
                s=24,
                color="#BA393D",
                alpha=0.9,
                edgecolors="white",
                linewidths=0.3,
                zorder=4,
            )
            if c == 0:
                lo, hi = (min(xx.min(), yy.min()), max(xx.max(), yy.max()))
                ax.plot([lo, hi], [lo, hi], color=robust_plot_GREY, lw=1, linestyle="--")
                ax.set_xlim(lo - 0.006, hi + 0.006)
                ax.set_ylim(lo - 0.006, hi + 0.006)
            if c == 1:
                ax.axhline(0, color=robust_plot_GREY, lw=1, linestyle="--")
                ax.set_ylim(-residual_limit, residual_limit)
            ax.set_xlabel(xlabel, fontsize=10, color=robust_plot_INK)
            ax.set_ylabel(ylabel, fontsize=10, color=robust_plot_INK)
            ax.set_title(
                label if c == 0 else ["", "Signed residuals", "Error by outcome"][c],
                loc="left",
                fontsize=11,
                color=robust_plot_INK,
                pad=9,
            )
            robust_plot_style(ax)
    fig.text(
        0.04,
        0.035,
        "Residuals are prediction minus recorded value. Highlighting defines a descriptive subgroup and does not identify erroneous measurements.",
        color=robust_plot_GREY,
        fontsize=9,
    )
    robust_plot_finish(fig, folder, "residual_diagnostics.png")


def robust_plot_ranges_plot(folder):
    df = robust_plot_read(folder, "range_errors")
    ref = df.loc[df.scenario == "reference"]
    keys = [
        "low_target",
        "target_inside_fences",
        "pressure_flag",
        "pressure_inside_fences",
        "repeated_profile",
        "single_profile",
    ]
    labels = [
        "F08 below training fence",
        "F08 inside training fences",
        "Any pressure outside training fences",
        "All pressures inside training fences",
        "Repeated input profile",
        "Single input profile",
    ]
    fig, ax = plt.subplots(figsize=(11.7, 6.6))
    fig.subplots_adjust(left=0.37, right=0.94, top=0.77, bottom=0.19)
    fig.suptitle(
        "Reference errors across recorded conditions",
        x=0.04,
        y=0.96,
        ha="left",
        fontsize=18,
        color=robust_plot_INK,
    )
    fig.text(
        0.04,
        0.88,
        "Subgroups overlap. Counts refer to held-out records, including repeated observations.",
        fontsize=10,
        color=robust_plot_GREY,
    )
    top = 0
    for m, (model, label, color) in enumerate(
        zip(robust_plot_MODELS, robust_plot_NAMES, robust_plot_COLORS)
    ):
        values = (
            np.array(
                [ref.loc[(ref.model == model) & (ref.segment == s), "MAE"].item() for s in keys]
            )
            * 1000
        )
        top = max(top, values.max())
        pos = np.arange(len(keys)) + (m - 0.5) * 0.3
        ax.barh(pos, values, height=0.26, color=color, label=label)
        for y, v in zip(pos, values):
            ax.annotate(
                f"{v:.3f}",
                (v, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=robust_plot_INK,
            )
    counts = [
        int(ref.loc[(ref.model == robust_plot_MODELS[0]) & (ref.segment == s), "n"].item())
        for s in keys
    ]
    ax.set_yticks(np.arange(len(keys)), [f"{label}  (n={n:,})" for label, n in zip(labels, counts)])
    ax.set_xlim(0, top * 1.22)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-fold MAE × 1,000", color=robust_plot_INK)
    ax.grid(axis="x", color="#E6EBEF")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2, frameon=False, fontsize=10)
    robust_plot_style(ax)
    fig.text(
        0.04,
        0.035,
        "Target and pressure fences are calculated on the fitting side of each fold. All records remain in this reference evaluation.",
        color=robust_plot_GREY,
        fontsize=9,
    )
    robust_plot_finish(fig, folder, "range_errors.png")


def robust_plot_importance_plot(folder):
    df = robust_plot_read(folder, "feature_importance")
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 8.4))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.81, bottom=0.2, wspace=0.25)
    fig.suptitle(
        "Does the leading predictor change?",
        x=0.04,
        y=0.97,
        ha="left",
        fontsize=20,
        color=robust_plot_INK,
    )
    fig.text(
        0.04,
        0.91,
        "Permutation-importance rank on held-out records. Rank 1 is the largest increase in MAE.",
        color=robust_plot_GREY,
        fontsize=10,
    )
    cmap = ListedColormap(
        ["#006B70", "#2C8587", "#529D9D", "#80B8B5", "#A4CECA", "#CBE1DD", "#DFEDEA"]
    )
    cmap.set_bad("#F0F1F1")
    norm = BoundaryNorm([0.5, 1.5, 3.5, 5.5, 7.5, 10.5, 12.5, 15.5], cmap.N)
    for ax, model, label in zip(axes, robust_plot_MODELS, robust_plot_NAMES):
        matrix = np.full((len(split_FEATURE_IDS), len(robust_plot_SCENARIOS)), np.nan)
        for i, fid in enumerate(split_FEATURE_IDS):
            for j, s in enumerate(robust_plot_SCENARIOS):
                cell = df.loc[
                    (df.model == model) & (df.scenario == s) & (df.feature == fid),
                    "permutation_rank",
                ]
                if len(cell):
                    matrix[i, j] = int(cell.item())
        ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                "—" if not np.isfinite(v) else str(int(v)),
                ha="center",
                va="center",
                color="white" if v <= 3 else robust_plot_INK,
                fontsize=10,
            )
        ax.set_yticks(np.arange(len(split_FEATURE_IDS)), split_FEATURE_IDS, color=robust_plot_INK)
        ax.set_xticks(
            np.arange(5),
            ["Reference", "Unique\ntraining", "F08\nscreen", "Pressure\nscreen", "Without\ncounts"],
            fontsize=9,
            color=robust_plot_INK,
        )
        ax.set_title(label, loc="left", fontsize=13, pad=13, color=robust_plot_INK)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(
        0.04,
        0.08,
        "F10 = Inlet wind blade pressure. F09 = Downwind knife 4 pressure. F05 = CF2 grinding press-in volume.",
        color=robust_plot_GREY,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.04,
        "Shading indicates rank. Grey cells indicate removed inputs. Fold-specific hyperparameters were reused without retuning.",
        color=robust_plot_GREY,
        fontsize=9,
    )
    robust_plot_finish(fig, folder, "importance_stability.png")


def robust_plot_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=robust_plot_DEFAULT)
    args = parser.parse_args()
    folder = args.input_dir.expanduser().resolve()
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12}):
        for draw in [
            robust_plot_scores_plot,
            robust_plot_residual_plot,
            robust_plot_ranges_plot,
            robust_plot_importance_plot,
        ]:
            draw(folder)
    print(folder)


def main():
    """Run this stage or one named component."""
    stage_cli(
        __doc__,
        {
            "analyse": lambda argv: invoke(robust_main, argv),
            "plot": lambda argv: invoke(robust_plot_main, argv),
        },
    )


if __name__ == "__main__":
    main()
