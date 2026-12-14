"""Step6 FeatureImportanceAndSHAP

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


# EXPLAIN: Rebuild the two tree models on each outer fold and explain held-out predictions.
import argparse
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import numpy as np
import shap
import sklearn
import xgboost as xgb
from threadpoolctl import threadpool_limits
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_PREPARED
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SPLIT_DIR
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_FEATURE_IDS
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SEED
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_N_FOLDS
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_load_development
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_load_rows
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_sha256
from Step5_ModelComparison.step5_model_comparison import compare_DEST
from Step5_ModelComparison.step5_model_comparison import compare_GRIDS
from Step5_ModelComparison.step5_model_comparison import compare_estimator
from Step1_DataUnderstanding.step1_data_understanding import audit_average_ranks
from Step1_DataUnderstanding.step1_data_understanding import audit_write_csv

explain_OUTPUT = stage_path("f08_explanation")
explain_MODELS = ("xgboost", "random_forest")
explain_REPEATS = 20
explain_GROUPS = {
    "grinding_pressure": ["F02", "F04"],
    "inlet_pressure": ["F10", "F11"],
    "paired_disc_counts": ["F12", "F14"],
    "all_disc_counts": ["F12", "F13", "F14", "F15"],
    "shared_low_pressure": ["F09", "F10", "F11", "F17"],
    "knife_and_blade_pressure": ["F06", "F07", "F09", "F10", "F11", "F16", "F17"],
    "correlated_pressure": ["F10", "F11", "F17"],
}
explain_BLOCKS = {**{fid: [fid] for fid in split_FEATURE_IDS}, **explain_GROUPS}
explain_COLUMNS = {
    block: [split_FEATURE_IDS.index(fid) for fid in members]
    for block, members in explain_BLOCKS.items()
}


def explain_inputs(prepared, split, comparison):
    """Reject any mismatch with the saved nested-validation runs before fitting."""
    x, y, groups, codes, ids, meta = split_load_development(prepared, split)
    run = json.loads((comparison / "run.json").read_text(encoding="utf-8"))
    for key in ("assignments_sha256", "regression_csv_sha256"):
        if run[key] != meta[key]:
            raise ValueError(f"The comparison changed: {key}")
    oof = split_load_rows(comparison / "oof_predictions.csv")
    if (
        len(oof) != len(y)
        or run["inputs"] != meta["features"]
        or run["seed"] != split_SEED
        or (run["test_rows_used_for_training_tuning_or_scoring"] != 0)
    ):
        raise ValueError("Development records or model settings changed.")
    for i, row in enumerate(oof):
        if (
            int(row["record_number"]) != ids[i]
            or row["input_group"] != f"G{groups[i]:04d}"
            or int(row["validation_fold"]) != codes[i]
            or (float(row["observed_F08"]) != y[i])
        ):
            raise ValueError("The comparison and development records are misaligned.")
    saved = {model: np.array([float(row[model]) for row in oof]) for model in explain_MODELS}
    folds = split_load_rows(comparison / "fold_scores.csv")
    tuning = split_load_rows(comparison / "tuning.csv")
    params = {}
    for k in range(1, split_N_FOLDS + 1):
        if np.intersect1d(groups[codes != k], groups[codes == k]).size:
            raise ValueError("Overlapping outer groups.")
        for model in explain_MODELS:
            (row,) = [r for r in folds if r["model"] == model and int(r["fold"]) == k]
            trials = [r for r in tuning if r["model"] == model and int(r["outer_fold"]) == k]
            best = min(trials, key=lambda r: float(r["inner_MAE"]))
            settings = json.loads(row["parameters"])
            if (
                settings not in compare_GRIDS[model]
                or settings != json.loads(best["parameters"])
                or best["selected"] != "True"
                or (len(trials) != len(compare_GRIDS[model]))
            ):
                raise ValueError("Parameters disagree with inner validation.")
            params[model, k] = settings
    return (x, y, codes, ids, meta, saved, params)


def explain_blocks(meta):
    names = dict(zip(split_FEATURE_IDS, meta["features"]))
    return {
        key: dict(
            block=key,
            kind="feature" if key in names else "group",
            members=" ".join(member_ids),
            label=names.get(key, key.replace("_", " ")),
        )
        for key, member_ids in explain_BLOCKS.items()
    }


def explain_contributions(model, name, val):
    """Exact tree-path-dependent contributions on the raw regression output scale."""
    if name == "xgboost":
        matrix = xgb.DMatrix(val, nthread=1)
        phi = model.get_booster().predict(matrix, pred_contribs=True, approx_contribs=False)
        return (phi[:, :-1].astype(float), phi[:, -1].astype(float))
    explainer = shap.TreeExplainer(
        model, feature_perturbation="tree_path_dependent", model_output="raw"
    )
    phi = explainer.shap_values(val, check_additivity=True, approximate=False)
    base = float(np.asarray(explainer.expected_value).item())
    return (np.asarray(phi, dtype=float), np.full(len(val), base))


# A shuffled feature disrupts its relationship with other channels as well as the target.
def explain_permutation(model, x, y, order, cols, original_mae):
    """Apply the same row permutation to all columns in a block, within one validation fold."""
    altered = np.tile(x, (len(order), 1))
    altered[:, cols] = x[order.ravel()][:, cols]
    estimates = model.predict(altered).astype(float).reshape(len(order), len(y))
    return np.abs(estimates - y).mean(axis=1) - original_mae


def explain_summarise_effects(details, names):
    results = []
    for model in explain_MODELS:
        for key in explain_BLOCKS:
            rows = [r for r in details if r["model"] == model and r["block"] == key]
            weights = [r["n"] for r in rows]

            def mean(col):
                return float(np.average([r[col] for r in rows], weights=weights))

            deltas = [r["permutation_delta_MAE"] for r in rows]
            results.append(
                dict(
                    model=model,
                    **names[key],
                    n=sum(weights),
                    permutation_delta_MAE=mean("permutation_delta_MAE"),
                    permutation_fold_sd=float(np.std(deltas, ddof=1)),
                    positive_folds=int(sum((v > 0 for v in deltas))),
                    mean_abs_SHAP=mean("mean_abs_SHAP"),
                    native_importance=(
                        mean("native_importance") if key in split_FEATURE_IDS else None
                    ),
                )
            )
    for model in explain_MODELS:
        single = [r for r in results if r["model"] == model and r["kind"] == "feature"]
        for col in ("permutation_delta_MAE", "mean_abs_SHAP", "native_importance"):
            for row in single:
                row[col + "_rank"] = 1 + sum((other[col] > row[col] for other in single))
    return results


# Use the settings saved for each outer fold and compare refits to its stored predictions.
def explain_run(prepared, split, comparison, folder):
    x, y, codes, ids, meta, saved, params = explain_inputs(prepared, split, comparison)
    descriptions = explain_blocks(meta)
    details, local, repeats, checks, correlations = ([], [], [], [], [])
    for fold in range(1, split_N_FOLDS + 1):
        fit, val = (codes != fold, codes == fold)
        xt, xv, yt, yv = (x[fit], x[val], y[fit], y[val])
        rho = np.corrcoef(np.apply_along_axis(audit_average_ranks, 0, xt), rowvar=False)
        for i, j in zip(*np.triu_indices(x.shape[1], 1)):
            correlations.append(
                dict(
                    fold=fold,
                    left=split_FEATURE_IDS[i],
                    right=split_FEATURE_IDS[j],
                    training_spearman=rho[i, j],
                )
            )
        rng = np.random.default_rng(np.random.SeedSequence([split_SEED, fold]))
        order = np.stack([rng.permutation(len(xv)) for _ in range(explain_REPEATS)])
        for name in explain_MODELS:
            model = compare_estimator(name, params[name, fold]).fit(xt, yt)
            pred = model.predict(xv).astype(float)
            difference = float(np.max(np.abs(pred - saved[name][val])))
            if not np.isfinite(difference) or difference > 1e-08:
                raise ValueError(f"OOF prediction mismatch for {name}, fold {fold}.")
            phi, base = explain_contributions(model, name, xv)
            gap = float(np.max(np.abs(base + phi.sum(axis=1) - pred)))
            if phi.shape != xv.shape or not np.isfinite(gap) or gap > 2e-06:
                raise ValueError(f"SHAP additivity check failed for {name}, fold {fold}.")
            baseline = float(np.abs(yv - pred).mean())
            checks.append(
                dict(
                    fold=fold,
                    model=name,
                    n=len(yv),
                    base_MAE=baseline,
                    max_prediction_gap=difference,
                    max_additivity_gap=gap,
                )
            )
            for i, rid in enumerate(ids[val]):
                local.append(
                    dict(
                        model=name,
                        fold=fold,
                        record_number=rid,
                        base_value=base[i],
                        prediction=pred[i],
                        **dict(zip(split_FEATURE_IDS, phi[i])),
                    )
                )
            if name == "xgboost":
                gain = model.get_booster().get_score(importance_type="gain")
                native = np.array([gain.get(f"f{i}", 0.0) for i in range(x.shape[1])])
                native = native / native.sum()
            else:
                native = model.feature_importances_
            for key, cols in explain_COLUMNS.items():
                changes = explain_permutation(model, xv, yv, order, cols, baseline)
                if not np.isfinite(changes).all():
                    raise ValueError("Nonfinite permutation results.")
                repeats.extend(
                    (
                        dict(model=name, fold=fold, block=key, repeat=i, delta_MAE=v)
                        for i, v in enumerate(changes, 1)
                    )
                )
                details.append(
                    dict(
                        model=name,
                        fold=fold,
                        **descriptions[key],
                        n=len(yv),
                        permutation_delta_MAE=float(changes.mean()),
                        permutation_repeat_sd=float(changes.std(ddof=1)),
                        mean_abs_SHAP=float(np.abs(phi[:, cols].sum(axis=1)).mean()),
                        native_importance=float(native[cols[0]]) if len(cols) == 1 else None,
                    )
                )
            print(f"Verified and explained {name}, fold {fold}/{split_N_FOLDS}", flush=True)
    total = explain_summarise_effects(details, descriptions)
    single = [r for r in total if r["kind"] == "feature"]
    grouped = [r for r in total if r["kind"] == "group"]
    for table in (single, grouped):
        table.sort(key=lambda r: (explain_MODELS.index(r["model"]), -r["permutation_delta_MAE"]))
    tables = dict(
        feature_importance=single,
        group_importance=grouped,
        fold_importance=details,
        permutation_repeats=repeats,
        shap_oof=local,
        checks=checks,
        training_correlations=correlations,
    )
    for name, rows in tables.items():
        audit_write_csv(folder / f"{name}.csv", rows, list(rows[0]))
    log = dict(
        models=explain_MODELS,
        target=meta["target"],
        features=meta["features"],
        seed=split_SEED,
        folds=split_N_FOLDS,
        validation_records=len(ids),
        test_rows_scored=0,
        regression_csv_sha256=meta["regression_csv_sha256"],
        assignments_sha256=meta["assignments_sha256"],
        source_predictions_sha256=split_sha256(comparison / "oof_predictions.csv"),
        source_parameters_sha256=split_sha256(comparison / "fold_scores.csv"),
        groups=explain_GROUPS,
        repeats=explain_REPEATS,
        permutation="Validation rows within each fold. Matched draws across models and blocks.",
        shap="Exact tree-path-dependent TreeSHAP. XGBoost native contributions and RF TreeExplainer.",
        group_shap="Mean absolute value of the row-wise sum of member contributions.",
        native="Training-only normalized mean split gain for XGBoost, impurity decrease for RF.",
        pooling="Outer validation record counts as fold weights. Fold SD is descriptive.",
        numpy=np.__version__,
        shap_version=shap.__version__,
        xgboost=xgb.__version__,
        sklearn=sklearn.__version__,
        python=platform.python_version(),
    )
    (folder / "run.json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")


def explain_execute(function, default_output, description):
    parser = argparse.ArgumentParser(description=description)
    for field, path in [
        ("input", split_PREPARED),
        ("split", split_SPLIT_DIR),
        ("comparison", compare_DEST),
        ("output", default_output),
    ]:
        parser.add_argument(f"--{field}-dir", type=Path, default=path)
    args = parser.parse_args()
    source, split, comparison, dest = (
        p.expanduser().resolve()
        for p in (args.input_dir, args.split_dir, args.comparison_dir, args.output_dir)
    )
    if dest.exists():
        parser.error("Use a fresh --output-dir to preserve previous results.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="f08-stage-") as temp:
        folder = Path(temp) / "result"
        folder.mkdir()
        with threadpool_limits(limits=1):
            function(source, split, comparison, folder)
        folder.rename(dest)
    print(dest)


# ABLATE: Refit both tree models without each feature and each predefined group.
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_N_FOLDS
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SEED
from Step5_ModelComparison.step5_model_comparison import compare_estimator
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_sha256
from Step1_DataUnderstanding.step1_data_understanding import audit_write_csv
from Step4_ValidationAndBaseline.step4_validation_and_baseline import baseline_metrics


def ablate_reduced_overlap(x_reduced, folds):
    """Flag validation rows that also occur on the fitting side after dropping fields."""
    _, group = np.unique(x_reduced, axis=0, return_inverse=True)
    group = group.reshape(-1)
    flag = np.zeros(len(folds), dtype=bool)
    for k in range(1, split_N_FOLDS + 1):
        val = folds == k
        flag[val] = np.isin(group[val], group[~val])
    return flag


def ablate_contrast(y, full, without, overlap):
    """Compare paired errors on all rows and on the same rows without reduced-profile overlap."""
    base, drop = (baseline_metrics(y, full), baseline_metrics(y, without))
    delta = np.abs(y - without) - np.abs(y - full)
    return dict(
        n=len(y),
        full_MAE=base["MAE"],
        without_MAE=drop["MAE"],
        delta_MAE=drop["MAE"] - base["MAE"],
        without_RMSE=drop["RMSE"],
        without_R2=drop["R2"],
        overlap_rows=int(overlap.sum()),
        delta_MAE_no_overlap=float(delta[~overlap].mean()) if (~overlap).any() else None,
    )


def ablate_ablate_one(name, block, x, y, codes, settings, full):
    reduced = np.delete(x, explain_COLUMNS[block], axis=1)
    overlap = ablate_reduced_overlap(reduced, codes)
    predictions = np.full(len(y), np.nan)
    folds = []
    for fold in range(1, split_N_FOLDS + 1):
        train, val = (codes != fold, codes == fold)
        model = compare_estimator(name, settings[name, fold])
        model.fit(reduced[train], y[train])
        predictions[val] = model.predict(reduced[val])
        folds.append(
            dict(
                model=name,
                block=block,
                fold=fold,
                **ablate_contrast(y[val], full[val], predictions[val], overlap[val]),
            )
        )
    if not np.isfinite(predictions).all():
        raise ValueError("Incomplete ablation predictions.")
    change = ablate_contrast(y, full, predictions, overlap)
    deltas = [r["delta_MAE"] for r in folds]
    change["positive_folds"] = int(sum((d > 0 for d in deltas)))
    change["delta_fold_sd"] = float(np.std(deltas, ddof=1))
    return (block, change, folds, predictions)


# Refitting lets the remaining channels substitute for an omitted signal.
def ablate_run(prepared, split, comparison, folder):
    x, y, codes, ids, meta, actual, settings = explain_inputs(prepared, split, comparison)
    labels = explain_blocks(meta)
    summaries, detail, output = ([], [], [])
    for name in explain_MODELS:
        original = actual[name]
        predictions = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(ablate_ablate_one, name, b, x, y, codes, settings, original)
                for b in explain_BLOCKS
            ]
            for n, job in enumerate(jobs, 1):
                block, change, folds, pred = job.result()
                predictions[block] = pred
                summaries.append(dict(model=name, **labels[block], **change))
                detail.extend(folds)
                if n % 5 == 0 or n == len(jobs):
                    print(f"{name}: {n}/{len(jobs)} ablations completed", flush=True)
        for i, rid in enumerate(ids):
            output.append(
                dict(
                    model=name,
                    record_number=rid,
                    fold=codes[i],
                    full_model=original[i],
                    **{block: values[i] for block, values in predictions.items()},
                )
            )
    summaries.sort(key=lambda r: (explain_MODELS.index(r["model"]), r["kind"], -r["delta_MAE"]))
    for title, rows in (
        ("ablation_scores", summaries),
        ("ablation_folds", detail),
        ("ablation_oof", output),
    ):
        audit_write_csv(folder / f"{title}.csv", rows, list(rows[0]))
    info = dict(
        target=meta["target"],
        models=explain_MODELS,
        groups=explain_GROUPS,
        seed=split_SEED,
        folds=split_N_FOLDS,
        reduced_model_fits=len(detail),
        test_rows_scored=0,
        source_predictions_sha256=split_sha256(comparison / "oof_predictions.csv"),
        source_parameters_sha256=split_sha256(comparison / "fold_scores.csv"),
        assignments_sha256=meta["assignments_sha256"],
        regression_csv_sha256=meta["regression_csv_sha256"],
        ablation="Refit on the same outer training rows with original fold settings, without retuning.",
        effect="OOF MAE without a block minus full-model OOF MAE on identical rows.",
        overlap="Paired sensitivity also compares errors on rows with no exact reduced input match in training.",
    )
    (folder / "run.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


# INTERPRET: Create F08 cross-model evidence tables, permutation charts and held-out SHAP plots.
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_FEATURE_IDS
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SEED
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_PREPARED
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_SPLIT_DIR
from Step4_ValidationAndBaseline.step4_validation_and_baseline import split_load_development

interpret_INK, interpret_MID, interpret_GRID = ("#132D42", "#476276", "#DDE7ED")
interpret_TEAL, interpret_ORANGE = ("#007970", "#BB4B1A")
interpret_CMAP = LinearSegmentedColormap.from_list("relative", ["#166CC2", "#8055A5", "#DA2853"])
interpret_MODELS = ["xgboost", "random_forest"]
interpret_TITLES = ["XGBoost", "Random forest"]
interpret_SHORT = {
    "F02": "TFT grinding pressure",
    "F03": "Grinding speed",
    "F04": "CF2 grinding pressure",
    "F05": "CF2 press-in volume",
    "F06": "Wind blade 3 pressure",
    "F07": "Wind blade 4 pressure",
    "F09": "Downwind knife 4 pressure",
    "F10": "Inlet wind blade pressure",
    "F11": "Inlet downwind knife pressure",
    "F12": "TFT-A disc count",
    "F13": "TFT-B disc count",
    "F14": "CF2-A disc count",
    "F15": "CF2-B disc count",
    "F16": "Upper water knife 2 pressure",
    "F17": "Down feeding knife pressure",
}
interpret_BLOCK_NAMES = {
    "grinding_pressure": "Grinding pressure pair",
    "inlet_pressure": "Inlet pressure pair",
    "paired_disc_counts": "TFT-A and CF2-A counts",
    "all_disc_counts": "All four disc counts",
    "shared_low_pressure": "Four pressure channels",
    "correlated_pressure": "Pressure trio",
    "knife_and_blade_pressure": "Knife and blade pressures",
}


def interpret_short_name(fid):
    return f"{fid}   {interpret_SHORT[fid]}"


def interpret_read(folder, name):
    return pd.read_csv(folder / f"{name}.csv", encoding="utf-8-sig")


def interpret_combine(explain, ablate, folder):
    """Join signed effects on stable field IDs. Keep negative changes and ties."""
    merged = []
    for kind in ("feature", "group"):
        a = interpret_read(explain, kind + "_importance")
        b = interpret_read(ablate, "ablation_scores")
        b = b[b.kind == kind].rename(
            columns={"positive_folds": "ablation_positive_folds", "n": "ablation_n"}
        )
        joined = a.merge(
            b, on=["model", "kind", "block", "members", "label"], how="inner", validate="one_to_one"
        )
        if (
            len(joined) != len(a)
            or len(joined) != len(b)
            or (not (joined.n == joined.ablation_n).all())
        ):
            raise ValueError("Incomplete cross-model evidence.")
        joined = joined.rename(
            columns={
                "delta_MAE": "ablation_delta_MAE",
                "positive_folds": "permutation_positive_folds",
            }
        )
        joined["ablation_rank"] = (
            joined.groupby("model")
            .ablation_delta_MAE.rank(ascending=False, method="min")
            .astype(int)
        )
        joined.to_csv(folder / f"{kind}_evidence.csv", index=False, encoding="utf-8-sig")
        merged.append(joined)
    return merged


def interpret_finish(fig, path):
    fig.savefig(path, dpi=175, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


def interpret_tidy(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#B9CBD7")
    ax.tick_params(length=0, labelsize=9.6, colors=interpret_MID, pad=6)
    ax.set_axisbelow(True)


def interpret_effects(df, group, path):
    """Plot MAE changes for both perturbation and deletion with refitting."""
    left = df[df.model == interpret_MODELS[0]].sort_values("permutation_delta_MAE", ascending=False)
    order = left.block.tolist()
    names = (
        [f"{interpret_BLOCK_NAMES[k]}\n{m}" for k, m in zip(order, left.members)]
        if group
        else [interpret_short_name(fid) for fid in order]
    )
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.7 if group else 9.2), sharey=True)
    fig.subplots_adjust(left=0.263, right=0.98, bottom=0.165, top=0.8, wspace=0.12)
    fig.text(
        0.038,
        0.929,
        "F08    "
        + ("Related inputs evaluated together" if group else "Importance of individual inputs"),
        color=interpret_INK,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.038,
        0.875,
        "Increase in out-of-fold MAE, multiplied by 1,000. Larger positive changes indicate greater loss of accuracy.",
        fontsize=11.7,
        color=interpret_MID,
    )
    for ax, col, title in zip(
        axes,
        ["permutation_delta_MAE", "ablation_delta_MAE"],
        ["Shuffle validation values", "Remove inputs and refit"],
    ):
        y = np.arange(len(order))
        vals = [
            df[df.model == name].set_index("block").loc[order, col].to_numpy() * 1000
            for name in interpret_MODELS
        ]
        hi, lo = (np.max(vals), min(0.0, np.min(vals)))
        span = max(hi - lo, 1e-06)
        ax.set_xlim(lo - (0.14 if lo < 0 else 0.045) * span, hi + 0.16 * span)
        for i in range(len(y)):
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#F4F8FA", zorder=-2)
        ax.axvline(0, color="#91A7B5", lw=1)
        for j, (v, color, name) in enumerate(
            zip(vals, [interpret_TEAL, interpret_ORANGE], interpret_TITLES)
        ):
            where = y + (j - 0.5) * 0.36
            ax.hlines(where, np.zeros(len(y)), v, colors=color, lw=2, alpha=0.73)
            ax.scatter(v, where, color=color, label=name, marker=("o", "D")[j], s=25, zorder=3)
            for p, z in zip(where, v):
                text = f"{z:.3f}" if abs(z) >= 0.0005 else "≈0"
                ax.text(
                    z + (-0.021 if z < 0 else 0.021) * span,
                    p,
                    text,
                    color=color,
                    va="center",
                    ha="right" if z < 0 else "left",
                    fontsize=8.5,
                )
        ax.set_title(title, fontsize=13, weight="bold", color=interpret_INK, loc="left", pad=12)
        interpret_tidy(ax)
        ax.set_ylim(len(y) - 0.5, -0.5)
    axes[0].set_yticks(y, names, fontsize=9.6, color=interpret_INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.033, 0.073),
        ncol=2,
        frameon=False,
        fontsize=11,
        handletextpad=0.3,
    )
    note = (
        "Each group shares one row permutation. Groups overlap, so changes cannot be added."
        if group
        else "Rows are ordered by XGBoost permutation error. Correlated inputs may substitute for one another after refitting."
    )
    fig.text(0.039, 0.038, note, fontsize=10.7, color=interpret_MID)
    interpret_finish(fig, path)


def interpret_offsets(v, rng, span):
    """Stack nearby horizontal positions symmetrically with a fixed jitter seed."""
    bins = np.floor(v / max(span / 135, 1e-12)).astype(int)
    jitter = np.zeros(len(v))
    for b in np.unique(bins):
        ids = rng.permutation(np.flatnonzero(bins == b))
        width = min(0.34, 0.009 * len(ids))
        jitter[ids] = np.linspace(-width, width, len(ids)) if len(ids) > 1 else 0
    return jitter


def interpret_summary_plot(name, x, phi, order, path):
    fig, ax = plt.subplots(figsize=(14.6, 9.2))
    fig.subplots_adjust(left=0.265, right=0.825, top=0.83, bottom=0.16)
    fig.text(
        0.035, 0.935, f"F08    {name} SHAP summary", color=interpret_INK, weight="bold", fontsize=22
    )
    fig.text(
        0.035,
        0.878,
        f"Each point represents one of {len(x):,} held-out development records. Values to the right raise the model estimate.",
        color=interpret_MID,
        fontsize=11.7,
    )
    rng = np.random.default_rng(split_SEED)
    lim = phi[order].to_numpy() * 1000
    span = float(np.ptp(np.arcsinh(lim)))
    ax.set_xscale("asinh", linear_width=1.0)
    ticks = [-80, -40, -20, -10, -5, -2, -1, 0, 1, 2, 5, 10]
    ticks = [t for t in ticks if lim.min() * 1.25 <= t <= lim.max() * 1.25]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlim(lim.min() * 1.14, lim.max() * 1.14)
    ax.axvline(0, color="#6D8191", lw=1.1)
    for j, fid in enumerate(order):
        values, sv = (x[fid].to_numpy(), lim[:, j])
        lower, upper = np.quantile(values, [0.05, 0.95])
        if lower == upper:
            lower, upper = (values.min(), values.max())
        colors = Normalize(vmin=lower, vmax=upper, clip=True)(values)
        p = rng.permutation(len(values))
        yy = j + interpret_offsets(np.arcsinh(sv), rng, span)
        ax.axhline(j, color=interpret_GRID, lw=0.65, zorder=-2)
        ax.scatter(
            sv[p],
            yy[p],
            s=6,
            c=colors[p],
            vmin=0,
            vmax=1,
            cmap=interpret_CMAP,
            linewidths=0,
            alpha=0.58,
            rasterized=True,
        )
        ax.text(
            1.076,
            j,
            f"{np.abs(sv).mean():.3f}",
            fontsize=10.7,
            color=interpret_INK,
            ha="right",
            va="center",
            transform=ax.get_yaxis_transform(),
        )
    ax.text(
        1.08,
        1.02,
        "Mean |SHAP|",
        ha="right",
        transform=ax.transAxes,
        fontsize=10,
        color=interpret_INK,
        weight="bold",
    )
    ax.set_ylim(len(order) - 0.5, -0.5)
    interpret_tidy(ax)
    ax.set_yticks(
        range(len(order)),
        [interpret_short_name(fid) for fid in order],
        color=interpret_INK,
        fontsize=10.5,
    )
    ax.set_xlabel(
        "SHAP contribution to F08  (× 1,000, inverse hyperbolic sine scale)",
        color=interpret_INK,
        labelpad=9,
        fontsize=11,
    )
    cb = fig.colorbar(
        plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=interpret_CMAP),
        cax=fig.add_axes([0.911, 0.258, 0.012, 0.45]),
    )
    cb.set_ticks([0, 1], labels=["Low", "High"])
    cb.set_label("Relative input value", color=interpret_INK, labelpad=5, fontsize=10.5)
    cb.ax.tick_params(length=0, labelsize=10, colors=interpret_MID)
    cb.outline.set_visible(False)
    fig.text(
        0.035,
        0.042,
        "Colour is scaled within each input. The vertical spread separates overlapping records. The horizontal scale compresses large values. Labels show thousandths of the F08 unit.",
        color=interpret_MID,
        fontsize=10.2,
    )
    interpret_finish(fig, path)


def interpret_dependence(name, x, phi, order, path):
    """Plot all OOF observations and means over bins containing similar input values."""
    fig, axes = plt.subplots(2, 2, figsize=(13.9, 9.1))
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.135, top=0.805, hspace=0.49, wspace=0.23)
    fig.text(
        0.045,
        0.93,
        f"F08    {name} SHAP dependence",
        fontsize=21.5,
        weight="bold",
        color=interpret_INK,
    )
    fig.text(
        0.045,
        0.875,
        "Four leading inputs by mean absolute SHAP. Blue points show individual contributions. Orange diamonds show bin means.",
        color=interpret_MID,
        fontsize=11.4,
    )
    for ax, fid in zip(axes.flat, order[:4]):
        v, sv = (x[fid], phi[fid] * 1000)
        work = pd.DataFrame({"value": v, "contribution": sv})
        bins = v if v.nunique() <= 15 else pd.qcut(v, 12, duplicates="drop")
        avg = work.groupby(bins, observed=True).mean()
        ax.scatter(v, sv, s=8, color="#236891", alpha=0.23, linewidths=0, rasterized=True)
        ax.axhline(0, color="#718999", linestyle="--", lw=1)
        ax.scatter(
            avg.value,
            avg.contribution,
            s=31,
            color=interpret_ORANGE,
            marker="D",
            edgecolor="white",
            linewidth=0.5,
            zorder=5,
        )
        ax.set_title(
            interpret_short_name(fid),
            loc="left",
            color=interpret_INK,
            fontsize=12.4,
            weight="bold",
            pad=10,
        )
        ax.set_xlabel("Recorded input", color=interpret_MID, labelpad=5)
        ax.set_ylabel("SHAP  (× 1,000)", color=interpret_MID, labelpad=6)
        interpret_tidy(ax)
        ax.grid(axis="y", color=interpret_GRID, lw=0.65)
        ax.margins(x=0.055, y=0.1)
    fig.text(
        0.045,
        0.038,
        "Contributions are relative to each fitted model’s baseline. Patterns reflect observed inputs and cannot establish a causal response.",
        fontsize=10.7,
        color=interpret_MID,
    )
    interpret_finish(fig, path)


def interpret_run(prepared, split, explain, ablate, folder):
    data, _, _, k, ids, meta = split_load_development(prepared, split)
    settings = [
        json.loads((src / "run.json").read_text(encoding="utf-8")) for src in (explain, ablate)
    ]
    for key in (
        "assignments_sha256",
        "regression_csv_sha256",
        "source_predictions_sha256",
        "source_parameters_sha256",
        "groups",
    ):
        if settings[0][key] != settings[1][key] or (
            key in ("assignments_sha256", "regression_csv_sha256") and settings[0][key] != meta[key]
        ):
            raise ValueError(f"Evidence used different inputs: {key}")
    x = pd.DataFrame(data, columns=split_FEATURE_IDS)
    single, grouped = interpret_combine(explain, ablate, folder)
    interpret_effects(single, False, folder / "individual_effects.png")
    interpret_effects(grouped, True, folder / "group_effects.png")
    values = interpret_read(explain, "shap_oof")
    parts = []
    for model, name in zip(interpret_MODELS, interpret_TITLES):
        rows = values[values.model == model].sort_values("record_number").reset_index(drop=True)
        if not np.array_equal(rows.record_number, ids) or not np.array_equal(rows.fold, k):
            raise ValueError("SHAP alignment error.")
        phi = rows[split_FEATURE_IDS]
        np.testing.assert_allclose(
            phi.sum(axis=1) + rows.base_value, rows.prediction, atol=2e-06, rtol=0
        )
        order = phi.abs().mean().sort_values(ascending=False).index.tolist()
        np.testing.assert_allclose(
            phi.abs().mean(),
            single[single.model == model]
            .set_index("block")
            .loc[split_FEATURE_IDS, "mean_abs_SHAP"],
            rtol=0,
            atol=1e-10,
        )
        interpret_summary_plot(name, x, phi, order, folder / f"{model}_shap_summary.png")
        interpret_dependence(name, x, phi, order, folder / f"{model}_dependence.png")
        for fid in split_FEATURE_IDS:
            q = (
                pd.Series(pd.factorize(x[fid], sort=True)[0])
                if x[fid].nunique() <= 4
                else pd.qcut(x[fid], 4, labels=False, duplicates="drop")
            )
            for bin_id in sorted(q.dropna().unique()):
                mask = q == bin_id
                parts.append(
                    dict(
                        model=model,
                        feature=fid,
                        bin_order=int(bin_id) + 1,
                        n=int(mask.sum()),
                        minimum=x.loc[mask, fid].min(),
                        maximum=x.loc[mask, fid].max(),
                        mean_SHAP=phi.loc[mask, fid].mean(),
                        mean_abs_SHAP=phi.loc[mask, fid].abs().mean(),
                    )
                )
    pd.DataFrame(parts).to_csv(folder / "shap_value_ranges.csv", index=False, encoding="utf-8-sig")


def interpret_main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, path in [
        ("input", split_PREPARED),
        ("split", split_SPLIT_DIR),
        ("explain", stage_path("f08_explanation")),
        ("ablation", stage_path("f08_ablation")),
        ("output", stage_path("f08_interpretation")),
    ]:
        parser.add_argument(f"--{key}-dir", type=Path, default=path)
    args = parser.parse_args()
    src, split, explain, ablate, dest = (
        p.expanduser().resolve()
        for p in (
            args.input_dir,
            args.split_dir,
            args.explain_dir,
            args.ablation_dir,
            args.output_dir,
        )
    )
    if dest.exists():
        parser.error("Choose a fresh --output-dir for a new set of figures.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix="interpret-stage-") as tmp:
        result = Path(tmp) / "result"
        result.mkdir()
        interpret_run(src, split, explain, ablate, result)
        result.rename(dest)
    print(dest)


def main():
    """Run this stage or one named component."""
    stage_cli(
        __doc__,
        {
            "explain": lambda argv: invoke(
                lambda: explain_execute(
                    explain_run, explain_OUTPUT, "Explain F08 development predictions."
                ),
                argv,
            ),
            "ablate": lambda argv: invoke(
                lambda: explain_execute(
                    ablate_run,
                    stage_path("f08_ablation"),
                    "Refit without individual inputs and groups.",
                ),
                argv,
            ),
            "plot": lambda argv: invoke(interpret_main, argv),
        },
    )


if __name__ == "__main__":
    main()
