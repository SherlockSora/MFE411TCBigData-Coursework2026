"""Recompare four candidates with common grouping, lock selection, then score once."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Step4_ValidationAndBaseline.step4_validation_and_baseline import (
    split_FEATURE_IDS, split_SEED, split_PREPARED, split_SPLIT_DIR,
    split_load_development, split_load_prepared, baseline_new_models, baseline_metrics,
    baseline_lower_fence,
)
from Step5_ModelComparison.step5_model_comparison import (
    compare_estimator, compare_inner_plan, compare_tune,
)

FULL = list(split_FEATURE_IDS)
COMMON = [f for f in FULL if f not in ("F12", "F13", "F14", "F15")]
SETS = {15: FULL, 11: COMMON}
CANDIDATES = [(m, n) for n in SETS for m in ("xgboost", "random_forest")]
SEED = split_SEED


def table(path, rows):
    """Keep row-level files local. Write each table once per new run."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, obj):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)


def columns(x, names):
    return x[:, [FULL.index(f) for f in names]]


# Use the common eleven fields to assign the same development folds to both feature sets.
def profiles(x):
    return np.unique(columns(x, COMMON), axis=0, return_inverse=True)[1].ravel()


def measure(y, pred):
    if len(y) == 1 or np.ptp(y) == 0:
        err = y - pred
        return dict(MAE=float(abs(err).mean()), RMSE=float(np.sqrt(np.mean(err**2))), R2=None)
    return baseline_metrics(y, pred)


# Rank only the four tree candidates. The reference models quantify the gain over baselines.
def development(out, x, y, ids, meta):
    g = profiles(x)
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, groups=g))
    labels = np.zeros(len(y), dtype=int)
    for k, (fit, val) in enumerate(folds, 1):
        if np.intersect1d(g[fit], g[val]).size or np.any(labels[val]):
            raise ValueError("Overlap in common split.")
        labels[val] = k
    if not np.all(labels):
        raise ValueError("Incomplete validation coverage.")

    def run(pair):
        name, n = pair
        data = columns(x, SETS[n])
        pred = np.full(len(y), np.nan)
        records, trials, params = [], [], []
        for k, (fit, val) in enumerate(folds, 1):
            if pair in CANDIDATES:
                inner, _ = compare_inner_plan(g[fit])
                best, trace = compare_tune(name, data[fit], y[fit], inner, k)
                params.append(best)
                trials.extend(dict(inputs=n, **row) for row in trace)
                model = compare_estimator(name, best)
            else:
                model = baseline_new_models()[name]
            pred[val] = model.fit(data[fit], y[fit]).predict(data[val])
            records.append(dict(model=name, inputs=n, fold=k, rows=len(val),
                                **measure(y[val], pred[val])))
            print(name, n, k, flush=True)
        score = dict(model=name, inputs=n, **measure(y, pred))
        return score, records, trials, pred, params

    pairs = CANDIDATES + [("training_mean", 15), ("linear_regression", 15)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, pairs))
    scores = [r[0] for r in results]
    table(out / "development.csv", scores)
    table(out / "folds.csv", [row for r in results for row in r[1]])
    table(out / "search.csv", [row for r in results for row in r[2]])
    table(out / "development_predictions.csv", [
        dict(record=int(ids[i]), profile=int(g[i]), fold=int(labels[i]), actual=y[i],
             **{f"{m}_{n}": r[3][i] for (m, n), r in zip(pairs, results)})
        for i in range(len(y))])
    win = min(range(len(CANDIDATES)), key=lambda j: scores[j]["MAE"])
    name, n = pairs[win]
    features = SETS[n]
    data = columns(x, features)
    best, trace = compare_tune(name, data, y, folds, 0)
    table(out / "refit_search.csv", trace)
    lock = dict(model=name, features=features, parameters=best, seed=SEED,
                group_columns=COMMON, development_rows=len(y), groups=len(np.unique(g)),
                rule="Minimum row-weighted pooled nested out-of-fold MAE among four candidates",
                validation=scores[win], lower_fence=baseline_lower_fence(y),
                comparators=["training_mean", "linear_regression"],
                assignments=meta["assignments_sha256"], source=meta["regression_csv_sha256"])
    save(out / "selection.json", lock)
    print(json.dumps(lock), flush=True)
    # Reuse each outer fold's selected parameters for strictly out-of-fold diagnostics.
    # Do not adjust the winning specification using these results.
    losses = np.zeros((len(features), 20))
    omissions = [[f] for f in features] + [["F09", "F10", "F11", "F17"]]
    reduced = np.zeros((len(omissions), len(y)))
    for k, (fit, val) in enumerate(folds):
        params = results[win][4][k]
        model = compare_estimator(name, params).fit(data[fit], y[fit])
        if not np.allclose(model.predict(data[val]), results[win][3][val]):
            raise ValueError("Diagnostic refit differs.")
        rng = np.random.default_rng(SEED + k)
        orders = [rng.permutation(len(val)) for _ in range(losses.shape[1])]
        for j in range(len(features)):
            batch = np.tile(data[val], (len(orders), 1))
            batch[:, j] = data[val[np.concatenate(orders)], j]
            pred = model.predict(batch).reshape(len(orders), -1)
            losses[j] += np.abs(pred - y[val]).sum(axis=1)
        for j, omit in enumerate(omissions):
            subset = columns(x, [f for f in features if f not in omit])
            reduced[j, val] = compare_estimator(name, params).fit(
                subset[fit], y[fit]).predict(subset[val])
    err = scores[win]["MAE"]
    table(out / "importance.csv", [dict(
        feature=f, permutation_delta_MAE=losses[j].mean()/len(y)-err,
        permutation_sd=losses[j].std(ddof=1)/len(y))
        for j, f in enumerate(features)])
    table(out / "ablation.csv", [dict(
        excluded="+".join(omit), MAE=abs(reduced[j]-y).mean(),
        percent_MAE_change=100*(abs(reduced[j]-y).mean()/err-1))
        for j, omit in enumerate(omissions)])


# Read the locked choice before fitting to all development records. Never tune using test errors.
def evaluate(out, x, y, ids, meta):
    lock_path = out / "selection.json"
    lock = json.loads(lock_path.read_text(encoding="utf8"))
    if (lock["assignments"] != meta["assignments_sha256"]
            or lock["source"] != meta["regression_csv_sha256"]
            or lock["group_columns"] != COMMON or lock["seed"] != SEED):
        raise ValueError("Selection provenance differs from the original split.")
    data, target, full_groups, _, _ = split_load_prepared(split_PREPARED)
    test = np.setdiff1d(np.arange(len(data)), ids - 1)
    if np.intersect1d(full_groups[test], full_groups[ids - 1]).size:
        raise ValueError("A full input profile crosses the test boundary.")
    group = profiles(data)
    seen = np.isin(group[test], group[ids - 1])
    features = lock["features"]
    fit = compare_estimator(lock["model"], lock["parameters"])
    fit.fit(columns(x, features), y)
    reference = baseline_new_models()
    truth = target[test]
    predictions = {"selected": fit.predict(columns(data[test], features))}
    for name in lock["comparators"]:
        predictions[name] = reference[name].fit(x, y).predict(data[test])
    low = truth < lock["lower_fence"]
    table(out / "test_predictions.csv", [dict(
        record=int(row+1), profile=int(group[row]), seen_11=int(seen[i]),
        low=int(low[i]), actual=truth[i], **{m: p[i] for m, p in predictions.items()})
        for i, row in enumerate(test)])
    rows = []
    for label, mask in [("all", np.ones(len(test), bool)), ("unseen_11", ~seen),
                        ("seen_11", seen), ("low", low), ("other", ~low)]:
        if not mask.any():
            continue
        for name, pred in predictions.items():
            rows.append(dict(subset=label, method=name, rows=int(mask.sum()),
                             profiles=len(np.unique(group[test][mask])),
                             **measure(truth[mask], pred[mask])))
    table(out / "test_metrics.csv", rows)
    # Resample whole 11-input profiles. All comparisons use paired predictions.
    _, ix = np.unique(group[test], return_inverse=True)
    counts = np.bincount(ix)
    sums = np.stack([np.bincount(ix, weights=abs(p-truth)) for p in predictions.values()])
    draws = np.random.default_rng(SEED).integers(len(counts), size=(2000, len(counts)))
    samples = sums[:, draws].sum(axis=2) / counts[draws].sum(axis=1)
    def interval(v):
        return np.quantile(v, [0.025, 0.975]).tolist()
    summary = dict(lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
                   repeated_profiles_rows=int(seen.sum()), test_rows=len(test),
                   distinct_full_profiles=len(np.unique(full_groups[test])),
                   bootstrap_replicates=len(draws), MAE_interval=interval(samples[0]),
                   MAE_gain_over_OLS_interval=interval(samples[2]-samples[0]),
                   mean_signed_error=float(np.mean(predictions["selected"]-truth)),
                   absolute_error_quantiles=np.quantile(
                       abs(predictions["selected"]-truth), [.5, .9, .95, 1]).tolist())
    save(out / "evaluation.json", summary)
    print(json.dumps(summary), flush=True)


# Recreate fold-level contributions on development rows only, using the saved searches.
def explain(out, x, y, ids):
    """Explain the winning specification using development validation rows only."""
    import shap

    def read(name):
        with (out / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    lock = json.loads((out / "selection.json").read_text(encoding="utf8"))
    names = lock["features"]
    data = columns(x, names)
    name = lock["model"]
    records = read("development_predictions.csv")
    if not np.array_equal([int(r["record"]) for r in records], ids):
        raise ValueError("Unexpected development record order.")
    fold = np.array([int(r["fold"]) for r in records])
    oof = np.array([float(r[f"{name}_{len(names)}"]) for r in records])
    best = {int(r["outer_fold"]): json.loads(r["parameters"]) for r in read("search.csv")
            if r["selected"] == "True" and r["model"] == name and int(r["inputs"]) == len(names)}
    values = np.full_like(data, np.nan)
    for k in range(1, 6):
        fit, val = fold != k, fold == k
        model = compare_estimator(name, best[k]).fit(data[fit], y[fit])
        tree = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent",
                                  model_output="raw")
        values[val] = np.asarray(tree.shap_values(data[val])).reshape(val.sum(), len(names))
        predicted = values[val].sum(axis=1) + float(np.asarray(tree.expected_value).item())
        if not np.allclose(predicted, oof[val], atol=2e-6, rtol=1e-5):
            raise ValueError("SHAP reconstruction differs from saved OOF predictions.")
    table(out / "shap.csv", [dict(feature=f, mean_abs_SHAP=np.mean(abs(values[:, j])),
                                    **{f"fold_{k}": np.mean(abs(values[fold == k, j]))
                                       for k in range(1, 6)})
                              for j, f in enumerate(names)])


# The default phase stops after development. Evaluation requires an explicit phase.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, help="Root containing Steps 1-7 outputs")
    parser.add_argument("--phase", choices=["development", "evaluate", "explain", "both"],
                        default="development")
    args = parser.parse_args()
    root = args.output_root or Path(os.environ.get("MFE411_OUTPUT_ROOT") or ROOT)
    out = root.resolve() / Path(__file__).parent.name / "results"
    out.mkdir(exist_ok=True, parents=True)
    x, y, _, _, ids, meta = split_load_development(split_PREPARED, split_SPLIT_DIR)
    with threadpool_limits(limits=1):
        if args.phase in ("development", "both"):
            if any(out.iterdir()):
                parser.error("Preserve the current run. Use a fresh output root.")
            development(out, x, y, ids, meta)
        if args.phase in ("evaluate", "both"):
            if (out / "test_predictions.csv").exists() or not (out / "ablation.csv").exists():
                parser.error("Evaluation needs a finished development run without test scores.")
            evaluate(out, x, y, ids, meta)
        if args.phase in ("explain", "both"):
            explain(out, x, y, ids)


if __name__ == "__main__":
    main()
