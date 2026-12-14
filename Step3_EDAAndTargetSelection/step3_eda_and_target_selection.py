"""Step3 EDAAndTargetSelection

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


# THRESHOLD: Plot strict absolute-correlation thresholds from existing matrix CSV files.
import argparse
import csv
from pathlib import Path

try:
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError as error:
    raise SystemExit(
        "Select the .venv interpreter or install requirements.txt with python -m pip install -r requirements.txt."
    ) from error


def threshold_read_matrix(path):
    """Validate matching row/column labels, symmetry and coefficient bounds."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        header = next(reader, [])
        rows = list(reader)
    fields = header[1:]
    if not fields or len(fields) != len(set(fields)):
        raise ValueError(f"Unique field names are required in {path.name}.")
    if len(rows) != len(fields) or any((len(row) != len(header) for row in rows)):
        raise ValueError(f"The matrix in {path.name} must be square.")
    if [row[0] for row in rows] != fields:
        raise ValueError(f"Row and column labels differ in {path.name}.")
    matrix = np.array(
        [[float(value) if value.strip() else np.nan for value in row[1:]] for row in rows]
    )
    if np.isinf(matrix).any() or (np.abs(matrix[np.isfinite(matrix)]) > 1 + 1e-10).any():
        raise ValueError(f"Invalid correlation bounds in {path.name}.")
    if not np.allclose(matrix, matrix.T, atol=1e-10, rtol=0, equal_nan=True):
        raise ValueError(f"The matrix in {path.name} must be symmetric.")
    return (fields, matrix)


# Apply the threshold to the displayed pairs only. It must never select regression inputs.
def threshold_retained_mask(matrix, threshold):
    """Select each unordered pair once using unrounded signed coefficients."""
    return (
        np.tril(np.ones(matrix.shape, dtype=bool), k=-1)
        & np.isfinite(matrix)
        & (np.abs(matrix) > threshold)
    )


def threshold_threshold_view(matrix, threshold, layout="symmetric"):
    """Select unordered pairs before adding the diagonal or dropping isolated fields."""
    lower = threshold_retained_mask(matrix, threshold)
    count = int(lower.sum())
    if layout == "lower":
        return (np.arange(len(matrix)), np.ma.array(matrix, mask=~lower), count)
    rows, cols = np.nonzero(lower)
    indices = np.union1d(rows, cols)
    if not count:
        raise ValueError("No off-diagonal pair exceeds the requested threshold.")
    values = np.full(matrix.shape, np.nan)
    values[rows, cols] = values[cols, rows] = matrix[rows, cols]
    values = values[np.ix_(indices, indices)]
    np.fill_diagonal(values, 1.0)
    return (indices, np.ma.masked_invalid(values), count)


def threshold_plot_thresholded(path, fields, matrix, threshold, method, layout="symmetric"):
    """Plot signed coefficients on a fixed scale, leaving excluded pairs blank."""
    indices, masked, count = threshold_threshold_view(matrix, threshold, layout)
    n = len(indices)
    ids = [f"F{i + 1:02d}" for i in indices]
    labels = [f"{code}  {fields[i]}" for code, i in zip(ids, indices)]
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")
    size = max(5.5, 0.68 * n)
    fig, ax = plt.subplots(figsize=(size + 5.6, size + 1.9), layout="constrained")
    try:
        image = ax.imshow(masked, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ink = "#192f44"
        ax.set_xticks(range(n), ids, fontsize=10, color=ink, fontweight="bold")
        ax.set_yticks(range(n), labels, fontsize=10.5, color=ink)
        ax.tick_params(which="both", length=0, pad=7)
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="#d6dee6", linewidth=0.55)
        for spine in ax.spines.values():
            spine.set_edgecolor("#b8c6d2")
            spine.set_linewidth(0.7)
        symbol = "r" if method == "Pearson" else "ρ"
        ax.set_title(
            f"{method} correlation matrix", fontsize=20, color=ink, fontweight="bold", pad=36
        )
        ax.text(
            0.5,
            1.018,
            f"|{symbol}| > {threshold:g}     •     {count} unique pairs     •     {n} variables",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=12,
            color="#405870",
        )
        note = (
            "Blank cells indicate excluded pairs. The diagonal shows self-correlations."
            if layout == "symmetric"
            else "Each pair appears once in the lower triangle."
        )
        ax.set_xlabel(
            note + "\nThe threshold is applied before rounding.",
            fontsize=10.5,
            color="#405870",
            labelpad=13,
        )
        for i, j in np.argwhere(~np.ma.getmaskarray(masked)):
            value = masked[i, j]
            ax.text(
                j,
                i,
                "1" if i == j else f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=10.5,
                color="white" if abs(value) >= 0.62 else "#102234",
                fontweight="bold" if i == j else "normal",
            )
        colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.022, shrink=0.83)
        colorbar.set_label(f"{method} {symbol}", fontsize=11, color=ink, labelpad=10)
        colorbar.outline.set_visible(False)
        colorbar.ax.tick_params(length=0, pad=6, labelsize=10, colors=ink)
        fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.16)
    finally:
        plt.close(fig)
    return count


def threshold_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=stage_path("selected_correlations"))
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--layout",
        choices=("symmetric", "lower"),
        default="symmetric",
        help="Mirror retained pairs or show only the lower triangle.",
    )
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or not 0 <= args.threshold < 1:
        parser.error("The threshold must be finite and between 0 inclusive and 1 exclusive.")
    source = args.input_dir.expanduser().resolve()
    token = f"{args.threshold:g}".replace(".", "_")
    output = (
        args.output_dir.expanduser().resolve() if args.output_dir else source / f"abs_gt_{token}"
    )
    try:
        pearson_fields, pearson = threshold_read_matrix(source / "pearson_matrix.csv")
        spearman_fields, spearman = threshold_read_matrix(source / "spearman_matrix.csv")
        if pearson_fields != spearman_fields:
            raise ValueError("Both matrices must have the same field order.")
        output.mkdir(parents=True, exist_ok=True)
        suffix = "_symmetric" if args.layout == "symmetric" else ""
        for method, matrix in (("Pearson", pearson), ("Spearman", spearman)):
            path = output / f"{method.lower()}_abs_gt_{token}{suffix}.png"
            count = threshold_plot_thresholded(
                path, pearson_fields, matrix, args.threshold, method, args.layout
            )
            print(f"{method}: {count} unordered pairs, absolute coefficient > {args.threshold:g}")
            print(path)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(2, f"Thresholded heatmaps could not finish. {error}\n")


# OUTCOME: Compare the 16 approved process fields as possible outcomes, without fitting models.
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from Step1_DataUnderstanding.step1_data_understanding import audit_average_ranks
from Step1_DataUnderstanding.step1_data_understanding import audit_correlation_matrix
from Step1_DataUnderstanding.step1_data_understanding import matplotlib
from Step1_DataUnderstanding.step1_data_understanding import np
from Step1_DataUnderstanding.step1_data_understanding import plt
from Step1_DataUnderstanding.step1_data_understanding import audit_read_numeric_csv
from Step1_DataUnderstanding.step1_data_understanding import audit_write_csv
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator, PercentFormatter

outcome_SOURCE_IDS = (
    "X01",
    "X02+X06",
    "X05",
    "X07",
    "X09",
    "X10",
    "X11",
    "X12",
    "X13",
    "X14",
    "X15",
    "X16",
    "X17",
    "X18",
    "X20",
    "X23",
)
outcome_IDS = [f"F{i:02d}" for i in range(2, 18)]
outcome_COUNTERS = {"F12", "F13", "F14", "F15"}
outcome_FOCUS = ("F08", "F17")
outcome_REFERENCE = "F09"
outcome_CUTOFF = 0.2
outcome_INK, outcome_TEAL, outcome_ORANGE = ("#152F45", "#147C80", "#CA5A26")


def outcome_read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def outcome_load_selected(folder):
    """Check the selection manifest and source IDs before assigning any labels."""
    path = folder / "Cut_selected_fields.csv"
    fields, data, audit = audit_read_numeric_csv(path)
    info = json.loads((folder / "field_selection_summary.json").read_text(encoding="utf-8-sig"))
    if (
        info["selected_data_sha256"] != audit["input_sha256"]
        or info["records"] != len(data)
        or ["Y", *info["selected_factors"]] != fields
    ):
        raise ValueError("The input does not match the selection manifest.")
    mapping = outcome_read_rows(folder / "factor_mapping.csv")
    ids = tuple(
        (
            "+".join((row["source_id"] for row in mapping if row["selected_field"] == field))
            for field in fields[1:]
        )
    )
    if ids != outcome_SOURCE_IDS:
        raise ValueError("Unexpected field selection or order. Review the mapping first.")
    x = data[:, 1:]
    if any((np.ptp(column) == 0 for column in x.T)):
        raise ValueError("A constant candidate requires separate review.")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        next(reader)
        exact = [tuple(map(Decimal, row[1:])) for row in reader if row]
    if hashlib.sha256(path.read_bytes()).hexdigest() != audit["input_sha256"]:
        raise ValueError("The source changed while it was being read.")
    return (fields[1:], x, list(zip(*exact)), audit["input_sha256"])


def outcome_quartile(ordered, quarter):
    """Linearly interpolate the quartile at (n - 1) * quarter / 4 in decimal arithmetic."""
    pos, rem = divmod((len(ordered) - 1) * quarter, 4)
    if not rem:
        return ordered[pos]
    return ordered[pos] + (ordered[pos + 1] - ordered[pos]) * rem / 4


def outcome_describe(key, values, raw):
    """Keep fence ties inside. A zero IQR cannot separate tails in a useful way."""
    ordered = sorted(raw)
    q1, median, q3 = [outcome_quartile(ordered, k) for k in (1, 2, 3)]
    iqr = q3 - q1
    low, high = (q1 - Decimal("1.5") * iqr, q3 + Decimal("1.5") * iqr)
    sides = np.array([int(t > high) - int(t < low) for t in raw], dtype=int) if iqr else None
    levels, counts = np.unique(values, return_counts=True)
    n = len(values)
    row = dict(
        key,
        n=n,
        distinct=len(levels),
        mode_first=levels[counts.argmax()],
        tied_modes=int(sum(counts == counts.max())),
        mode_pct=100 * counts.max() / n,
        mean=values.mean(),
        sd_sample=values.std(ddof=1),
        variance_sample=values.var(ddof=1),
        minimum=values.min(),
        p01=np.quantile(values, 0.01),
        q1=q1,
        median=median,
        q3=q3,
        p99=np.quantile(values, 0.99),
        maximum=values.max(),
        iqr=iqr,
        lower_fence=low if iqr else None,
        upper_fence=high if iqr else None,
        below=int((sides < 0).sum()) if iqr else None,
        above=int((sides > 0).sum()) if iqr else None,
        on_fence=sum((t == low or t == high for t in raw)) if iqr else None,
        flag_count=int(np.count_nonzero(sides)) if iqr else None,
        flag_pct=100 * np.count_nonzero(sides) / n if iqr else None,
        status="screen_only" if iqr else "not_applicable_zero_iqr",
    )
    return (row, sides)


def outcome_check_coefficients(source, names, matrices):
    """Verify both recomputed matrices against the matching previous analysis."""
    for method, computed in zip(("pearson", "spearman"), matrices):
        with (stage_path("selected_correlations") / f"{method}_matrix.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            rows = list(csv.reader(stream))
        if rows[0][1:] != ["Y", *names] or [row[0] for row in rows[1:]] != ["Y", *names]:
            raise ValueError(f"{method} labels differ from the selected dataset.")
        previous = np.array([row[2:] for row in rows[2:]], dtype=float)
        if not np.allclose(previous, computed, atol=1e-10, rtol=0):
            raise ValueError(f"Recomputed {method} values differ from the stored matrix.")


def outcome_count_joint(left, right, side=None):
    if left is None or right is None:
        return None
    if side is None:
        return int(np.count_nonzero((left != 0) & (right != 0)))
    return int(np.count_nonzero((left == side) & (right == side)))


def outcome_pair_table(x, sides, pearson, spearman):
    pairs = []
    for i, left in enumerate(outcome_IDS):
        for j in range(i + 1, len(outcome_IDS)):
            r, rho = (pearson[i, j], spearman[i, j])
            pairs.append(
                dict(
                    left_id=left,
                    right_id=outcome_IDS[j],
                    n=len(x),
                    pearson_r=r,
                    spearman_rho=rho,
                    abs_gap=abs(r - rho),
                    both_abs_gt_0_2=bool(min(abs(r), abs(rho)) > outcome_CUTOFF),
                    both_flagged=outcome_count_joint(sides[i], sides[j]),
                    both_below=outcome_count_joint(sides[i], sides[j], -1),
                    both_above=outcome_count_joint(sides[i], sides[j], 1),
                    exact_copy=np.array_equal(x[:, i], x[:, j]),
                    perfect_linear_check=bool(abs(r) >= 1 - 1e-12),
                )
            )
    return pairs


def outcome_role_hint(fid):
    if fid in outcome_COUNTERS:
        return (
            "usage counter",
            "Verify cycle resets and ordering. Avoid inferring time from row number.",
        )
    if fid in ("F02", "F03", "F04", "F05"):
        return (
            "few levels",
            "Check recipe or setpoint status and whether a continuous response is useful.",
        )
    return (
        "pressure",
        "Verify measured vs commanded, timing, shared supply and derivation from other channels.",
    )


def outcome_compare(x, ranks, keys, stats, pearson, spearman):
    comparison, risks = ([], [])
    for i, key in enumerate(keys):
        s = stats[i]
        others = np.arange(len(outcome_IDS)) != i
        a, b = (abs(pearson[i, others]), abs(spearman[i, others]))
        jp = np.flatnonzero(others)[a.argmax()]
        js = np.flatnonzero(others)[b.argmax()]
        group, check = outcome_role_hint(outcome_IDS[i])
        comparison.append(
            dict(
                key,
                review_group=group,
                distinct=s["distinct"],
                mode_pct=s["mode_pct"],
                iqr=s["iqr"],
                flag_pct=s["flag_pct"],
                other_fields=len(a),
                pearson_abs_gt_0_2=int(sum(a > outcome_CUTOFF)),
                spearman_abs_gt_0_2=int(sum(b > outcome_CUTOFF)),
                both_abs_gt_0_2=int(sum(np.minimum(a, b) > outcome_CUTOFF)),
                both_abs_gt_0_5=int(sum(np.minimum(a, b) > 0.5)),
                median_abs_r=np.median(a),
                median_abs_rho=np.median(b),
                top_pearson_id=outcome_IDS[jp],
                top_pearson_r=pearson[i, jp],
                top_spearman_id=outcome_IDS[js],
                top_spearman_rho=spearman[i, js],
            )
        )
        _, inverse, counts = np.unique(
            x[:, others], axis=0, return_inverse=True, return_counts=True
        )
        groups = np.flatnonzero(counts > 1)
        conflicts = sum((int(np.ptp(x[inverse == g, i]) > 0) for g in groups))
        delta = np.diff(x[:, i])
        risks.append(
            dict(
                key,
                distinct_input_profiles=len(counts),
                repeated_input_profiles=len(groups),
                rows_in_repeated_profiles=int(counts[groups].sum()),
                extra_input_rows=len(x) - len(counts),
                repeated_profiles_different_outcome=conflicts,
                spearman_with_row_position=np.corrcoef(np.arange(len(x)), ranks[:, i])[0, 1],
                adjacent_decreases=int(sum(delta < 0)),
                adjacent_equal=int(sum(delta == 0)),
                adjacent_increases=int(sum(delta > 0)),
                role="unconfirmed",
                unit="unconfirmed",
                prediction_time_availability="unconfirmed",
                engineering_check=check,
            )
        )
    return (comparison, risks)


def outcome_subset_r(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def outcome_pressure_detail(x, sides, pearson, spearman):
    """Describe range sensitivity only. Outcome-defined groups are never model inputs."""
    rows = []
    for fid in outcome_FOCUS:
        i = outcome_IDS.index(fid)
        if sides[i] is None:
            raise ValueError(f"{fid} has a zero IQR. Review the focus comparison.")
        inside = sides[i] == 0
        for j, partner in enumerate(outcome_IDS):
            if i == j:
                continue
            rows.append(
                dict(
                    candidate=fid,
                    partner=partner,
                    n_all=len(x),
                    r_all=pearson[i, j],
                    rho_all=spearman[i, j],
                    n_inside=int(inside.sum()),
                    r_inside=outcome_subset_r(x[inside, i], x[inside, j]),
                    n_outside=int((~inside).sum()),
                    r_outside=outcome_subset_r(x[~inside, i], x[~inside, j]),
                    both_below=outcome_count_joint(sides[i], sides[j], -1),
                )
            )
    return rows


def outcome_plot_distributions(path, x, names, stats, sides):
    """Show all ranges, using category bars for a few levels and equal-width bins otherwise."""
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(4, 4, figsize=(19, 14.5))
    fig.subplots_adjust(left=0.046, right=0.98, bottom=0.055, top=0.844, wspace=0.26, hspace=0.65)
    fig.text(
        0.045,
        0.953,
        "Distributions of the 16 candidate outcomes",
        fontsize=24,
        color=outcome_INK,
        weight="bold",
    )
    fig.text(
        0.045,
        0.923,
        f"All {len(x):,} records    /    Each panel uses its own axes    /    Source values in recorded units",
        fontsize=12.5,
        color="#425C72",
    )
    fig.legend(
        handles=[
            Patch(color=outcome_TEAL, label="Within fences or IQR unavailable"),
            Patch(color=outcome_ORANGE, label="Outside 1.5 IQR fences, retained for review"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.04, 0.917),
        frameon=False,
        ncol=2,
        fontsize=11,
    )
    for i, ax in enumerate(axes.flat):
        v, s = (x[:, i], stats[i])
        flag = sides[i] != 0 if sides[i] is not None else np.zeros(len(x), dtype=bool)
        levels = np.unique(v)
        few = len(levels) <= 12
        if few:
            positions = np.arange(len(levels))
            ax.set_xticks(
                positions, [f"{z:g}" for z in levels], rotation=45 if len(levels) > 6 else 0
            )
            width = 0.72

            def counts(select):
                return np.array([np.count_nonzero(v[select] == z) for z in levels])

        else:
            edges = np.linspace(v.min(), v.max(), 41)
            positions = (edges[:-1] + edges[1:]) / 2
            width = 0.96 * (edges[1] - edges[0])
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))

            def counts(select):
                return np.histogram(v[select], bins=edges)[0]

        regular, outside = (counts(~flag), counts(flag))
        if (regular + outside).sum() != len(x):
            raise ValueError("Histogram did not account for every row.")
        ax.bar(positions, regular / len(x), width=width, color=outcome_TEAL)
        ax.bar(
            positions, outside / len(x), width=width, bottom=regular / len(x), color=outcome_ORANGE
        )
        if len(levels) <= 4:
            for pos, share in zip(positions, (regular + outside) / len(x)):
                inside = share >= 0.5
                ax.text(
                    pos,
                    share * 0.9 if inside else share,
                    f"{share:.1%}",
                    ha="center",
                    va="center" if inside else "bottom",
                    fontsize=9.5,
                    color="white" if inside else outcome_INK,
                    weight="bold" if inside else "normal",
                )
        ax.margins(y=0.18, x=0.04)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E3EAF0", linewidth=0.75)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#A9B9C6")
        ax.tick_params(length=0, pad=4, labelsize=8.5, colors="#425C72")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        note = f"{s['flag_pct']:.2f}% flagged" if sides[i] is not None else "IQR = 0, no flag test"
        ax.text(
            0,
            1.155,
            f"{outcome_IDS[i]}   {names[i]}",
            transform=ax.transAxes,
            color=outcome_INK,
            fontsize=10.7,
            weight="bold",
        )
        ax.text(
            0,
            1.03,
            f"{len(levels):,} levels    /    {note}",
            transform=ax.transAxes,
            fontsize=9.7,
            color="#425C72",
        )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def outcome_plot_focus(path, x, names, stats, detail):
    """Compare both candidate pressures against F09 with a shared log-count scale."""
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.9))
    fig.subplots_adjust(left=0.067, right=0.89, bottom=0.225, top=0.735, wspace=0.23)
    fig.text(
        0.055,
        0.91,
        "Two candidate pressures against the same reference",
        fontsize=21,
        color=outcome_INK,
        weight="bold",
    )
    fig.text(
        0.055,
        0.845,
        f"F09   {names[outcome_IDS.index(outcome_REFERENCE)]} on both horizontal axes     /     {len(x):,} records per panel",
        fontsize=12,
        color="#425C72",
    )
    j = outcome_IDS.index(outcome_REFERENCE)
    grids = []
    for fid in outcome_FOCUS:
        i = outcome_IDS.index(fid)
        h, xe, ye = np.histogram2d(x[:, j], x[:, i], bins=(48, 44))
        if int(h.sum()) != len(x):
            raise ValueError("Incomplete binned pressure plot.")
        grids.append((h, xe, ye))
    norm = LogNorm(vmin=1, vmax=max((g[0].max() for g in grids)))
    for ax, fid, (h, xe, ye) in zip(axes, outcome_FOCUS, grids):
        i = outcome_IDS.index(fid)
        row = next(
            (r for r in detail if r["candidate"] == fid and r["partner"] == outcome_REFERENCE)
        )
        mesh = ax.pcolormesh(xe, ye, np.ma.masked_equal(h.T, 0), cmap="viridis_r", norm=norm)
        low = float(stats[i]["lower_fence"])
        if ye[0] < low < ye[-1]:
            ax.axhline(low, color=outcome_ORANGE, lw=1.6, linestyle="--")
        ax.set_title(
            f"{fid}   {names[i]}", fontsize=13, loc="left", pad=13, color=outcome_INK, weight="bold"
        )
        ax.tick_params(colors="#425C72", labelsize=10, length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_edgecolor("#B6C4CE")
        ax.set_facecolor("#F3F7FA")
        r_inside = row["r_inside"]
        conditional = "undefined" if r_inside is None else f"{r_inside:.3f}"
        ax.text(
            0,
            -0.195,
            f"All rows    r = {row['r_all']:.3f}    ρ = {row['rho_all']:.3f}",
            transform=ax.transAxes,
            color=outcome_INK,
            fontsize=11.5,
            weight="bold",
        )
        ax.text(
            0,
            -0.276,
            f"Within {fid} fences    r = {conditional}    n = {row['n_inside']:,}",
            transform=ax.transAxes,
            color="#425C72",
            fontsize=11,
        )
    cb = fig.colorbar(mesh, cax=fig.add_axes([0.915, 0.225, 0.014, 0.51]))
    cb.set_label("Records per bin (log scale)", color=outcome_INK, fontsize=10.5)
    cb.outline.set_visible(False)
    fig.text(
        0.067,
        0.026,
        "Orange dashed lines mark lower IQR fences. Restricting the outcome range can change r. No rows were removed.",
        fontsize=10.7,
        color="#425C72",
    )
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def outcome_run(source, folder):
    names, x, raw, digest = outcome_load_selected(source)
    keys = [
        dict(id=fid, source_ids=src, field=name)
        for fid, src, name in zip(outcome_IDS, outcome_SOURCE_IDS, names)
    ]
    stats, sides = zip(
        *(outcome_describe(key, column, exact) for key, column, exact in zip(keys, x.T, raw))
    )
    ranks = np.apply_along_axis(audit_average_ranks, 0, x)
    pearson, spearman = (audit_correlation_matrix(x), audit_correlation_matrix(ranks))
    outcome_check_coefficients(source, names, (pearson, spearman))
    pairs = outcome_pair_table(x, sides, pearson, spearman)
    comparison, risks = outcome_compare(x, ranks, keys, stats, pearson, spearman)
    detail = outcome_pressure_detail(x, sides, pearson, spearman)
    for name, rows in (
        ("candidate_comparison", comparison),
        ("descriptive_statistics", stats),
        ("leakage_review", risks),
        ("pair_evidence", pairs),
        ("pressure_detail", detail),
    ):
        audit_write_csv(folder / f"{name}.csv", rows, list(rows[0]))
    outcome_plot_distributions(folder / "distributions.png", x, names, stats, sides)
    outcome_plot_focus(folder / "pressure_comparison.png", x, names, stats, detail)
    _, sizes = np.unique(x, axis=0, return_counts=True)
    meta = dict(
        selected_csv_sha256=digest,
        candidate_fields=len(names),
        excluded_field="Y",
        records=len(x),
        removed_rows=0,
        distinct_profiles=len(sizes),
        repeated_groups=int(sum(sizes > 1)),
        rows_in_repeated_groups=int(sizes[sizes > 1].sum()),
        extra_repetitions=len(x) - len(sizes),
        unordered_pairs=len(pairs),
        exact_copy_pairs=sum((p["exact_copy"] for p in pairs)),
        perfect_linear_pairs=sum((p["perfect_linear_check"] for p in pairs)),
        threshold="Strict absolute coefficient > 0.2. Secondary check > 0.5 for both.",
        quartiles="Linear interpolation. Exact decimal comparisons. Fence ties included.",
        flags="Strictly beyond Q1 - 1.5 IQR or Q3 + 1.5 IQR. Skip a zero IQR.",
        scope="Exploratory only. No target assignment, split, cleaning or model fit.",
        python=platform.python_version(),
        numpy=np.__version__,
        matplotlib=matplotlib.__version__,
        randomness="No sampling or random operations.",
    )
    (folder / "review_metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(x)} rows, {len(names)} candidates, {len(pairs)} distinct pairs.")
    for row in detail:
        if row["partner"] == outcome_REFERENCE:
            print(row)


def outcome_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=stage_path("selected_fields"))
    parser.add_argument("--output-dir", type=Path, default=stage_path("outcome_review"))
    args = parser.parse_args()
    source, dest = (d.expanduser().resolve() for d in (args.input_dir, args.output_dir))
    if dest.exists():
        parser.error("Choose a new --output-dir to preserve an earlier review.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=dest.parent, prefix="outcome-stage-") as stage:
            folder = Path(stage) / "results"
            folder.mkdir()
            outcome_run(source, folder)
            folder.rename(dest)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.exit(2, f"Could not prepare the outcome review. {error}\n")
    print(dest)


# PREPARE: Prepare a local F08 regression table and audit repeated inputs and pressure tails.
#
# The prepare action consumes the selected fields from Step 2.
# All screening is descriptive. No split, fitting, filtering or value correction is performed.
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from Step1_DataUnderstanding.step1_data_understanding import matplotlib
from Step1_DataUnderstanding.step1_data_understanding import np
from Step1_DataUnderstanding.step1_data_understanding import plt
from Step1_DataUnderstanding.step1_data_understanding import audit_write_csv

prepare_TARGET = "F08"
prepare_TARGET_NAME = "Downwind knife 1 pressure"
prepare_FORBIDDEN = {"Y", "Up Feeding knife pressure", "Down water knife 2 Pressure"}
prepare_PRESSURES = ("F06", "F07", "F09", "F10", "F11", "F16", "F17")


def prepare_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Verify the reviewed response and input mapping before constructing the regression matrix.
def prepare_check_roles(names, data):
    """Use the approved original source IDs and preserve the selected-field F codes."""
    plan = json.loads(
        (PROJECT_ROOT / "Step2_DataPreprocessing" / "field_selection.json").read_text(
            encoding="utf-8-sig"
        )
    )
    source = {row["x_id"]: row for row in plan["x_fields"]}
    expected = []
    for ids in outcome_SOURCE_IDS:
        if any((source[tag]["decision"] != "KEEP" for tag in ids.split("+"))):
            raise ValueError("The field plan has changed. Review the approved feature list.")
        expected.append(
            plan["merge"]["output_field"] if "+" in ids else source[ids]["source_field"]
        )
    k = outcome_IDS.index(prepare_TARGET)
    if (
        names != expected
        or names[k] != prepare_TARGET_NAME
        or outcome_SOURCE_IDS[k] != "X11"
        or set(names) & prepare_FORBIDDEN
        or (source["X22"]["decision"] != "DROP")
    ):
        raise ValueError("Unexpected F08 identity, input order or blocked column.")
    inputs = [i for i in range(len(outcome_IDS)) if i != k]
    if any((np.array_equal(data[:, k], data[:, i]) for i in inputs)):
        raise ValueError("A predictor exactly copies the response. Review the field mapping.")
    return (k, inputs)


def prepare_audit_field(i, k, values, exact):
    """Use strict decimal fences. The outer screen is a subset of the inner screen."""
    role = "target" if i == k else "candidate_input"
    stats, side = outcome_describe({"id": outcome_IDS[i], "role": role}, values, exact)
    iqr = stats["iqr"]
    outer = None
    if iqr:
        lo, hi = (stats["q1"] - 3 * iqr, stats["q3"] + 3 * iqr)
        outer = np.array([int(t > hi) - int(t < lo) for t in exact])
        if np.any((outer != 0) & (side != outer)):
            raise ValueError("Outer flags must be nested inside the 1.5 IQR flags.")
    stats.update(
        outer_lower=lo if iqr else None,
        outer_upper=hi if iqr else None,
        outer_below=int(sum(outer < 0)) if iqr else None,
        outer_above=int(sum(outer > 0)) if iqr else None,
        outer_count=int(np.count_nonzero(outer)) if iqr else None,
    )
    empty = np.zeros(len(values), dtype=int)
    return (stats, side if iqr else empty, outer if iqr else empty)


def prepare_group_inputs(x, y):
    """Form groups only from the numeric inputs, never from targets or row numbers."""
    _, group, sizes = np.unique(x, axis=0, return_inverse=True, return_counts=True)
    group = group.reshape(-1)
    seen_values = defaultdict(set)
    for g, value in zip(group, y):
        seen_values[int(g)].add(value)
    conflicts = {g for g, values in seen_values.items() if len(values) > 1}
    return (group, sizes, conflicts)


def prepare_flags_by_row(y_raw, group, sizes, conflicts, k, inputs, inner, outer):
    """Keep audit identifiers and all target-dependent annotations out of the data table."""

    def labels(indices):
        return " ".join((outcome_IDS[j] for j in indices))

    result = []
    seen = Counter()
    for row_id, (g, value, s, t) in enumerate(zip(group, y_raw, inner, outer), start=1):
        seen[g] += 1
        direction = {-1: "low", 0: "inside", 1: "high"}
        result.append(
            dict(
                record_number=row_id,
                input_group=f"G{g + 1:04d}",
                group_size=int(sizes[g]),
                occurrence=seen[g],
                conflicting_target=bool(g in conflicts),
                F08_value=value,
                F08_1_5iqr=direction[s[k]],
                F08_3iqr=direction[t[k]],
                n_inputs_outside_1_5iqr=int(np.count_nonzero(s[inputs])),
                input_low_ids=labels((j for j in inputs if s[j] < 0)),
                input_high_ids=labels((j for j in inputs if s[j] > 0)),
                input_outer_ids=labels((j for j in inputs if t[j] != 0)),
            )
        )
    return result


def prepare_save_data(path, names, raw, order):
    """Write numeric values in the source row order. Do not attach any audit columns."""
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([names[i] for i in order])
        writer.writerows(zip(*(raw[i] for i in order)))


def prepare_make_summary(names, k, inputs, x, uid, sizes, conflicts, inner, outer, digest):
    n = len(x)
    flag = inner[:, k] != 0
    flagged_x = (inner[:, inputs] != 0).sum(axis=1)
    flagged_far = (outer[:, inputs] != 0).sum(axis=1)

    def frequencies(values):
        return {str(int(a)): int(b) for a, b in sorted(Counter(values).items())}

    return {
        "task": "Same-record F08 regression preparation",
        "selected_csv_sha256": digest,
        "target_id": prepare_TARGET,
        "target_source": "X11",
        "target_field": names[k],
        "candidate_ids": [outcome_IDS[i] for i in inputs],
        "candidate_fields": [names[i] for i in inputs],
        "blocked": {
            "Y": "Original binary label",
            "X22": "Exact copy of the target in the source",
            "X21": "Exact copy of X12 in the source",
        },
        "records": n,
        "removed_records": 0,
        "missing_or_nonfinite_cells": 0,
        "input_profiles": len(sizes),
        "group_size_histogram": frequencies(sizes),
        "repeated_profiles": int(sum(sizes > 1)),
        "rows_in_repeated_profiles": int(sum(sizes[sizes > 1])),
        "extra_occurrences": n - len(sizes),
        "conflicting_profiles": len(conflicts),
        "target_flags": int(flag.sum()),
        "target_outer_flags": int((outer[:, k] != 0).sum()),
        "target_flagged_profiles": int(len(np.unique(uid[flag]))),
        "target_flags_in_repeated_profiles": int(sum(sizes[uid[flag]] > 1)),
        "input_flags_per_record": frequencies(flagged_x),
        "input_flags_among_target_flags": frequencies(flagged_x[flag]),
        "any_input_flag": int((flagged_x > 0).sum()),
        "any_input_outer_flag": int((flagged_far > 0).sum()),
        "any_field_flag": int((flag | (flagged_x > 0)).sum()),
        "target_only_flag": int((flag & (flagged_x == 0)).sum()),
        "flag_policy": "Full-sample descriptive screens only. Decimal ties stay inside. No test for zero IQR.",
        "group_policy": "Exact tuples of all 15 numeric inputs, ordered lexicographically. Do not use as features.",
        "split_assigned": False,
        "model_fitted": False,
        "randomness": "None. No sampling or shuffling.",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
    }


def prepare_plot_review(path, y, stats, low, n_low):
    """Show the complete target range and co-occurring low pressure readings."""
    ink, muted, teal, rust = ("#142F46", "#455E72", "#157E80", "#BB4C28")
    fig, (left, right) = plt.subplots(1, 2, figsize=(15.5, 7.25), width_ratios=(1.15, 1))
    fig.subplots_adjust(left=0.064, right=0.961, top=0.7, bottom=0.207, wspace=0.57)
    fig.text(0.051, 0.9, "F08    Downwind knife 1 pressure", fontsize=23, weight="bold", color=ink)
    fig.text(
        0.051,
        0.843,
        f"{len(y):,} records retained     /     {n_low} below the lower fence     /     {stats['above']} above the upper fence",
        fontsize=13,
        color=muted,
    )
    left.set_title(
        "Distribution of recorded F08 values",
        loc="left",
        pad=20,
        fontsize=13,
        weight="bold",
        color=ink,
    )
    lo = float(stats["lower_fence"])
    hi = float(stats["upper_fence"])
    outer_lo = float(stats["outer_lower"])
    edges = np.unique(np.r_[np.linspace(y.min(), y.max(), 42), lo, hi])
    counts, _ = np.histogram(y, bins=edges)
    left.axvspan(min(y.min(), outer_lo) - 0.004, lo, color="#FDF0E9", zorder=0)
    left.bar(
        edges[:-1],
        counts,
        width=np.diff(edges) * 0.93,
        align="edge",
        color=[rust if v <= lo else teal for v in edges[1:]],
    )
    left.set_xlim(min(outer_lo, y.min()) - 0.004, max(hi, y.max()) + 0.004)
    left.set_ylim(0, counts.max() * 1.19)
    for fence, label, align in [(outer_lo, "3 IQR", "right"), (lo, "1.5 IQR", "left")]:
        left.axvline(fence, color=rust, ls="--", lw=1.3)
        left.text(
            fence + (0.002 if align == "left" else -0.002),
            0.954,
            f"{label}\n{fence:g}",
            transform=left.get_xaxis_transform(),
            color=rust,
            fontsize=10.2,
            va="top",
            ha=align,
        )
    left.set_xlabel("Recorded value (unit unconfirmed)", labelpad=9, color=muted)
    left.set_ylabel("Records", labelpad=8, color=muted)
    left.grid(axis="y", color="#DEE6EB", lw=0.7)
    right.set_title(
        "Other low readings in the same records",
        loc="left",
        pad=20,
        fontsize=13,
        weight="bold",
        color=ink,
    )
    ordered = sorted(low, key=lambda row: -row[1])
    codes, counts = zip(*ordered)
    positions = np.arange(len(codes))
    right.barh(positions, [n_low] * len(codes), color="#EAF0F3", height=0.58)
    right.barh(positions, counts, color=teal, height=0.58)
    right.set_yticks(positions, codes, fontsize=10.6, color=ink)
    right.set_xlim(0, max(n_low, 1) * 1.17)
    right.set_ylim(len(codes) - 0.43, -0.57)
    right.set_xticks([])
    right.set_xlabel("Readings below their own 1.5 IQR lower fence", labelpad=14, color=muted)
    for p, total in enumerate(counts):
        right.text(
            n_low * 1.025,
            p,
            f"{total}/{n_low}",
            va="center",
            ha="left",
            fontsize=10.5,
            color=ink,
            weight="bold",
        )
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C0CFD9")
        ax.tick_params(length=0, labelsize=10, colors=muted, pad=6)
        ax.set_axisbelow(True)
    fig.text(
        0.051,
        0.054,
        "The right panel counts only records below the F08 lower fence. Shared low readings warrant investigation before any exclusion.",
        fontsize=11,
        color=muted,
    )
    fig.savefig(path, dpi=170)
    plt.close(fig)


# Keep extreme readings for now. Step 7 learns its screening rules on each training fold.
def prepare_run(source, dest):
    names, data, raw, digest = outcome_load_selected(source)
    k, inputs = prepare_check_roles(names, data)
    order = [k, *inputs]
    x, y = (data[:, inputs], data[:, k])
    uid, sizes, conflicts = prepare_group_inputs(x, y)
    stats, inner, outer = zip(
        *(prepare_audit_field(i, k, data[:, i], raw[i]) for i in range(len(names)))
    )
    inner, outer = (np.array(inner).T, np.array(outer).T)
    if not stats[k]["iqr"]:
        raise ValueError("F08 has a zero IQR. Review the data version.")
    low = inner[:, k] < 0
    for i, row in enumerate(stats):
        row.update(
            field=names[i],
            source_ids=outcome_SOURCE_IDS[i],
            low_when_F08_low=int(((inner[:, i] < 0) & low).sum()) if row["iqr"] else None,
            high_when_F08_low=int(((inner[:, i] > 0) & low).sum()) if row["iqr"] else None,
        )
    screen = [stats[i] for i in order]
    rows = prepare_flags_by_row(raw[k], uid, sizes, conflicts, k, inputs, inner, outer)
    flagged = [
        dict(row, review_decision="", evidence="") for row in rows if row["F08_1_5iqr"] != "inside"
    ]
    summary = prepare_make_summary(names, k, inputs, x, uid, sizes, conflicts, inner, outer, digest)
    roles = [
        dict(
            position=j,
            feature_id=outcome_IDS[i],
            source_ids=outcome_SOURCE_IDS[i],
            field=names[i],
            role=stats[i]["role"],
            timing="unconfirmed",
            unit="unconfirmed",
        )
        for j, i in enumerate(order, start=1)
    ]
    table = dest / "F08_regression.csv"
    prepare_save_data(table, names, raw, order)
    summary["regression_csv_sha256"] = prepare_sha256(table)
    audit_write_csv(dest / "field_roles.csv", roles, list(roles[0]))
    audit_write_csv(dest / "field_audit.csv", screen, list(screen[0]))
    audit_write_csv(dest / "row_audit.csv", rows, list(rows[0]))
    audit_write_csv(dest / "F08_review.csv", flagged, [*rows[0], "review_decision", "evidence"])
    prepare_plot_review(
        dest / "F08_screening.png",
        y,
        stats[k],
        [
            (f"{fid}   {names[i]}", stats[i]["low_when_F08_low"])
            for i, fid in enumerate(outcome_IDS)
            if fid in prepare_PRESSURES and stats[i]["iqr"]
        ],
        int(low.sum()),
    )
    (dest / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if digest != prepare_sha256(source / "Cut_selected_fields.csv"):
        raise ValueError("Source data changed during the audit.")
    print(json.dumps(summary, indent=2))


def prepare_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=stage_path("selected_fields"))
    parser.add_argument("--output-dir", type=Path, default=stage_path("f08_preprocessing"))
    args = parser.parse_args()
    source, dest = (d.expanduser().resolve() for d in (args.input_dir, args.output_dir))
    if dest.exists():
        parser.error("Use a fresh --output-dir to protect the previous review and any notes.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=dest.parent, prefix="f08-stage-") as stage:
            folder = Path(stage) / "results"
            folder.mkdir()
            prepare_run(source, folder)
            folder.rename(dest)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.exit(2, f"F08 preparation stopped. {error}\n")
    print(dest)


def selected_correlations():
    """Compute selected-field matrices before candidate review and F08 preparation."""
    from Step1_DataUnderstanding.step1_data_understanding import audit_main
    import argparse

    parser = argparse.ArgumentParser(description=selected_correlations.__doc__)
    parser.add_argument("--input-dir", type=Path, default=stage_path("selected_fields"))
    parser.add_argument("--output-dir", type=Path, default=stage_path("selected_correlations"))
    args = parser.parse_args()
    invoke(
        audit_main,
        ["--data", args.input_dir / "Cut_selected_fields.csv", "--output-dir", args.output_dir],
    )


def main():
    """Run this stage or one named component."""
    stage_cli(
        __doc__,
        {
            "correlations": lambda argv: invoke(selected_correlations, argv),
            "heatmaps": lambda argv: invoke(threshold_main, argv),
            "outcomes": lambda argv: invoke(outcome_main, argv),
            "prepare": lambda argv: invoke(prepare_main, argv),
        },
    )


if __name__ == "__main__":
    main()
