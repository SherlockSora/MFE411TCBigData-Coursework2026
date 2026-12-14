"""Step1 DataUnderstanding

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


# AUDIT: Compute pairwise Pearson and Spearman correlations for the original CSV.
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import platform

try:
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError as error:
    raise SystemExit(
        "Select the .venv Python interpreter in VS Code, or install the dependencies with: python -m pip install -r requirements.txt"
    ) from error


def audit_locate_data(requested):
    """Resolve explicit input from the terminal and defaults from the script."""
    if requested is not None:
        candidate = requested.expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"CSV file not found: {candidate}")
        return candidate
    candidates = (
        PROJECT_ROOT / "data" / "raw" / "Cut.csv",
        PROJECT_ROOT / "Cut.csv",
        PROJECT_ROOT.parent / "Case_2_Production_Cut" / "Case_2_Production_Cut" / "Cut.csv",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "Place the authorized Cut.csv in data/raw/, or provide its location with --data."
    )


def audit_read_numeric_csv(path):
    """Validate a complete numeric table and preserve its original records."""
    source = path.read_bytes()
    reader = csv.reader(io.StringIO(source.decode("utf-8-sig"), newline=""), strict=True)
    fields = next(reader, [])
    if not fields or any((not field.strip() for field in fields)):
        raise ValueError("The CSV must have named header fields.")
    if len(fields) < 2:
        raise ValueError("Pairwise analysis requires at least two numeric fields.")
    if len(fields) != len(set(fields)):
        raise ValueError("Duplicate header names require review.")
    records = [row for row in reader if row]
    if len(records) < 3:
        raise ValueError("At least three data records are required.")
    if any((len(row) != len(fields) for row in records)):
        raise ValueError("Record widths do not match the header.")
    missing_tokens = {"", "na", "n/a", "nan", "null", "none", "<na>", "?", "-"}
    missing_counts = {
        field: sum((row[j].strip().lower() in missing_tokens for row in records))
        for j, field in enumerate(fields)
    }
    if any(missing_counts.values()):
        raise ValueError(f"Missing-value markers require an agreed handling rule: {missing_counts}")
    try:
        values = np.asarray(records, dtype=float)
    except ValueError as error:
        raise ValueError(
            "Nonnumeric fields require an agreed association measure or encoding."
        ) from error
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite numeric values require review.")
    audit = {
        "input_filename": path.name,
        "input_sha256": hashlib.sha256(source).hexdigest(),
        "records": len(records),
        "fields": len(fields),
        "missing_marker_counts": missing_counts,
        "exact_duplicate_extra_records": len(records) - len({tuple(row) for row in records}),
        "constant_columns": [
            fields[j] for j in range(len(fields)) if np.unique(values[:, j]).size == 1
        ],
        "exactly_equal_column_pairs": [
            [fields[i], fields[j]]
            for i in range(len(fields))
            for j in range(i + 1, len(fields))
            if np.array_equal(values[:, i], values[:, j])
        ],
    }
    if "Y" in fields:
        counts = Counter((row[fields.index("Y")] for row in records))
        audit["Y_counts"] = dict(sorted(counts.items()))
    return (fields, values, audit)


def audit_average_ranks(values):
    """Assign one-based average ranks to tied numeric values."""
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + 1 + end) / 2
        start = end
    return result


# The same correlation calculation accepts raw values for Pearson or average ranks for Spearman.
def audit_correlation_matrix(values):
    """Keep constant rows and columns undefined instead of assigning zero."""
    if values.shape[1] == 1:
        return np.array([[1.0 if np.unique(values[:, 0]).size > 1 else np.nan]])
    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = np.corrcoef(values, rowvar=False)
    return np.clip(matrix, -1.0, 1.0)


def audit_finite_number(value):
    """Represent undefined coefficients as empty cells in CSV outputs."""
    return float(value) if np.isfinite(value) else None


def audit_build_pair_table(fields, pearson, spearman, n_records):
    """Use each unordered pair once, without self-pairs or mirrored duplicates."""
    rows = []
    for i, left in enumerate(fields):
        for j in range(i + 1, len(fields)):
            p = audit_finite_number(pearson[i, j])
            s = audit_finite_number(spearman[i, j])
            rows.append(
                {
                    "left_id": f"F{i + 1:02d}",
                    "left_field": left,
                    "right_id": f"F{j + 1:02d}",
                    "right_field": fields[j],
                    "n_records": n_records,
                    "pearson_r": p,
                    "spearman_rho": s,
                    "abs_pearson": abs(p) if p is not None else None,
                    "abs_spearman": abs(s) if s is not None else None,
                    "identical_columns": False,
                }
            )
    for metric, rank_name in (
        ("abs_pearson", "pearson_abs_dense_rank"),
        ("abs_spearman", "spearman_abs_dense_rank"),
    ):
        scores = sorted(
            {round(row[metric], 12) for row in rows if row[metric] is not None}, reverse=True
        )
        ranks = {score: rank + 1 for rank, score in enumerate(scores)}
        for row in rows:
            row[rank_name] = ranks[round(row[metric], 12)] if row[metric] is not None else None
    return rows


def audit_sort_pairs(rows, metric):
    """Place undefined coefficients after the finite absolute correlations."""
    return sorted(
        rows, key=lambda row: row[metric] if row[metric] is not None else -1, reverse=True
    )


def audit_write_csv(path, rows, fields):
    """Use UTF-8 BOM so English field names open consistently in Windows Excel."""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_write_matrix(path, fields, matrix):
    rows = [
        {
            "feature": field,
            **{name: audit_finite_number(matrix[i, j]) for j, name in enumerate(fields)},
        }
        for i, field in enumerate(fields)
    ]
    audit_write_csv(path, rows, ["feature", *fields])


def audit_plot_heatmap(path, fields, matrix, method, n_records):
    """Use full row labels and compact column IDs for a readable 24-field matrix."""
    count = len(fields)
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#dedede")
    fig, ax = plt.subplots(figsize=(18, 15), layout="constrained")
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap=cmap, vmin=-1, vmax=1)
    ids = [f"F{i + 1:02d}" for i in range(count)]
    ax.set_xticks(range(count), ids, fontsize=9)
    ax.set_yticks(
        range(count), [f"{code}  {field}" for code, field in zip(ids, fields)], fontsize=9
    )
    ax.set_xlabel(
        "Feature ID, matched to the row labels\nGrey cells indicate undefined correlations for constant fields.",
        labelpad=12,
    )
    ax.set_title(
        f"{method} correlation\n{n_records:,} original records, {count} numeric fields",
        fontsize=17,
        pad=18,
    )
    ax.set_xticks(np.arange(-0.5, count, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, count, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.35)
    ax.tick_params(which="minor", bottom=False, left=False)
    for i in range(count):
        for j in range(count):
            value = matrix[i, j]
            label = f"{value:.2f}" if np.isfinite(value) else "NA"
            if np.isfinite(value) and abs(value) < 0.005:
                label = "0.00"
            color = "white" if np.isfinite(value) and abs(value) >= 0.6 else "#171717"
            ax.text(j, i, label, ha="center", va="center", fontsize=7, color=color)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.025, shrink=0.85)
    colorbar.set_label("Correlation coefficient")
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def audit_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Path to an authorized local CSV.")
    parser.add_argument("--output-dir", type=Path, default=stage_path("pairwise"))
    args = parser.parse_args()
    try:
        source = audit_locate_data(args.data)
        fields, values, audit = audit_read_numeric_csv(source)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    output = args.output_dir.expanduser().resolve()
    output_names = {
        "pearson_matrix.csv",
        "spearman_matrix.csv",
        "pairs_by_pearson.csv",
        "pairs_by_spearman.csv",
        "feature_dictionary.csv",
        "correlations_with_Y.csv",
        "pearson_heatmap.png",
        "spearman_heatmap.png",
        "data_audit.json",
    }
    if source in {output / name for name in output_names}:
        parser.error("The output directory would overwrite the input file.")
    pearson = audit_correlation_matrix(values)
    ranked_values = np.column_stack([audit_average_ranks(values[:, i]) for i in range(len(fields))])
    spearman = audit_correlation_matrix(ranked_values)
    pairs = audit_build_pair_table(fields, pearson, spearman, len(values))
    for pair in pairs:
        left = fields.index(pair["left_field"])
        right = fields.index(pair["right_field"])
        pair["identical_columns"] = bool(np.array_equal(values[:, left], values[:, right]))
    pearson_pairs = audit_sort_pairs(pairs, "abs_pearson")
    spearman_pairs = audit_sort_pairs(pairs, "abs_spearman")
    dictionary = [
        {
            "feature_id": f"F{i + 1:02d}",
            "field": field,
            "distinct_values": int(np.unique(values[:, i]).size),
            "constant": field in audit["constant_columns"],
        }
        for i, field in enumerate(fields)
    ]
    audit.update(
        {
            "analysis": "All original records, including repeated records and extremes",
            "methods": ["Pearson", "Spearman with average ranks for ties"],
            "unordered_pairs": len(pairs),
            "defined_pairs": sum((row["pearson_r"] is not None for row in pairs)),
            "rank_tie_precision_decimals": 12,
            "software": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "randomness": "Deterministic calculations without random operations",
            "interpretation": [
                "Pearson with a binary 0/1 variable is equivalent to point-biserial correlation.",
                "Spearman evaluates monotonic association using average ranks.",
                "Constant variables have undefined coefficients.",
                "Positive values indicate same-direction association.",
                "Coefficient rankings describe marginal associations in this file.",
                "Sampling context and file order require review before engineering interpretation.",
            ],
        }
    )
    try:
        output.mkdir(parents=True, exist_ok=True)
        audit_write_matrix(output / "pearson_matrix.csv", fields, pearson)
        audit_write_matrix(output / "spearman_matrix.csv", fields, spearman)
        audit_write_csv(output / "pairs_by_pearson.csv", pearson_pairs, list(pairs[0]))
        audit_write_csv(output / "pairs_by_spearman.csv", spearman_pairs, list(pairs[0]))
        audit_write_csv(output / "feature_dictionary.csv", dictionary, list(dictionary[0]))
        if "Y" in fields:
            target_pairs = [
                row for row in pearson_pairs if "Y" in (row["left_field"], row["right_field"])
            ]
            audit_write_csv(output / "correlations_with_Y.csv", target_pairs, list(pairs[0]))
        audit_plot_heatmap(output / "pearson_heatmap.png", fields, pearson, "Pearson", len(values))
        audit_plot_heatmap(
            output / "spearman_heatmap.png", fields, spearman, "Spearman", len(values)
        )
        (output / "data_audit.json").write_text(
            json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    except PermissionError as error:
        parser.exit(
            2,
            f"Could not write an output file: {error}\nClose generated files in other applications, or use a new --output-dir.\n",
        )
    if hashlib.sha256(source.read_bytes()).hexdigest() != audit["input_sha256"]:
        parser.exit(2, "The input file changed during the run. Please run again.\n")
    print(f"Input CSV: {source}")
    print(f"Records: {len(values):,}, numeric fields: {len(fields)}")
    print(f"Unordered pairs: {len(pairs)}, defined pairs: {audit['defined_pairs']}")
    print(f"Constant fields: {audit['constant_columns']}")
    print(f"Exactly equal column pairs: {audit['exactly_equal_column_pairs']}")
    if "Y" in fields:
        print("Strongest Pearson pairs with Y:")
        for row in target_pairs[:5]:
            other = row["right_field"] if row["left_field"] == "Y" else row["left_field"]
            p = f"{row['pearson_r']:+.6f}" if row["pearson_r"] is not None else "NA"
            s = f"{row['spearman_rho']:+.6f}" if row["spearman_rho"] is not None else "NA"
            print(f"  {other}: r={p}, rho={s}")
    print(f"Outputs: {output}")


# REVIEW: Generate an X-field review table and bilingual explanations for approval.
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import platform

review_MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "<na>", "?", "-"}
review_SMALL_LEVEL_LIMIT = 20
review_FIELD_NAMES_ZH = {
    "TFT grinding pressure": "TFT 磨削压力",
    "TFT grinding speed": "TFT 磨削速度",
    "TFT grinding times": "TFT 磨削次数",
    "TFT grinding length compensation value": "TFT 磨削长度补偿值",
    "CF2 grinding pressure": "CF2 磨削压力",
    "CF2 Grinding speed": "CF2 磨削速度",
    "CF2 grinding press-in volume": "CF2 磨削压入量",
    "CF2 grinding length compensation value": "CF2 磨削长度补偿值",
    "Wind blade 3 pressure": "风刀 3 压力",
    "Wind blade 4 pressure": "风刀 4 压力",
    "Downwind knife 1 pressure": "下风刀 1 压力",
    "Downwind knife 4 pressure": "下风刀 4 压力",
    "Inlet wind blade pressure": "入口风刀压力",
    "Inlet downwind knife pressure": "入口下风刀压力",
    "Times of using TFT-A grinding disk": "TFT-A 磨盘使用计数",
    "Times of using TFT-B grinding disk": "TFT-B 磨盘使用计数",
    "Use times of CF2-A grinding disc": "CF2-A 磨盘使用计数",
    "Use times of CF2-B grinding disc": "CF2-B 磨盘使用计数",
    "Vacuum the arm after grinding": "磨削后机械臂真空读数",
    "Upper water knife 2 Pressure": "上水刀 2 压力",
    "Down water knife 2 Pressure": "下水刀 2 压力",
    "Up Feeding knife pressure": "上送料刀压力",
    "Down Feeding knife pressure": "下送料刀压力",
}


def review_load_records(path, target):
    """Read all records while preserving strings for validation."""
    raw = path.read_bytes()
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    fields = next(reader, [])
    if not fields or any((not field.strip() for field in fields)):
        raise ValueError("A header with named fields is required.")
    if len(fields) != len(set(fields)):
        raise ValueError("Duplicate header names require separate review.")
    if target not in fields:
        raise ValueError(f"The designated target {target!r} is missing.")
    records = [row for row in reader if row]
    if not records or any((len(row) != len(fields) for row in records)):
        raise ValueError("The CSV must contain records with consistent field counts.")
    return (raw, fields, records)


def review_inspect_column(field, index, records, x_number):
    """Collect numeric evidence without defining physical validity limits."""
    parsed = []
    missing = non_numeric = non_finite = 0
    for record in records:
        text = record[index].strip()
        if text.lower() in review_MISSING_TOKENS:
            missing += 1
            parsed.append(None)
            continue
        try:
            number = float(text)
        except ValueError:
            non_numeric += 1
            parsed.append(None)
            continue
        if not math.isfinite(number):
            non_finite += 1
            parsed.append(None)
            continue
        parsed.append(number)
    valid = [value for value in parsed if value is not None]
    counts = Counter(valid)
    distinct = len(counts)
    mode, frequency = counts.most_common(1)[0] if counts else (None, 0)
    is_counter = "using" in field.lower() or "use times" in field.lower()
    complete = len(valid) == len(records)
    changes = (
        [right - left for left, right in zip(valid, valid[1:])] if complete and is_counter else []
    )
    evidence = {
        "x_id": f"X{x_number:02d}",
        "heatmap_id": f"F{index + 1:02d}",
        "field": field,
        "field_zh": review_FIELD_NAMES_ZH.get(field, field),
        "records": len(records),
        "valid_numeric_count": len(valid),
        "missing_count": missing,
        "non_numeric_count": non_numeric,
        "non_finite_count": non_finite,
        "distinct_numeric_values": distinct,
        "observed_min": min(valid) if valid else None,
        "observed_max": max(valid) if valid else None,
        "most_common_value": mode,
        "most_common_share": frequency / len(records),
        "values_if_at_most_20": (
            " | ".join((f"{value:g}" for value in sorted(counts)))
            if distinct <= review_SMALL_LEVEL_LIMIT
            else ""
        ),
        "constant_observed": complete and distinct == 1,
        "small_number_of_levels": complete and 1 <= distinct <= review_SMALL_LEVEL_LIMIT,
        "name_suggests_usage_counter": is_counter,
        "adjacent_increases": (
            sum((value > 0 for value in changes)) if is_counter and complete else None
        ),
        "adjacent_decreases": (
            sum((value < 0 for value in changes)) if is_counter and complete else None
        ),
        "adjacent_equal": (
            sum((value == 0 for value in changes)) if is_counter and complete else None
        ),
        "identical_group": "",
        "identical_to_x_ids": "",
        "physical_unit_status": "UNCONFIRMED",
        "physical_validity_status": "UNCONFIRMED",
        "domain_relevance_status": "UNCONFIRMED",
    }
    signature = tuple(parsed) if complete else None
    return (evidence, signature)


# Check exact equality before recommending a merge. A high correlation alone is insufficient.
def review_assign_duplicate_groups(evidence_rows, signatures):
    """Identify columns with exactly equal finite numeric sequences."""
    by_values = defaultdict(list)
    for row, signature in zip(evidence_rows, signatures):
        if signature is not None:
            by_values[signature].append(row)
    groups = []
    for members in by_values.values():
        if len(members) < 2:
            continue
        group_id = f"D{len(groups) + 1:02d}"
        ids = [member["x_id"] for member in members]
        for member in members:
            member["identical_group"] = group_id
            member["identical_to_x_ids"] = " | ".join(
                (code for code in ids if code != member["x_id"])
            )
        groups.append(
            {
                "group": group_id,
                "x_ids": ids,
                "fields": [member["field"] for member in members],
                "provisional_representative": ids[0],
            }
        )
    return groups


def review_proposed_review(row, representatives):
    """Provide review suggestions while leaving every user decision blank."""
    categories = []
    if row["constant_observed"]:
        categories.append("CONSTANT")
    if row["identical_group"]:
        categories.append("IDENTICAL_VALUES")
    if row["small_number_of_levels"]:
        categories.append("POSSIBLE_SETTING")
    if row["name_suggests_usage_counter"]:
        categories.append("USAGE_COUNTER")
    if not categories:
        categories.append("MEASUREMENT_ROLE_TO_CONFIRM")
    issues = row["missing_count"] + row["non_numeric_count"] + row["non_finite_count"]
    if issues:
        action = "HOLD_FOR_DATA_CHECK / 核查数据格式"
    elif row["constant_observed"]:
        action = "CANDIDATE_DROP_CONSTANT / 常量候选剔除"
    elif row["identical_group"] and representatives[row["identical_group"]] != row["x_id"]:
        action = "CANDIDATE_DROP_AFTER_SOURCE_CHECK / 核对来源后候选去重"
    elif row["identical_group"]:
        action = "PROVISIONAL_GROUP_REPRESENTATIVE / 暂列组内代表"
    else:
        action = "HOLD_FOR_ROLE_CONFIRMATION / 确认用途后决定"
    question_en = "Confirm whether the field is a setpoint or observed reading, its unit, process limits, relevance and recording time."
    question_zh = "确认设定值或实测值、单位、合理范围、业务相关性及记录时点。"
    if row["name_suggests_usage_counter"]:
        question_en = "Confirm counter scope, reset/replacement rules, equipment identity, file ordering and availability at the intended analysis time."
        question_zh = "确认计数对象、清零或更换规则、设备身份、文件排序及研究时点的可用性。"
    if "Vacuum" in row["field"]:
        question_en = (
            "Confirm the physical quantity, unit and recording time relative to the Y observation."
        )
        question_zh = "确认实际物理量、单位，以及相对于 Y 观测的记录时点。"
    if row["identical_group"]:
        question_en += " Check whether matching columns are aliases, copied records or distinct devices with the same logged values."
        question_zh += " 核对相同列是否为别名、复制记录，或不同装置记录了相同数值。"
    if row["constant_observed"]:
        question_en += " This field has one observed value in this file."
        question_zh += " 当前文件中该列只有一个观测值。"
    return {
        "x_id": row["x_id"],
        "heatmap_id": row["heatmap_id"],
        "field": row["field"],
        "field_zh": row["field_zh"],
        "review_category": " | ".join(categories),
        "distinct_values": row["distinct_numeric_values"],
        "observed_range": (
            f"{row['observed_min']:g} to {row['observed_max']:g}"
            if row["observed_min"] is not None
            else ""
        ),
        "identical_group": row["identical_group"],
        "suggested_action": action,
        "question_en": question_en,
        "question_zh": question_zh,
        "user_decision": "",
        "user_reason": "",
        "confirmed_role": "",
        "confirmed_unit": "",
        "available_before_Y": "",
        "valid_min": "",
        "valid_max": "",
    }


def review_md_cell(value):
    return str(value).replace("|", "/").replace("\n", " ")


def review_build_explanation(rows, evidence, groups, metadata, chinese=False):
    """Produce a complete field-by-field guide from the same review data."""
    if chinese:
        lines = [
            "# X 字段审核说明",
            "",
            f"本表基于当前 CSV 的 {metadata['records']:,} 条记录和 {metadata['x_fields']} 个 X 字段生成。Y 单独作为已指定的目标字段记录。",
            "",
            "审核表用于逐列确认重复、设定、不相关和数据错误问题。候选建议、统计证据和用户处理意见分别记录。所有 user_decision 初始为空。",
            "",
            "## 如何填写",
            "",
            "打开 X_field_review.csv，在 user_decision 填写 KEEP（保留）、DROP（剔除）或 HOLD（继续核查），并可在 user_reason 填写理由。复现实验时读取 Step 2 中已经确认的决定。",
            "",
            "confirmed_role、confirmed_unit、available_before_Y、valid_min 和 valid_max 用于补充你已核实的用途、单位、记录时点和物理范围。available_before_Y 可填 YES、NO 或 UNKNOWN。物理范围栏按源数据单位填写。",
            "",
            "填写后保存为 UTF-8 CSV，并保留字段名和 X 编号。再次生成审核文件时使用新的输出目录，以保护你的审核意见。",
            "",
            "## 判断依据",
            "",
            "- 重复字段按全部记录上的有限数值完全一致识别。不同字段名可能对应不同工位，来源核查后由你选择保留列。",
            "- 常量列在当前样本中只有一个取值，可以列为统计分析的剔除候选。其工程意义仍由业务背景解释。",
            f"- 不同取值不超过 {review_SMALL_LEVEL_LIMIT} 个只触发少量取值的核查提示。POSSIBLE_SETTING 表示待确认的可能设定，离散取值也可能来自实测量化或不同工况。",
            "- 业务相关性需要结合研究问题、工艺流程和观测时点，由你确认。",
            "- 数据检查覆盖缺失标记、非数值和非有限数值。单位及物理上下限确认后才能判断物理有效性。",
            "- 中文字段名根据英文列名暂译，实际工位和物理量由你核实。",
            "",
            "## 当前核查结果",
            "",
            f"- 常量字段共有 {len(metadata['constant_fields'])} 个。",
            f"- 逐行数值相同的字段组共有 {len(groups)} 组。",
            f"- 不同取值不超过 {review_SMALL_LEVEL_LIMIT} 个的字段共有 {metadata['small_level_fields']} 个，包含常量字段。",
            f"- 缺失标记 {metadata['missing_cells']} 个，非数值 {metadata['non_numeric_cells']} 个，非有限数值 {metadata['non_finite_cells']} 个。",
            "- 每列的单位、物理范围和业务相关性均列为待确认。候选审核意见将在你逐列确认后用于下一步处理。",
            "",
            "## 逐列审核摘要",
            "",
            "| 编号 | 中文工作名 | 取值数 | 观测范围 | 相同列组 | 候选建议 |",
            "| --- | --- | ---: | --- | --- | --- |",
        ]
        for row in rows:
            action = row["suggested_action"].split(" / ")[-1]
            lines.append(
                "| "
                + " | ".join(
                    (
                        review_md_cell(v)
                        for v in (
                            row["x_id"],
                            row["field_zh"],
                            row["distinct_values"],
                            row["observed_range"],
                            row["identical_group"] or "-",
                            action,
                        )
                    )
                )
                + " |"
            )
        lines += ["", "## 相同列来源核查", ""]
        for group in groups:
            names = ", ".join(
                (f"{code} ({name})" for code, name in zip(group["x_ids"], group["fields"]))
            )
            lines.append(
                f"- {group['group']} 包含 {names}。暂按原表顺序把 {group['provisional_representative']} 列为代表候选，具体保留哪列由你确认。"
            )
        lines += ["", "## 逐列待确认问题", ""]
        for row in rows:
            lines.append(f"- {row['x_id']}，{row['field_zh']}。{row['question_zh']}")
        lines += [
            "",
            "## 计数与记录时点提示",
            "",
            "磨盘使用计数的相邻增加、减少和相同次数见 X_field_evidence.csv。减少可能与更换、清零、混合设备或排序有关，需要来源信息解释。",
            "CF2-B 使用计数在当前文件行序中单调不减。先确认文件是否按该计数排序，再判断其工艺含义。",
            "磨削后机械臂真空字段需要确认单位及采集时点，再决定是否符合研究问题。",
            "",
            "## 文件与复现",
            "",
            "- X_field_review.csv 是填写处理意见的主表。",
            "- X_field_evidence.csv 提供所有统计证据及相同列对应关系。",
            "- review_metadata.json 记录输入文件 SHA-256、样本数量、检查范围和软件版本。",
            "- explanation_en.md 提供英文说明。",
            "",
            "在仓库根目录运行以下命令可以重新生成审核材料。",
            "",
            "    .\\.venv\\Scripts\\python.exe Step1_DataUnderstanding/step1_data_understanding.py --action review --output-dir local_runs/x_field_review_v2",
            "",
            "在其他电脑上按项目 README 重建环境，将获准 CSV 放在 data/raw/Cut.csv，或使用 --data 指定位置。所有输出路径均可移动。",
            "",
            "本阶段生成审查材料并收集逐列决定。字段筛除和清洗后相关性计算在你确认处理意见后实施。",
        ]
    else:
        lines = [
            "# X-field review guide",
            "",
            f"This review uses {metadata['records']:,} records and {metadata['x_fields']} X fields. The designated target Y is recorded separately.",
            "",
            "The table supports approval of duplicate, setting, relevance and data-error decisions. Candidate suggestions and factual evidence are supplied for review. Every user_decision cell starts empty.",
            "",
            "## Complete the review",
            "",
            "Open X_field_review.csv and enter KEEP, DROP or HOLD in user_decision. Use user_reason for the rationale. The reproduction workflow reads the approved decision file in Step 2.",
            "",
            "Use confirmed_role, confirmed_unit, available_before_Y, valid_min and valid_max for verified process information. available_before_Y accepts YES, NO or UNKNOWN. Physical limits use the source column's units.",
            "",
            "Save edited data as UTF-8 CSV and preserve the source field names and X identifiers. Generate another review in a new output directory to protect manual annotations.",
            "",
            "## Evidence rules",
            "",
            "- Identical columns contain exactly equal finite numeric sequences across all records. Different names may refer to different physical stations, so the retained source field requires approval.",
            "- A constant has one observed value in this sample and is a candidate for exclusion from statistical association analysis. Engineering importance still depends on the process.",
            f"- At most {review_SMALL_LEVEL_LIMIT} distinct values triggers a small-level review flag. POSSIBLE_SETTING is provisional. Quantized measurements and multiple operating regimes can also produce few values.",
            "- Domain relevance requires the research question, process context and observation timing.",
            "- Validation counts cover missing markers, nonnumeric entries and nonfinite numbers. Physical validity requires confirmed units and process limits.",
            "- Chinese field names are working translations inferred from the English headers.",
            "",
            "## Current findings",
            "",
            f"- Constant fields: {len(metadata['constant_fields'])}.",
            f"- Groups of exactly equal numeric columns: {len(groups)}.",
            f"- Fields with at most {review_SMALL_LEVEL_LIMIT} values, including constants: {metadata['small_level_fields']}.",
            f"- Missing markers: {metadata['missing_cells']}, nonnumeric entries: {metadata['non_numeric_cells']}, nonfinite entries: {metadata['non_finite_cells']}.",
            "- Units, physical limits and domain relevance are unconfirmed for every field.",
            "",
            "## Field-by-field summary",
            "",
            "| ID | Original field | Distinct values | Observed range | Identical group | Candidate action |",
            "| --- | --- | ---: | --- | --- | --- |",
        ]
        for row in rows:
            action = row["suggested_action"].split(" / ")[0]
            lines.append(
                "| "
                + " | ".join(
                    (
                        review_md_cell(v)
                        for v in (
                            row["x_id"],
                            row["field"],
                            row["distinct_values"],
                            row["observed_range"],
                            row["identical_group"] or "-",
                            action,
                        )
                    )
                )
                + " |"
            )
        lines += ["", "## Equal-value groups", ""]
        for group in groups:
            names = ", ".join(
                (f"{code} ({name})" for code, name in zip(group["x_ids"], group["fields"]))
            )
            lines.append(
                f"- {group['group']} contains {names}. The first source column, {group['provisional_representative']}, is listed as a provisional representative for review."
            )
        lines += ["", "## Questions for each field", ""]
        for row in rows:
            lines.append(f"- {row['x_id']}, {row['field']}. {row['question_en']}")
        lines += [
            "",
            "## Counter and timing evidence",
            "",
            "Adjacent increases, decreases and equal values for disc-usage counters are listed in X_field_evidence.csv. Decreases can arise from replacement, resets, mixed equipment or file sorting and require source context.",
            "The CF2-B usage counter is nondecreasing in the supplied file order. Confirm whether the data were sorted by this counter before interpreting the engineering relationship.",
            "The post-grinding vacuum field requires confirmation of its unit and recording time relative to the Y observation.",
            "",
            "## Files and reproduction",
            "",
            "- X_field_review.csv is the decision-entry table.",
            "- X_field_evidence.csv supplies column statistics and equal-value mappings.",
            "- review_metadata.json records the input SHA-256, counts, validation scope and runtime.",
            "- explanation_zh.md supplies the Chinese guide.",
            "",
            "Run the following command from the repository root to create another review.",
            "",
            "    .\\.venv\\Scripts\\python.exe Step1_DataUnderstanding/step1_data_understanding.py --action review --output-dir local_runs/x_field_review_v2",
            "",
            "On another computer, recreate the environment using the project README. Put the authorized CSV in data/raw/Cut.csv or pass its location with --data. The script uses portable project paths.",
            "",
            "This stage supplies review evidence and gathers decisions. Field exclusion and post-screening correlation calculation follow the student's approval.",
        ]
    return "\n".join(lines) + "\n"


def review_write_csv(path, rows):
    """Use a UTF-8 BOM for convenient editing in Windows Excel."""
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# A new review sheet is evidence for inspection. Step 2 reads the saved decisions separately.
def review_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--target", default="Y")
    parser.add_argument("--output-dir", type=Path, default=stage_path("x_field_review"))
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    names = (
        "X_field_review.csv",
        "X_field_evidence.csv",
        "review_metadata.json",
        "explanation_en.md",
        "explanation_zh.md",
    )
    if any(((output / name).exists() for name in names)):
        parser.error(
            "Review files already exist. Choose a new --output-dir to protect annotations."
        )
    try:
        source = audit_locate_data(args.data)
        if source in {output / name for name in names}:
            parser.error("An output path would overwrite the source.")
        raw, fields, records = review_load_records(source, args.target)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    evidence, signatures = ([], [])
    for index, field in enumerate(fields):
        if field == args.target:
            continue
        row, signature = review_inspect_column(field, index, records, len(evidence) + 1)
        evidence.append(row)
        signatures.append(signature)
    if not evidence:
        parser.error("At least one X field is required.")
    groups = review_assign_duplicate_groups(evidence, signatures)
    representatives = {group["group"]: group["provisional_representative"] for group in groups}
    review = [review_proposed_review(row, representatives) for row in evidence]
    metadata = {
        "input_filename": source.name,
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "python_version": platform.python_version(),
        "records": len(records),
        "source_fields": len(fields),
        "target": args.target,
        "target_counts": dict(
            sorted(Counter((row[fields.index(args.target)] for row in records)).items())
        ),
        "x_fields": len(evidence),
        "constant_fields": [row["field"] for row in evidence if row["constant_observed"]],
        "equal_value_groups": groups,
        "small_level_threshold": review_SMALL_LEVEL_LIMIT,
        "small_level_fields": sum((row["small_number_of_levels"] for row in evidence)),
        "missing_cells": sum((row["missing_count"] for row in evidence)),
        "non_numeric_cells": sum((row["non_numeric_count"] for row in evidence)),
        "non_finite_cells": sum((row["non_finite_count"] for row in evidence)),
        "physical_units_and_bounds": "UNCONFIRMED",
        "domain_relevance": "UNCONFIRMED",
        "decision_status": "AWAITING_STUDENT_REVIEW",
        "decision_fields": [
            "user_decision",
            "user_reason",
            "confirmed_role",
            "confirmed_unit",
            "available_before_Y",
            "valid_min",
            "valid_max",
        ],
        "candidate_policy": "Constant and later equal-value columns are suggestions. First-in-source representatives are provisional.",
        "randomness": "Deterministic structural checks",
    }
    output.mkdir(parents=True, exist_ok=True)
    review_write_csv(output / "X_field_review.csv", review)
    review_write_csv(output / "X_field_evidence.csv", evidence)
    (output / "review_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for language, chinese in (("en", False), ("zh", True)):
        (output / f"explanation_{language}.md").write_text(
            review_build_explanation(review, evidence, groups, metadata, chinese), encoding="utf-8"
        )
    if hashlib.sha256(source.read_bytes()).hexdigest() != metadata["input_sha256"]:
        parser.exit(
            2, "The input CSV changed during the run. Regenerate the review in a new directory.\n"
        )
    print(f"Records: {len(records)}, X fields: {len(review)}")
    print(f"Constant fields: {len(metadata['constant_fields'])}")
    print(f"Equal-value groups: {len(groups)}")
    print(f"Small-level review flags: {metadata['small_level_fields']}")
    print("All user decisions are blank and awaiting review.")
    print(f"Review folder: {output}")


def main():
    """Run this stage or one named component."""
    stage_cli(
        __doc__,
        {
            "audit": lambda argv: invoke(audit_main, argv),
            "review": lambda argv: invoke(review_main, argv),
        },
    )


if __name__ == "__main__":
    main()
