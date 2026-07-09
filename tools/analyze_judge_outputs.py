"""Analyze LLM judge outputs and generate summary charts.

This script reads the JSONL produced by ``judge.py --run-llm`` and writes a
small analysis bundle:

- flattened_judgments.csv
- summary_metrics.csv
- top_problem_examples.csv
- charts/*.png
- analysis_summary.md

Example:
    python tools/analyze_judge_outputs.py \
        --judgments runs/may_2026_judge_eval_YYYYMMDD_HHMMSS/judge_outputs.jsonl \
        --records runs/may_2026_judge_eval_YYYYMMDD_HHMMSS/may_2026_enriched.json
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "evalmint_matplotlib"))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs"
PASS_VALUE = "pass"
PASS_FAIL_ORDER = ["pass", "fail", "needs_human_review"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create tables and charts for documentation LLM judge outputs."
    )
    parser.add_argument(
        "--judgments",
        type=Path,
        default=None,
        help=(
            "Path to judge_outputs.jsonl. If omitted, the newest non-empty "
            "judge_outputs.jsonl under runs/ is used."
        ),
    )
    parser.add_argument(
        "--records",
        type=Path,
        default=None,
        help=(
            "Optional enriched input dataset used for segmentation fields such "
            "as queryCategory, resolutionStatus, source counts, and locale rewrites."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for analysis outputs. Defaults to an analysis/ directory "
            "next to the judgments file."
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=25,
        help="Number of highest-risk examples to write to top_problem_examples.csv.",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=3,
        help="Minimum segment size for pass-rate charts.",
    )
    return parser.parse_args()


def find_latest_judgments() -> Path:
    candidates = [
        path
        for path in DEFAULT_RUNS_DIR.glob("*/judge_outputs.jsonl")
        if path.exists() and path.stat().st_size > 0
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No non-empty judge_outputs.jsonl files found under {DEFAULT_RUNS_DIR}."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def find_records_for_judgments(judgments_path: Path) -> Path | None:
    """Find the enriched dataset that belongs to a judge output file."""
    run_dir = judgments_path.parent
    summary_path = run_dir / "run_summary.txt"

    if summary_path.exists():
        for line in summary_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("enriched_dataset="):
                candidate = Path(line.split("=", 1)[1]).expanduser()
                if candidate.exists():
                    return candidate

    candidates = sorted(run_dir.glob("*enriched*.json"))
    if len(candidates) == 1:
        return candidates[0]

    return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    skipped = 0

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                warnings.warn(
                    f"Skipping invalid JSON on line {line_number}. "
                    "This can happen if the file is read while a run is still writing.",
                    stacklevel=2,
                )
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                skipped += 1
                warnings.warn(
                    f"Skipping non-object JSON on line {line_number}.",
                    stacklevel=2,
                )

    if not rows:
        raise ValueError(f"No valid JSON object rows found in {path}.")

    if skipped:
        print(f"Loaded {len(rows)} judgment rows from {path}; skipped {skipped}.")
    else:
        print(f"Loaded {len(rows)} judgment rows from {path}.")

    return rows


def load_records(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()

    with path.open(encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(f"Expected {path} to contain a JSON array.")

    rows: list[dict[str, Any]] = []
    for record in data:
        if not isinstance(record, dict):
            continue

        sources = record.get("normalized_sources") or []
        response_links = record.get("response_links") or []
        locales = [
            source.get("source_locale")
            for source in sources
            if isinstance(source, dict) and source.get("source_locale")
        ]
        fetch_statuses = [
            (source.get("content_fetch") or {}).get("status")
            for source in sources
            if isinstance(source, dict)
        ]

        rows.append(
            {
                "unique_id": record.get("unique_id"),
                "timestamp": record.get("timestamp"),
                "queryCategory": record.get("queryCategory"),
                "resolutionStatus": record.get("resolutionStatus"),
                "source_count": len(sources),
                "response_link_count": len(response_links),
                "fetched_source_count": sum(status == "ok" for status in fetch_statuses),
                "fetch_error_count": sum(status == "error" for status in fetch_statuses),
                "has_fetch_error": any(status == "error" for status in fetch_statuses),
                "localized_source_count": sum(locale != "en" for locale in locales),
                "locale_rewrite_count": sum(
                    bool(source.get("locale_rewritten_for_evaluation"))
                    for source in sources
                    if isinstance(source, dict)
                ),
                "source_locales": ",".join(sorted(set(locales))),
            }
        )

    frame = pd.DataFrame(rows)
    print(f"Loaded {len(frame)} input records from {path}.")
    return frame


def flatten_judgments(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.json_normalize(rows, sep="__")

    numeric_columns = [
        "claim_support__total_factual_claims",
        "claim_support__supported_claims",
        "claim_support__unsupported_claims",
        "claim_support__contradicted_claims",
        "claim_support__unverifiable_claims",
        "link_assessment__suggested_link_count",
        "link_assessment__relevant_link_count",
        "link_assessment__irrelevant_link_count",
        "link_assessment__malformed_or_dead_link_count",
        "source_url_validity__source_url_count",
        "source_url_validity__valid_source_url_count",
        "source_url_validity__partial_source_url_count",
        "source_url_validity__malformed_source_url_count",
        "source_url_validity__canonicalization_failed_count",
    ]
    for column in numeric_columns:
        if column not in frame:
            frame[column] = 0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0)

    total_claims = frame["claim_support__total_factual_claims"].replace(0, pd.NA)
    suggested_links = frame["link_assessment__suggested_link_count"].replace(0, pd.NA)
    source_url_count = frame["source_url_validity__source_url_count"].replace(0, pd.NA)

    frame["is_pass"] = frame.get("pass_fail", "") == PASS_VALUE
    frame["is_fail"] = frame.get("pass_fail", "") == "fail"
    frame["is_needs_human_review"] = frame.get("pass_fail", "") == "needs_human_review"
    frame["support_rate"] = frame["claim_support__supported_claims"] / total_claims
    frame["unsupported_rate"] = frame["claim_support__unsupported_claims"] / total_claims
    frame["contradiction_rate"] = frame["claim_support__contradicted_claims"] / total_claims
    frame["unverifiable_rate"] = frame["claim_support__unverifiable_claims"] / total_claims
    frame["link_relevance_rate"] = (
        frame["link_assessment__relevant_link_count"] / suggested_links
    )
    frame["source_url_valid_rate"] = (
        frame["source_url_validity__valid_source_url_count"] / source_url_count
    )

    flag_columns = [column for column in frame.columns if column.startswith("binary_flags__")]
    if flag_columns:
        for column in flag_columns:
            frame[column] = frame[column].fillna(False).astype(bool)
        frame["binary_flag_count"] = frame[flag_columns].sum(axis=1)
    else:
        frame["binary_flag_count"] = 0

    return frame


def merge_record_metadata(judgments: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    if records.empty:
        return judgments
    if "unique_id" not in judgments or "unique_id" not in records:
        return judgments

    metadata_columns = [
        "unique_id",
        "timestamp",
        "queryCategory",
        "resolutionStatus",
        "source_count",
        "response_link_count",
        "fetched_source_count",
        "fetch_error_count",
        "has_fetch_error",
        "localized_source_count",
        "locale_rewrite_count",
        "source_locales",
    ]
    available_columns = [column for column in metadata_columns if column in records]
    return judgments.merge(records[available_columns], on="unique_id", how="left")


def setup_plots() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["xtick.labelsize"] = 9
    plt.rcParams["ytick.labelsize"] = 9


def short_label(value: Any, *, max_chars: int = 72) -> str:
    label = str(value)
    if len(label) <= max_chars:
        return label
    return f"{label[: max_chars - 3]}..."


def save_current_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Tight layout not applied.*",
            category=UserWarning,
        )
        plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Return an approximate binomial proportion confidence interval."""
    if total <= 0:
        return (float("nan"), float("nan"))

    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    half_width = (
        z
        * ((proportion * (1 - proportion) / total + z**2 / (4 * total**2)) ** 0.5)
        / denominator
    )
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def plot_count(frame: pd.DataFrame, column: str, title: str, path: Path) -> None:
    if column not in frame or frame[column].dropna().empty:
        return
    counts = frame[column].fillna("missing").value_counts()
    labels = [short_label(index) for index in counts.index]
    height = max(4.0, 0.45 * len(counts) + 1.5)
    fig, ax = plt.subplots(figsize=(10, height))
    sns.barplot(x=counts.values, y=labels, color="#4C78A8", ax=ax)
    total = counts.sum()
    for index, value in enumerate(counts.values):
        ax.text(
            value + max(total * 0.01, 0.1),
            index,
            f"{value} ({value / total:.1%})",
            va="center",
            fontsize=8,
        )
    ax.set_title(title)
    ax.set_xlabel("Count")
    ax.set_ylabel("")
    ax.set_xlim(0, max(counts.values) * 1.18)
    save_current_plot(path)


def plot_stacked_distribution(
    frame: pd.DataFrame,
    row_column: str,
    column_column: str,
    title: str,
    path: Path,
    *,
    min_count: int = 1,
) -> None:
    if row_column not in frame or column_column not in frame:
        return
    subset = frame[[row_column, column_column]].dropna()
    if subset.empty:
        return

    row_counts = subset[row_column].value_counts()
    keep = row_counts[row_counts >= min_count].index
    subset = subset[subset[row_column].isin(keep)]
    if subset.empty:
        return

    row_counts = subset[row_column].value_counts()
    table = pd.crosstab(subset[row_column], subset[column_column], normalize="index")
    table = table.loc[row_counts.loc[table.index].sort_values(ascending=False).index]
    ordered_columns = [column for column in PASS_FAIL_ORDER if column in table.columns]
    ordered_columns.extend(column for column in table.columns if column not in ordered_columns)
    table = table[ordered_columns]
    table.index = [
        f"{short_label(index, max_chars=68)} (n={int(row_counts[index])})"
        for index in table.index
    ]

    height = max(4.0, 0.48 * len(table) + 1.5)
    ax = table.plot(kind="barh", stacked=True, figsize=(11, height), colormap="Set2")
    ax.set_title(title)
    ax.set_xlabel("Share")
    ax.set_ylabel("")
    ax.legend(title=column_column, bbox_to_anchor=(1.02, 1), loc="upper left")
    save_current_plot(path)


def plot_pass_rate(
    frame: pd.DataFrame,
    segment_column: str,
    title: str,
    path: Path,
    *,
    min_count: int,
) -> None:
    if segment_column not in frame:
        return
    subset = frame[[segment_column, "is_pass"]].dropna()
    if subset.empty:
        return

    grouped = (
        subset.groupby(segment_column)
        .agg(pass_rate=("is_pass", "mean"), pass_count=("is_pass", "sum"), count=("is_pass", "size"))
        .query("count >= @min_count")
        .sort_values(["pass_rate", "count"], ascending=[True, False])
    )
    if grouped.empty:
        return
    grouped[["ci_low", "ci_high"]] = grouped.apply(
        lambda row: pd.Series(wilson_interval(int(row["pass_count"]), int(row["count"]))),
        axis=1,
    )

    height = max(4.0, 0.45 * len(grouped) + 1.5)
    fig, ax = plt.subplots(figsize=(10, height))
    y_positions = list(range(len(grouped)))
    ax.errorbar(
        grouped["pass_rate"],
        y_positions,
        xerr=[
            grouped["pass_rate"] - grouped["ci_low"],
            grouped["ci_high"] - grouped["pass_rate"],
        ],
        fmt="o",
        color="#59A14F",
        ecolor="#9A9A9A",
        capsize=3,
        markersize=6,
    )
    ax.set_yticks(y_positions)
    ax.set_yticklabels([short_label(index, max_chars=82) for index in grouped.index])
    for index, (_, row) in enumerate(grouped.iterrows()):
        label_x = min(float(row["ci_high"]) + 0.015, 0.98)
        ha = "left"
        if label_x >= 0.96:
            label_x = 0.985
            ha = "right"
        ax.text(
            label_x,
            index,
            f"{int(row['pass_count'])}/{int(row['count'])}",
            va="center",
            ha=ha,
            fontsize=8,
        )
    ax.set_title(f"{title} (Wilson 95% CI)")
    ax.set_xlabel("Pass rate")
    ax.set_ylabel("")
    ax.set_xlim(0, 1)
    save_current_plot(path)


def plot_support_rate_histogram(frame: pd.DataFrame, path: Path) -> None:
    if "support_rate" not in frame or frame["support_rate"].dropna().empty:
        return
    values = frame["support_rate"].dropna().astype(float)
    bins = min(20, max(5, int(len(values) ** 0.5)))
    plt.figure(figsize=(9, 5))
    sns.histplot(values, bins=bins, binrange=(0, 1), color="#4C78A8")
    plt.title("Support Rate Distribution")
    plt.xlabel("Supported claims / total factual claims")
    plt.ylabel("Records")
    save_current_plot(path)


def plot_claim_rates_by_pass_fail(frame: pd.DataFrame, path: Path) -> None:
    required = [
        "pass_fail",
        "support_rate",
        "unsupported_rate",
        "contradiction_rate",
        "unverifiable_rate",
    ]
    if any(column not in frame for column in required):
        return

    long = frame[required].melt(
        id_vars="pass_fail",
        var_name="claim_rate_type",
        value_name="rate",
    )
    long = long.dropna()
    if long.empty:
        return

    order = [
        "support_rate",
        "unsupported_rate",
        "contradiction_rate",
        "unverifiable_rate",
    ]
    hue_order = [value for value in PASS_FAIL_ORDER if value in long["pass_fail"].unique()]
    hue_order.extend(value for value in long["pass_fail"].unique() if value not in hue_order)

    plt.figure(figsize=(12, 6))
    sns.boxplot(
        data=long,
        x="claim_rate_type",
        y="rate",
        hue="pass_fail",
        order=order,
        hue_order=hue_order,
        showfliers=False,
    )
    if len(frame) <= 250:
        sns.stripplot(
            data=long,
            x="claim_rate_type",
            y="rate",
            hue="pass_fail",
            order=order,
            hue_order=hue_order,
            dodge=True,
            alpha=0.35,
            size=3,
            legend=False,
        )
    plt.title("Claim Rate Distributions by Pass/Fail")
    plt.xlabel("")
    plt.ylabel("Per-record claim rate")
    plt.ylim(0, 1)
    plt.xticks(rotation=25, ha="right")
    save_current_plot(path)


def plot_binary_flag_rates(frame: pd.DataFrame, path: Path) -> None:
    flag_columns = [column for column in frame.columns if column.startswith("binary_flags__")]
    if not flag_columns:
        return

    rows = []
    total = len(frame)
    for column in flag_columns:
        successes = int(frame[column].sum())
        ci_low, ci_high = wilson_interval(successes, total)
        rows.append(
            {
                "flag": column.replace("binary_flags__", ""),
                "rate": successes / total if total else 0,
                "count": successes,
                "total": total,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    rates = pd.DataFrame(rows).sort_values("rate", ascending=True)
    height = max(4.0, 0.42 * len(rates) + 1.5)
    fig, ax = plt.subplots(figsize=(10, height))
    y_positions = list(range(len(rates)))
    ax.errorbar(
        rates["rate"],
        y_positions,
        xerr=[rates["rate"] - rates["ci_low"], rates["ci_high"] - rates["rate"]],
        fmt="o",
        color="#E15759",
        ecolor="#9A9A9A",
        capsize=3,
        markersize=6,
    )
    ax.set_yticks(y_positions)
    ax.set_yticklabels(rates["flag"])
    for index, row in enumerate(rates.itertuples(index=False)):
        label_x = min(float(row.ci_high) + 0.015, 0.98)
        ha = "left"
        if label_x >= 0.96:
            label_x = 0.985
            ha = "right"
        ax.text(
            label_x,
            index,
            f"{row.count}/{row.total}",
            va="center",
            ha=ha,
            fontsize=8,
        )
    ax.set_title("Binary Failure Flag Rates (Wilson 95% CI)")
    ax.set_xlabel("Share of records")
    ax.set_ylabel("")
    ax.set_xlim(0, 1)
    save_current_plot(path)


def plot_query_category_failure_heatmap(
    frame: pd.DataFrame,
    path: Path,
    *,
    min_count: int,
) -> None:
    required = ["queryCategory", "primary_failure_mode"]
    if any(column not in frame for column in required):
        return
    subset = frame[required].dropna()
    if subset.empty:
        return

    category_counts = subset["queryCategory"].value_counts()
    keep = category_counts[category_counts >= min_count].index
    subset = subset[subset["queryCategory"].isin(keep)]
    if subset.empty:
        return

    table = pd.crosstab(subset["queryCategory"], subset["primary_failure_mode"])
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    table.index = [short_label(index, max_chars=64) for index in table.index]
    table.columns = [short_label(column, max_chars=36) for column in table.columns]

    width = max(8.0, 0.75 * len(table.columns) + 3.0)
    height = max(4.0, 0.42 * len(table) + 2.0)
    plt.figure(figsize=(width, height))
    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", linewidths=0.5)
    plt.title("Failure Modes by Query Category")
    plt.xlabel("Primary failure mode")
    plt.ylabel("")
    plt.xticks(rotation=35, ha="right")
    save_current_plot(path)


def write_summary_tables(frame: pd.DataFrame, output_dir: Path, *, top_n: int) -> None:
    summary_rows: list[dict[str, Any]] = [
        {"metric": "record_count", "value": len(frame)},
        {"metric": "pass_rate", "value": frame["is_pass"].mean()},
        {
            "metric": "fail_rate",
            "value": (frame.get("pass_fail", pd.Series(dtype=str)) == "fail").mean(),
        },
        {
            "metric": "needs_human_review_rate",
            "value": (
                frame.get("pass_fail", pd.Series(dtype=str)) == "needs_human_review"
            ).mean(),
        },
        {"metric": "avg_support_rate", "value": frame["support_rate"].mean()},
        {"metric": "avg_unsupported_rate", "value": frame["unsupported_rate"].mean()},
        {"metric": "avg_contradiction_rate", "value": frame["contradiction_rate"].mean()},
        {"metric": "avg_unverifiable_rate", "value": frame["unverifiable_rate"].mean()},
        {"metric": "avg_link_relevance_rate", "value": frame["link_relevance_rate"].mean()},
        {"metric": "avg_source_url_valid_rate", "value": frame["source_url_valid_rate"].mean()},
    ]

    for column in frame.columns:
        if column.startswith("binary_flags__"):
            summary_rows.append(
                {
                    "metric": f"{column.replace('binary_flags__', '')}_rate",
                    "value": frame[column].mean(),
                }
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "summary_metrics.csv", index=False)

    segment_rows: list[dict[str, Any]] = []
    for segment_column in [
        "difficulty",
        "answerability",
        "citation_alignment",
        "response_link_source_match",
        "queryCategory",
        "resolutionStatus",
    ]:
        if segment_column not in frame:
            continue
        subset = frame[[segment_column, "is_pass"]].dropna()
        if subset.empty:
            continue
        grouped = subset.groupby(segment_column).agg(
            pass_count=("is_pass", "sum"),
            count=("is_pass", "size"),
        )
        for segment_value, row in grouped.iterrows():
            pass_count = int(row["pass_count"])
            count = int(row["count"])
            ci_low, ci_high = wilson_interval(pass_count, count)
            segment_rows.append(
                {
                    "segment": segment_column,
                    "value": segment_value,
                    "pass_count": pass_count,
                    "count": count,
                    "pass_rate": pass_count / count if count else pd.NA,
                    "wilson_95_ci_low": ci_low,
                    "wilson_95_ci_high": ci_high,
                }
            )
    if segment_rows:
        pd.DataFrame(segment_rows).to_csv(output_dir / "segment_pass_rates.csv", index=False)

    ranking = frame.copy()
    ranking["problem_score"] = (
        ranking["claim_support__unsupported_claims"] * 2
        + ranking["claim_support__contradicted_claims"] * 3
        + ranking["claim_support__unverifiable_claims"]
        + ranking["binary_flag_count"]
        + (ranking.get("pass_fail", "") == "fail").astype(int) * 2
    )
    top_columns = [
        "unique_id",
        "pass_fail",
        "problem_score",
        "primary_failure_mode",
        "difficulty",
        "answerability",
        "citation_alignment",
        "response_link_source_match",
        "support_rate",
        "unsupported_rate",
        "contradiction_rate",
        "binary_flag_count",
        "short_rationale",
    ]
    top_columns = [column for column in top_columns if column in ranking]
    ranking.sort_values("problem_score", ascending=False)[top_columns].head(top_n).to_csv(
        output_dir / "top_problem_examples.csv",
        index=False,
    )

    for column in [
        "pass_fail",
        "primary_failure_mode",
        "difficulty",
        "answerability",
        "citation_alignment",
        "response_link_source_match",
        "queryCategory",
        "resolutionStatus",
    ]:
        if column in frame:
            counts = frame[column].fillna("missing").value_counts().rename_axis(column)
            counts.to_frame("count").to_csv(output_dir / f"{column}_counts.csv")


def write_markdown_summary(frame: pd.DataFrame, output_dir: Path, charts_dir: Path) -> None:
    pass_counts = (
        frame.get("pass_fail", pd.Series(dtype=str))
        .fillna("missing")
        .value_counts()
        .to_dict()
    )
    failure_counts = (
        frame.get("primary_failure_mode", pd.Series(dtype=str))
        .fillna("missing")
        .value_counts()
        .head(10)
        .to_dict()
    )

    chart_files = sorted(path.name for path in charts_dir.glob("*.png"))
    lines = [
        "# Judge Output Analysis",
        "",
        f"- Records analyzed: {len(frame)}",
        f"- Pass rate: {frame['is_pass'].mean():.1%}",
        f"- Average support rate: {frame['support_rate'].mean():.1%}",
        f"- Average unsupported rate: {frame['unsupported_rate'].mean():.1%}",
        f"- Average contradiction rate: {frame['contradiction_rate'].mean():.1%}",
        "",
        "## Pass/Fail Counts",
        "",
    ]
    lines.extend(f"- {key}: {value}" for key, value in pass_counts.items())
    lines.extend(["", "## Top Failure Modes", ""])
    lines.extend(f"- {key}: {value}" for key, value in failure_counts.items())
    lines.extend(["", "## Charts", ""])
    lines.extend(f"- charts/{name}" for name in chart_files)
    lines.append("")

    (output_dir / "analysis_summary.md").write_text("\n".join(lines), encoding="utf-8")


def generate_charts(frame: pd.DataFrame, charts_dir: Path, *, min_count: int) -> None:
    setup_plots()

    plot_count(frame, "pass_fail", "Pass/Fail Distribution", charts_dir / "pass_fail_distribution.png")
    plot_count(
        frame,
        "primary_failure_mode",
        "Primary Failure Modes",
        charts_dir / "primary_failure_modes.png",
    )
    plot_count(
        frame,
        "answerability",
        "Answerability Distribution",
        charts_dir / "answerability_distribution.png",
    )
    plot_count(
        frame,
        "difficulty",
        "Difficulty Distribution",
        charts_dir / "difficulty_distribution.png",
    )
    plot_count(
        frame,
        "citation_alignment",
        "Citation Alignment Distribution",
        charts_dir / "citation_alignment_distribution.png",
    )
    plot_count(
        frame,
        "response_link_source_match",
        "Response Link / Source Match",
        charts_dir / "response_link_source_match_distribution.png",
    )

    plot_support_rate_histogram(frame, charts_dir / "support_rate_histogram.png")
    plot_claim_rates_by_pass_fail(frame, charts_dir / "claim_rates_by_pass_fail.png")
    plot_binary_flag_rates(frame, charts_dir / "binary_flag_rates.png")

    plot_pass_rate(
        frame,
        "difficulty",
        "Pass Rate by Difficulty",
        charts_dir / "pass_rate_by_difficulty.png",
        min_count=min_count,
    )
    plot_pass_rate(
        frame,
        "answerability",
        "Pass Rate by Answerability",
        charts_dir / "pass_rate_by_answerability.png",
        min_count=min_count,
    )
    plot_pass_rate(
        frame,
        "queryCategory",
        "Pass Rate by Query Category",
        charts_dir / "pass_rate_by_query_category.png",
        min_count=min_count,
    )

    plot_stacked_distribution(
        frame,
        "difficulty",
        "pass_fail",
        "Pass/Fail by Difficulty",
        charts_dir / "pass_fail_by_difficulty.png",
        min_count=min_count,
    )
    plot_stacked_distribution(
        frame,
        "answerability",
        "pass_fail",
        "Pass/Fail by Answerability",
        charts_dir / "pass_fail_by_answerability.png",
        min_count=min_count,
    )
    plot_stacked_distribution(
        frame,
        "response_link_source_match",
        "pass_fail",
        "Pass/Fail by Response Link / Source Match",
        charts_dir / "link_match_vs_pass_fail.png",
        min_count=min_count,
    )
    plot_stacked_distribution(
        frame,
        "citation_alignment",
        "pass_fail",
        "Pass/Fail by Citation Alignment",
        charts_dir / "citation_alignment_vs_pass_fail.png",
        min_count=min_count,
    )
    plot_stacked_distribution(
        frame,
        "resolutionStatus",
        "pass_fail",
        "Pass/Fail by Resolution Status",
        charts_dir / "resolution_status_vs_pass_fail.png",
        min_count=min_count,
    )

    plot_query_category_failure_heatmap(
        frame,
        charts_dir / "query_category_failure_heatmap.png",
        min_count=min_count,
    )


def main() -> None:
    args = parse_args()
    judgments_path = args.judgments or find_latest_judgments()
    judgments_path = judgments_path.resolve()
    records_path = args.records.resolve() if args.records else find_records_for_judgments(judgments_path)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = judgments_path.parent / "analysis"
    output_dir = output_dir.resolve()
    charts_dir = output_dir / "charts"
    output_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(judgments_path)
    judgments = flatten_judgments(rows)
    if records_path:
        print(f"Using input records from {records_path}.")
    else:
        print("No input records file found; skipping query/source metadata joins.")
    records = load_records(records_path)
    frame = merge_record_metadata(judgments, records)

    frame.to_csv(output_dir / "flattened_judgments.csv", index=False)
    write_summary_tables(frame, output_dir, top_n=args.top_n)
    generate_charts(frame, charts_dir, min_count=args.min_count)
    write_markdown_summary(frame, output_dir, charts_dir)

    chart_count = len(list(charts_dir.glob("*.png")))
    print(f"Wrote analysis tables to {output_dir}.")
    print(f"Wrote {chart_count} chart(s) to {charts_dir}.")


if __name__ == "__main__":
    main()
