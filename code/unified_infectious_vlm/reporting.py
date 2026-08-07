from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .evaluation import CohortEvaluation, EvaluationReport, PredictionRecord, SubgroupEvaluation
from .metrics import BinaryMetrics
from .statistics import ConfidenceInterval, DelongResult, HeterogeneityResult


@dataclass(frozen=True)
class MetricCell:
    estimate: float
    lower: float | None = None
    upper: float | None = None
    digits: int = 3

    def formatted(self) -> str:
        estimate = f"{self.estimate:.{self.digits}f}"
        if self.lower is None or self.upper is None:
            return estimate
        return f"{estimate} ({self.lower:.{self.digits}f}-{self.upper:.{self.digits}f})"


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]

    def validate(self) -> None:
        width = len(self.columns)
        if width == 0:
            raise ValueError("Table has no columns")
        for index, row in enumerate(self.rows):
            if len(row) != width:
                raise ValueError(f"Row {index} has {len(row)} cells instead of {width}")


@dataclass(frozen=True)
class ModelComparisonRow:
    cohort: str
    reference_auroc: float
    candidate_auroc: float
    difference: float
    p_value: float
    adjusted_p_value: float


@dataclass(frozen=True)
class ComputeBudget:
    gpu_model: str
    gpu_count: int
    vram_gb: int
    gpu_hours: float
    total_parameters_millions: float
    trainable_parameters_millions: float
    forward_flops_billions: float
    latency_milliseconds: float

    @property
    def wall_clock_hours(self) -> float:
        return self.gpu_hours / self.gpu_count


FULL_SYSTEM_COMPUTE = ComputeBudget(
    gpu_model="NVIDIA H100",
    gpu_count=8,
    vram_gb=80,
    gpu_hours=205.0,
    total_parameters_millions=70322.0,
    trainable_parameters_millions=378.0,
    forward_flops_billions=8523.0,
    latency_milliseconds=162.0,
)


def interval_cell(estimate: float, interval: ConfidenceInterval | None, digits: int = 3) -> MetricCell:
    if interval is None:
        return MetricCell(estimate=estimate, digits=digits)
    return MetricCell(
        estimate=estimate,
        lower=interval.lower,
        upper=interval.upper,
        digits=digits,
    )


def metrics_row(name: str, metrics: BinaryMetrics) -> tuple[str, ...]:
    return (
        name,
        f"{metrics.auroc:.3f}",
        f"{metrics.f1:.3f}",
        f"{metrics.sensitivity:.3f}",
        f"{metrics.specificity:.3f}",
        f"{metrics.sensitivity_at_fixed_specificity:.3f}",
        f"{metrics.brier:.4f}",
        f"{metrics.ece:.4f}",
        f"{metrics.calibration_slope:.3f}",
        f"{metrics.calibration_intercept:.3f}",
    )


def aggregate_table(report: EvaluationReport) -> Table:
    columns = (
        "Cohort",
        "AUROC",
        "F1",
        "Sensitivity",
        "Specificity",
        "Sensitivity at 95% specificity",
        "Brier",
        "ECE",
        "Calibration slope",
        "Calibration intercept",
    )
    rows = [metrics_row("Aggregate", report.aggregate)]
    rows.extend(metrics_row(cohort.cohort, cohort.metrics) for cohort in report.cohorts)
    table = Table(name="aggregate_performance", columns=columns, rows=tuple(rows))
    table.validate()
    return table


def confidence_interval_table(cohorts: Sequence[CohortEvaluation]) -> Table:
    columns = ("Cohort", "N", "Positive", "AUROC", "ECE", "Brier")
    rows = []
    for cohort in cohorts:
        auroc = interval_cell(cohort.metrics.auroc, cohort.auroc_interval).formatted()
        ece = interval_cell(cohort.metrics.ece, cohort.ece_interval, digits=4).formatted()
        brier = interval_cell(cohort.metrics.brier, cohort.brier_interval, digits=4).formatted()
        rows.append((cohort.cohort, str(cohort.count), str(cohort.positives), auroc, ece, brier))
    table = Table(name="confidence_intervals", columns=columns, rows=tuple(rows))
    table.validate()
    return table


def subgroup_table(subgroups: Sequence[SubgroupEvaluation]) -> Table:
    columns = ("Dimension", "Value", "AUROC", "ECE", "Brier", "F1")
    rows = []
    for subgroup in subgroups:
        for value, metrics in sorted(subgroup.values.items()):
            rows.append(
                (
                    subgroup.dimension,
                    value,
                    f"{metrics.auroc:.3f}",
                    f"{metrics.ece:.4f}",
                    f"{metrics.brier:.4f}",
                    f"{metrics.f1:.3f}",
                )
            )
    table = Table(name="subgroup_performance", columns=columns, rows=tuple(rows))
    table.validate()
    return table


def equity_summary_table(subgroups: Sequence[SubgroupEvaluation]) -> Table:
    columns = ("Dimension", "Worst AUROC", "Worst ECE", "Brier variance")
    rows = tuple(
        (
            subgroup.dimension,
            f"{subgroup.worst_auroc:.3f}",
            f"{subgroup.worst_ece:.4f}",
            f"{subgroup.brier_variance:.6f}",
        )
        for subgroup in subgroups
    )
    table = Table(name="equity_summary", columns=columns, rows=rows)
    table.validate()
    return table


def decision_curve_table(cohort: CohortEvaluation) -> Table:
    columns = ("Threshold", "Model", "Treat all", "Treat none")
    rows = tuple(
        (
            f"{point.threshold:.3f}",
            f"{point.model_net_benefit:.6f}",
            f"{point.treat_all_net_benefit:.6f}",
            f"{point.treat_none_net_benefit:.6f}",
        )
        for point in cohort.decision_curve
    )
    table = Table(name=f"decision_curve_{cohort.cohort}", columns=columns, rows=rows)
    table.validate()
    return table


def heterogeneity_table(result: HeterogeneityResult | None) -> Table:
    columns = ("Cochran Q", "df", "p", "I2", "tau2", "Pooled effect", "Pooled SE")
    if result is None:
        rows = (("NA", "NA", "NA", "NA", "NA", "NA", "NA"),)
    else:
        rows = (
            (
                f"{result.cochran_q:.4f}",
                str(result.degrees_of_freedom),
                f"{result.p_value:.6g}",
                f"{result.i_squared:.2f}",
                f"{result.tau_squared:.6f}",
                f"{result.pooled_effect:.4f}",
                f"{result.pooled_standard_error:.4f}",
            ),
        )
    table = Table(name="heterogeneity", columns=columns, rows=rows)
    table.validate()
    return table


def comparison_table(
    comparisons: Mapping[str, DelongResult],
    adjusted_p_values: Mapping[str, float],
) -> Table:
    columns = ("Cohort", "Reference AUROC", "Candidate AUROC", "Difference", "p", "Adjusted p")
    rows = []
    for cohort in sorted(comparisons):
        result = comparisons[cohort]
        rows.append(
            (
                cohort,
                f"{result.auc_reference:.3f}",
                f"{result.auc_candidate:.3f}",
                f"{result.difference:.3f}",
                f"{result.p_value:.6g}",
                f"{adjusted_p_values[cohort]:.6g}",
            )
        )
    table = Table(name="model_comparison", columns=columns, rows=tuple(rows))
    table.validate()
    return table


def compute_table(budget: ComputeBudget = FULL_SYSTEM_COMPUTE) -> Table:
    columns = (
        "GPU",
        "Count",
        "VRAM per GPU",
        "GPU hours",
        "Wall clock hours",
        "Total params M",
        "Trainable params M",
        "FLOPs G",
        "Latency ms",
    )
    rows = (
        (
            budget.gpu_model,
            str(budget.gpu_count),
            str(budget.vram_gb),
            f"{budget.gpu_hours:.1f}",
            f"{budget.wall_clock_hours:.3f}",
            f"{budget.total_parameters_millions:.1f}",
            f"{budget.trainable_parameters_millions:.1f}",
            f"{budget.forward_flops_billions:.1f}",
            f"{budget.latency_milliseconds:.1f}",
        ),
    )
    table = Table(name="compute_budget", columns=columns, rows=rows)
    table.validate()
    return table


def write_csv(table: Table, path: str | Path) -> None:
    table.validate()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(table.columns)
        writer.writerows(table.rows)


def write_json(table: Table, path: str | Path) -> None:
    table.validate()
    payload = [dict(zip(table.columns, row, strict=True)) for row in table.rows]
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def report_tables(report: EvaluationReport) -> tuple[Table, ...]:
    tables = [
        aggregate_table(report),
        confidence_interval_table(report.cohorts),
        subgroup_table(report.subgroups),
        equity_summary_table(report.subgroups),
        heterogeneity_table(report.heterogeneity),
        compute_table(),
    ]
    tables.extend(decision_curve_table(cohort) for cohort in report.cohorts)
    return tuple(tables)


def write_report_bundle(report: EvaluationReport, directory: str | Path) -> None:
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    for table in report_tables(report):
        write_csv(table, destination / f"{table.name}.csv")
        write_json(table, destination / f"{table.name}.json")


def threshold_summary(records: Sequence[PredictionRecord]) -> Table:
    by_cohort: dict[str, list[PredictionRecord]] = {}
    for record in records:
        by_cohort.setdefault(record.cohort, []).append(record)
    columns = ("Cohort", "Screen mean", "Screen SD", "Confirm mean", "Confirm SD", "Gap mean")
    rows = []
    for cohort, values in sorted(by_cohort.items()):
        screen = np.asarray([value.screen_threshold for value in values])
        confirm = np.asarray([value.confirm_threshold for value in values])
        rows.append(
            (
                cohort,
                f"{screen.mean():.4f}",
                f"{screen.std(ddof=1):.4f}",
                f"{confirm.mean():.4f}",
                f"{confirm.std(ddof=1):.4f}",
                f"{(confirm - screen).mean():.4f}",
            )
        )
    table = Table(name="threshold_summary", columns=columns, rows=tuple(rows))
    table.validate()
    return table


def decision_counts(records: Sequence[PredictionRecord]) -> Table:
    by_cohort: dict[str, list[PredictionRecord]] = {}
    for record in records:
        by_cohort.setdefault(record.cohort, []).append(record)
    columns = ("Cohort", "Refer out", "Indeterminate", "Treat now", "Total")
    rows = []
    for cohort, values in sorted(by_cohort.items()):
        counts = [sum(record.decision == value for record in values) for value in range(3)]
        rows.append((cohort, str(counts[0]), str(counts[1]), str(counts[2]), str(len(values))))
    table = Table(name="decision_counts", columns=columns, rows=tuple(rows))
    table.validate()
    return table


def finite_table(table: Table) -> bool:
    invalid = {"nan", "inf", "-inf"}
    return all(cell.lower() not in invalid for row in table.rows for cell in row)


def validate_report(report: EvaluationReport) -> tuple[str, ...]:
    issues = []
    if not report.predictions:
        issues.append("No predictions")
    if not report.cohorts:
        issues.append("No cohort evaluations")
    if len(report.subgroups) != 5:
        issues.append("Expected five subgroup dimensions")
    paths = [record.image_path for record in report.predictions]
    if len(paths) != len(set(paths)):
        issues.append("Prediction paths are not unique")
    for record in report.predictions:
        if not 0.0 <= record.probability <= 1.0:
            issues.append(f"Invalid probability: {record.image_path}")
        if record.screen_threshold > record.confirm_threshold:
            issues.append(f"Threshold order violation: {record.image_path}")
    for table in report_tables(report):
        if not finite_table(table):
            issues.append(f"Non-finite cell in {table.name}")
    return tuple(issues)
