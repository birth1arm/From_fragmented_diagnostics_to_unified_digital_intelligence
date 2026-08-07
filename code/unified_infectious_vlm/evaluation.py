from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .metrics import (
    BinaryMetrics,
    DecisionCurvePoint,
    binary_metrics,
    calibration_parity_variance,
    decision_curve,
    subgroup_metrics,
    ternary_decisions,
    worst_group_value,
)
from .statistics import (
    ConfidenceInterval,
    DelongResult,
    HeterogeneityResult,
    benjamini_hochberg_adjust,
    bootstrap_confidence_interval,
    cochran_q_test,
    delong_test,
    holm_adjust,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class PredictionRecord:
    image_path: str
    probability: float
    label: int
    cohort: str
    geography: str
    disease: str
    sex: str
    age_stratum: str
    severity: str
    screen_threshold: float
    confirm_threshold: float
    decision: int


@dataclass(frozen=True)
class CohortEvaluation:
    cohort: str
    count: int
    positives: int
    metrics: BinaryMetrics
    auroc_interval: ConfidenceInterval | None
    ece_interval: ConfidenceInterval | None
    brier_interval: ConfidenceInterval | None
    decision_curve: tuple[DecisionCurvePoint, ...]


@dataclass(frozen=True)
class SubgroupEvaluation:
    dimension: str
    values: Mapping[str, BinaryMetrics]
    worst_auroc: float
    worst_ece: float
    brier_variance: float


@dataclass(frozen=True)
class EvaluationReport:
    aggregate: BinaryMetrics
    cohorts: tuple[CohortEvaluation, ...]
    subgroups: tuple[SubgroupEvaluation, ...]
    heterogeneity: HeterogeneityResult | None
    predictions: tuple[PredictionRecord, ...]


class PredictionAccumulator:
    def __init__(self) -> None:
        self.probabilities: list[Tensor] = []
        self.labels: list[Tensor] = []
        self.screen_thresholds: list[Tensor] = []
        self.confirm_thresholds: list[Tensor] = []
        self.paths: list[str] = []
        self.cohorts: list[str] = []
        self.geographies: list[str] = []
        self.diseases: list[str] = []
        self.sexes: list[str] = []
        self.ages: list[str] = []
        self.severities: list[str] = []

    def append(
        self,
        probabilities: Tensor,
        labels: Tensor,
        screen_thresholds: Tensor,
        confirm_thresholds: Tensor,
        paths: Sequence[str],
        cohorts: Sequence[str],
        geographies: Sequence[str],
        diseases: Sequence[str],
        sexes: Sequence[str],
        ages: Sequence[str],
        severities: Sequence[str],
    ) -> None:
        count = probabilities.shape[0]
        sequences = (paths, cohorts, geographies, diseases, sexes, ages, severities)
        if any(len(sequence) != count for sequence in sequences):
            raise ValueError("Prediction metadata must match batch size")
        self.probabilities.append(probabilities.detach().cpu())
        self.labels.append(labels.detach().cpu())
        self.screen_thresholds.append(screen_thresholds.detach().cpu())
        self.confirm_thresholds.append(confirm_thresholds.detach().cpu())
        self.paths.extend(paths)
        self.cohorts.extend(cohorts)
        self.geographies.extend(geographies)
        self.diseases.extend(diseases)
        self.sexes.extend(sexes)
        self.ages.extend(ages)
        self.severities.extend(severities)

    def records(self) -> tuple[PredictionRecord, ...]:
        probabilities = torch.cat(self.probabilities)
        labels = torch.cat(self.labels)
        screen = torch.cat(self.screen_thresholds)
        confirm = torch.cat(self.confirm_thresholds)
        decisions = ternary_decisions(probabilities, screen, confirm)
        return tuple(
            PredictionRecord(
                image_path=self.paths[index],
                probability=float(probabilities[index]),
                label=int(labels[index]),
                cohort=self.cohorts[index],
                geography=self.geographies[index],
                disease=self.diseases[index],
                sex=self.sexes[index],
                age_stratum=self.ages[index],
                severity=self.severities[index],
                screen_threshold=float(screen[index]),
                confirm_threshold=float(confirm[index]),
                decision=int(decisions[index]),
            )
            for index in range(probabilities.shape[0])
        )


def records_to_arrays(records: Sequence[PredictionRecord]) -> tuple[FloatArray, IntArray]:
    probabilities = np.asarray([record.probability for record in records], dtype=np.float64)
    labels = np.asarray([record.label for record in records], dtype=np.int64)
    return probabilities, labels


def category_array(records: Sequence[PredictionRecord], field: str) -> NDArray[np.str_]:
    return np.asarray([str(getattr(record, field)) for record in records], dtype=np.str_)


def geography_codes(records: Sequence[PredictionRecord]) -> IntArray:
    values = category_array(records, "geography")
    categories = {value: index for index, value in enumerate(sorted(set(values.tolist())))}
    return np.asarray([categories[value] for value in values], dtype=np.int64)


def auroc_statistic(probabilities: FloatArray, labels: IntArray) -> float:
    return binary_metrics(probabilities, labels).auroc


def ece_statistic(probabilities: FloatArray, labels: IntArray) -> float:
    return binary_metrics(probabilities, labels).ece


def brier_statistic(probabilities: FloatArray, labels: IntArray) -> float:
    return binary_metrics(probabilities, labels).brier


def safe_interval(
    probabilities: FloatArray,
    labels: IntArray,
    geography: IntArray,
    statistic: object,
    resamples: int,
) -> ConfidenceInterval | None:
    if labels.size < 10 or np.unique(labels).size < 2:
        return None
    function = statistic
    return bootstrap_confidence_interval(
        probabilities,
        labels,
        geography,
        function,
        resamples=resamples,
        seed=42,
    )


def evaluate_cohort(
    records: Sequence[PredictionRecord],
    cohort: str,
    bootstrap_resamples: int = 1000,
    threshold_min: float = 0.05,
    threshold_max: float = 0.25,
    threshold_steps: int = 201,
) -> CohortEvaluation:
    selected = tuple(record for record in records if record.cohort == cohort)
    if not selected:
        raise ValueError(f"No records for cohort {cohort}")
    probabilities, labels = records_to_arrays(selected)
    geography = geography_codes(selected)
    metrics = binary_metrics(probabilities, labels)
    thresholds = np.linspace(threshold_min, threshold_max, threshold_steps)
    return CohortEvaluation(
        cohort=cohort,
        count=len(selected),
        positives=int(labels.sum()),
        metrics=metrics,
        auroc_interval=safe_interval(probabilities, labels, geography, auroc_statistic, bootstrap_resamples),
        ece_interval=safe_interval(probabilities, labels, geography, ece_statistic, bootstrap_resamples),
        brier_interval=safe_interval(probabilities, labels, geography, brier_statistic, bootstrap_resamples),
        decision_curve=decision_curve(probabilities, labels, thresholds),
    )


def evaluate_subgroup(records: Sequence[PredictionRecord], dimension: str) -> SubgroupEvaluation:
    probabilities, labels = records_to_arrays(records)
    groups = category_array(records, dimension).tolist()
    values = subgroup_metrics(probabilities, labels, groups)
    return SubgroupEvaluation(
        dimension=dimension,
        values=values,
        worst_auroc=worst_group_value(values, "auroc", maximize=True),
        worst_ece=worst_group_value(values, "ece", maximize=False),
        brier_variance=calibration_parity_variance(values, "brier"),
    )


def cohort_heterogeneity(cohorts: Sequence[CohortEvaluation]) -> HeterogeneityResult | None:
    effects = []
    variances = []
    for cohort in cohorts:
        interval = cohort.auroc_interval
        if interval is None:
            continue
        standard_error = (interval.upper - interval.lower) / (2.0 * 1.96)
        if standard_error <= 0.0:
            continue
        effects.append(cohort.metrics.auroc)
        variances.append(standard_error**2)
    if len(effects) < 2:
        return None
    return cochran_q_test(np.asarray(effects), np.asarray(variances))


def build_evaluation_report(
    records: Sequence[PredictionRecord],
    bootstrap_resamples: int = 1000,
) -> EvaluationReport:
    probabilities, labels = records_to_arrays(records)
    cohort_names = sorted(set(record.cohort for record in records))
    cohorts = tuple(
        evaluate_cohort(records, cohort, bootstrap_resamples=bootstrap_resamples) for cohort in cohort_names
    )
    dimensions = ("geography", "disease", "sex", "age_stratum", "severity")
    subgroups = tuple(evaluate_subgroup(records, dimension) for dimension in dimensions)
    return EvaluationReport(
        aggregate=binary_metrics(probabilities, labels),
        cohorts=cohorts,
        subgroups=subgroups,
        heterogeneity=cohort_heterogeneity(cohorts),
        predictions=tuple(records),
    )


def compare_models(
    reference: Sequence[PredictionRecord],
    candidate: Sequence[PredictionRecord],
) -> dict[str, DelongResult]:
    reference_lookup = {record.image_path: record for record in reference}
    candidate_lookup = {record.image_path: record for record in candidate}
    shared = sorted(set(reference_lookup).intersection(candidate_lookup))
    by_cohort: dict[str, list[str]] = defaultdict(list)
    for path in shared:
        reference_record = reference_lookup[path]
        candidate_record = candidate_lookup[path]
        if reference_record.label != candidate_record.label:
            raise ValueError(f"Label mismatch for {path}")
        if reference_record.cohort != candidate_record.cohort:
            raise ValueError(f"Cohort mismatch for {path}")
        by_cohort[reference_record.cohort].append(path)
    results = {}
    for cohort, paths in by_cohort.items():
        labels = np.asarray([reference_lookup[path].label for path in paths], dtype=np.int64)
        if np.unique(labels).size < 2:
            continue
        reference_probabilities = np.asarray(
            [reference_lookup[path].probability for path in paths], dtype=np.float64
        )
        candidate_probabilities = np.asarray(
            [candidate_lookup[path].probability for path in paths], dtype=np.float64
        )
        results[cohort] = delong_test(reference_probabilities, candidate_probabilities, labels)
    return results


def corrected_comparisons(
    comparisons: Mapping[str, DelongResult],
) -> tuple[dict[str, float], dict[str, float]]:
    names = sorted(comparisons)
    p_values = [comparisons[name].p_value for name in names]
    holm_values = holm_adjust(p_values)
    fdr_values = benjamini_hochberg_adjust(p_values)
    return (
        {name: float(value) for name, value in zip(names, holm_values, strict=True)},
        {name: float(value) for name, value in zip(names, fdr_values, strict=True)},
    )


def save_predictions(records: Sequence[PredictionRecord], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = tuple(PredictionRecord.__dataclass_fields__)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))


def save_report(report: EvaluationReport, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(asdict(report), indent=2, sort_keys=True), encoding="utf-8")
