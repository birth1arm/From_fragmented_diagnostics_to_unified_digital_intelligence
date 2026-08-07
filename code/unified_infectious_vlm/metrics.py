from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
FLOAT_DTYPE = np.dtype(np.float64)


@dataclass(frozen=True)
class BinaryMetrics:
    auroc: float
    f1: float
    sensitivity: float
    specificity: float
    sensitivity_at_fixed_specificity: float
    brier: float
    ece: float
    calibration_slope: float
    calibration_intercept: float


@dataclass(frozen=True)
class ConfusionCounts:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    @property
    def total(self) -> int:
        return self.true_positive + self.false_positive + self.true_negative + self.false_negative

    @property
    def sensitivity(self) -> float:
        denominator = self.true_positive + self.false_negative
        return self.true_positive / denominator if denominator else float("nan")

    @property
    def specificity(self) -> float:
        denominator = self.true_negative + self.false_positive
        return self.true_negative / denominator if denominator else float("nan")

    @property
    def precision(self) -> float:
        denominator = self.true_positive + self.false_positive
        return self.true_positive / denominator if denominator else float("nan")


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_probability: float
    event_rate: float


@dataclass(frozen=True)
class DecisionCurvePoint:
    threshold: float
    model_net_benefit: float
    treat_all_net_benefit: float
    treat_none_net_benefit: float


def as_numpy(values: Tensor | Sequence[float], dtype: np.dtype[np.float64] = FLOAT_DTYPE) -> FloatArray:
    if isinstance(values, Tensor):
        array = values.detach().cpu().numpy()
    else:
        array = np.asarray(values)
    return np.asarray(array, dtype=dtype)


def validate_binary_inputs(probabilities: FloatArray, targets: IntArray) -> None:
    if probabilities.ndim != 1 or targets.ndim != 1:
        raise ValueError("Probabilities and targets must be vectors")
    if probabilities.shape[0] != targets.shape[0]:
        raise ValueError("Probabilities and targets must have equal length")
    if probabilities.size == 0:
        raise ValueError("Inputs must be non-empty")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("Probabilities must be finite")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("Probabilities must lie in [0, 1]")
    if not np.all(np.isin(targets, (0, 1))):
        raise ValueError("Targets must be binary")


def confusion_counts(probabilities: FloatArray, targets: IntArray, threshold: float) -> ConfusionCounts:
    predictions = probabilities >= threshold
    positive = targets == 1
    return ConfusionCounts(
        true_positive=int(np.sum(predictions & positive)),
        false_positive=int(np.sum(predictions & ~positive)),
        true_negative=int(np.sum(~predictions & ~positive)),
        false_negative=int(np.sum(~predictions & positive)),
    )


def roc_curve(probabilities: FloatArray, targets: IntArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    validate_binary_inputs(probabilities, targets)
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    sorted_targets = targets[order]
    distinct = np.where(np.diff(sorted_probabilities))[0]
    indices = np.r_[distinct, sorted_targets.size - 1]
    true_positives = np.cumsum(sorted_targets)[indices]
    false_positives = 1 + indices - true_positives
    true_positives = np.r_[0, true_positives]
    false_positives = np.r_[0, false_positives]
    positive_count = np.sum(targets == 1)
    negative_count = np.sum(targets == 0)
    if positive_count == 0 or negative_count == 0:
        raise ValueError("AUROC requires both classes")
    tpr = true_positives / positive_count
    fpr = false_positives / negative_count
    thresholds = np.r_[np.inf, sorted_probabilities[indices]]
    return fpr.astype(np.float64), tpr.astype(np.float64), thresholds.astype(np.float64)


def area_under_roc(probabilities: FloatArray, targets: IntArray) -> float:
    fpr, tpr, _ = roc_curve(probabilities, targets)
    return float(np.trapezoid(tpr, fpr))


def f1_score(probabilities: FloatArray, targets: IntArray, threshold: float = 0.5) -> float:
    counts = confusion_counts(probabilities, targets, threshold)
    denominator = 2 * counts.true_positive + counts.false_positive + counts.false_negative
    return 2 * counts.true_positive / denominator if denominator else 0.0


def sensitivity_at_specificity(
    probabilities: FloatArray, targets: IntArray, specificity: float = 0.95
) -> float:
    fpr, tpr, _ = roc_curve(probabilities, targets)
    eligible = tpr[fpr <= 1.0 - specificity + 1e-12]
    return float(np.max(eligible)) if eligible.size else 0.0


def brier_score(probabilities: FloatArray, targets: IntArray) -> float:
    validate_binary_inputs(probabilities, targets)
    return float(np.mean(np.square(probabilities - targets)))


def equal_mass_bins(
    probabilities: FloatArray, targets: IntArray, bins: int = 10
) -> tuple[ReliabilityBin, ...]:
    validate_binary_inputs(probabilities, targets)
    order = np.argsort(probabilities, kind="mergesort")
    segments = np.array_split(order, bins)
    result = []
    for segment in segments:
        if segment.size == 0:
            continue
        selected_probabilities = probabilities[segment]
        selected_targets = targets[segment]
        result.append(
            ReliabilityBin(
                lower=float(selected_probabilities.min()),
                upper=float(selected_probabilities.max()),
                count=int(segment.size),
                mean_probability=float(selected_probabilities.mean()),
                event_rate=float(selected_targets.mean()),
            )
        )
    return tuple(result)


def expected_calibration_error(probabilities: FloatArray, targets: IntArray, bins: int = 10) -> float:
    reliability = equal_mass_bins(probabilities, targets, bins)
    total = sum(item.count for item in reliability)
    return float(
        sum(item.count / total * abs(item.mean_probability - item.event_rate) for item in reliability)
    )


def logit(values: FloatArray, epsilon: float = 1e-6) -> FloatArray:
    clipped = np.clip(values, epsilon, 1.0 - epsilon)
    return np.log(clipped / (1.0 - clipped))


def sigmoid(values: FloatArray) -> FloatArray:
    positive = values >= 0
    result = np.empty_like(values)
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def calibration_coefficients(
    probabilities: FloatArray,
    targets: IntArray,
    iterations: int = 100,
    tolerance: float = 1e-8,
) -> tuple[float, float]:
    validate_binary_inputs(probabilities, targets)
    predictors = np.column_stack((np.ones_like(probabilities), logit(probabilities)))
    coefficients = np.array([0.0, 1.0], dtype=np.float64)
    for _ in range(iterations):
        linear = predictors @ coefficients
        fitted = sigmoid(linear)
        weights = np.clip(fitted * (1.0 - fitted), 1e-8, None)
        gradient = predictors.T @ (targets - fitted)
        hessian = predictors.T @ (weights[:, None] * predictors)
        step = np.linalg.solve(hessian + np.eye(2) * 1e-8, gradient)
        coefficients += step
        if np.linalg.norm(step) <= tolerance:
            break
    return float(coefficients[0]), float(coefficients[1])


def binary_metrics(
    probabilities: Tensor | Sequence[float],
    targets: Tensor | Sequence[int],
    threshold: float = 0.5,
    fixed_specificity: float = 0.95,
    bins: int = 10,
) -> BinaryMetrics:
    probability_array = as_numpy(probabilities)
    target_array = np.asarray(as_numpy(targets), dtype=np.int64)
    validate_binary_inputs(probability_array, target_array)
    counts = confusion_counts(probability_array, target_array, threshold)
    intercept, slope = calibration_coefficients(probability_array, target_array)
    return BinaryMetrics(
        auroc=area_under_roc(probability_array, target_array),
        f1=f1_score(probability_array, target_array, threshold),
        sensitivity=counts.sensitivity,
        specificity=counts.specificity,
        sensitivity_at_fixed_specificity=sensitivity_at_specificity(
            probability_array, target_array, fixed_specificity
        ),
        brier=brier_score(probability_array, target_array),
        ece=expected_calibration_error(probability_array, target_array, bins),
        calibration_slope=slope,
        calibration_intercept=intercept,
    )


def subgroup_metrics(
    probabilities: Tensor | Sequence[float],
    targets: Tensor | Sequence[int],
    groups: Sequence[str],
) -> dict[str, BinaryMetrics]:
    probability_array = as_numpy(probabilities)
    target_array = np.asarray(as_numpy(targets), dtype=np.int64)
    group_array = np.asarray(groups)
    result = {}
    for group in sorted(set(groups)):
        selected = group_array == group
        if np.unique(target_array[selected]).size < 2:
            continue
        result[group] = binary_metrics(probability_array[selected], target_array[selected])
    return result


def vickers_net_benefit(
    probabilities: FloatArray,
    targets: IntArray,
    threshold: float,
) -> float:
    validate_binary_inputs(probabilities, targets)
    counts = confusion_counts(probabilities, targets, threshold)
    sample_count = targets.size
    odds = threshold / (1.0 - threshold)
    return float(counts.true_positive / sample_count - counts.false_positive / sample_count * odds)


def decision_curve(
    probabilities: Tensor | Sequence[float],
    targets: Tensor | Sequence[int],
    thresholds: Iterable[float],
) -> tuple[DecisionCurvePoint, ...]:
    probability_array = as_numpy(probabilities)
    target_array = np.asarray(as_numpy(targets), dtype=np.int64)
    prevalence = float(target_array.mean())
    result = []
    for threshold in thresholds:
        if not 0.0 < threshold < 1.0:
            raise ValueError("Decision thresholds must lie in (0, 1)")
        treat_all = prevalence - (1.0 - prevalence) * threshold / (1.0 - threshold)
        result.append(
            DecisionCurvePoint(
                threshold=float(threshold),
                model_net_benefit=vickers_net_benefit(probability_array, target_array, float(threshold)),
                treat_all_net_benefit=float(treat_all),
                treat_none_net_benefit=0.0,
            )
        )
    return tuple(result)


def discrimination_slope(probabilities: FloatArray, targets: IntArray) -> float:
    positive = probabilities[targets == 1]
    negative = probabilities[targets == 0]
    if positive.size == 0 or negative.size == 0:
        raise ValueError("Discrimination slope requires both classes")
    return float(positive.mean() - negative.mean())


def integrated_discrimination_improvement(
    reference_probabilities: FloatArray,
    candidate_probabilities: FloatArray,
    targets: IntArray,
) -> float:
    reference = discrimination_slope(reference_probabilities, targets)
    candidate = discrimination_slope(candidate_probabilities, targets)
    return candidate - reference


def net_reclassification_improvement(
    reference_probabilities: FloatArray,
    candidate_probabilities: FloatArray,
    targets: IntArray,
    thresholds: Sequence[float],
) -> tuple[float, float, float]:
    boundaries = np.asarray(sorted(thresholds), dtype=np.float64)
    reference_class = np.digitize(reference_probabilities, boundaries)
    candidate_class = np.digitize(candidate_probabilities, boundaries)
    events = targets == 1
    non_events = targets == 0
    event_up = np.mean(candidate_class[events] > reference_class[events])
    event_down = np.mean(candidate_class[events] < reference_class[events])
    non_event_down = np.mean(candidate_class[non_events] < reference_class[non_events])
    non_event_up = np.mean(candidate_class[non_events] > reference_class[non_events])
    event_nri = float(event_up - event_down)
    non_event_nri = float(non_event_down - non_event_up)
    return event_nri, non_event_nri, event_nri + non_event_nri


def ternary_decisions(
    probabilities: Tensor,
    screen_thresholds: Tensor,
    confirm_thresholds: Tensor,
) -> Tensor:
    if not probabilities.shape == screen_thresholds.shape == confirm_thresholds.shape:
        raise ValueError("Probabilities and thresholds must have equal shapes")
    decisions = torch.zeros_like(probabilities, dtype=torch.long)
    decisions = torch.where(probabilities >= screen_thresholds, torch.ones_like(decisions), decisions)
    decisions = torch.where(probabilities >= confirm_thresholds, torch.full_like(decisions, 2), decisions)
    return decisions


def worst_group_value(metrics: Mapping[str, BinaryMetrics], field: str, maximize: bool = True) -> float:
    values = [float(getattr(item, field)) for item in metrics.values()]
    if not values:
        raise ValueError("No subgroup metrics available")
    return min(values) if maximize else max(values)


def calibration_parity_variance(metrics: Mapping[str, BinaryMetrics], field: str = "brier") -> float:
    values = np.asarray([float(getattr(item, field)) for item in metrics.values()], dtype=np.float64)
    if values.size < 2:
        return 0.0
    return float(np.var(values))
