from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class ConfidenceInterval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    resamples: int


@dataclass(frozen=True)
class HypothesisTest:
    statistic: float
    p_value: float
    method: str


@dataclass(frozen=True)
class DelongResult:
    auc_reference: float
    auc_candidate: float
    difference: float
    variance: float
    z_score: float
    p_value: float


@dataclass(frozen=True)
class HeterogeneityResult:
    cochran_q: float
    degrees_of_freedom: int
    p_value: float
    i_squared: float
    tau_squared: float
    pooled_effect: float
    pooled_standard_error: float


@dataclass(frozen=True)
class ReclassificationResult:
    event_nri: float
    non_event_nri: float
    total_nri: float
    idi: float


def validate_stratification(labels: IntArray, strata: IntArray) -> None:
    if labels.ndim != 1 or strata.ndim != 1:
        raise ValueError("Labels and strata must be vectors")
    if labels.size != strata.size:
        raise ValueError("Labels and strata must have equal length")
    if labels.size == 0:
        raise ValueError("Inputs must be non-empty")


def combined_strata(labels: IntArray, geography: IntArray) -> IntArray:
    validate_stratification(labels, geography)
    pairs = list(zip(labels.tolist(), geography.tolist(), strict=True))
    lookup = {pair: index for index, pair in enumerate(sorted(set(pairs)))}
    return np.asarray([lookup[pair] for pair in pairs], dtype=np.int64)


def stratified_resample_indices(strata: IntArray, rng: np.random.Generator) -> IntArray:
    pieces = []
    for value in np.unique(strata):
        indices = np.flatnonzero(strata == value)
        pieces.append(rng.choice(indices, size=indices.size, replace=True))
    packed = np.concatenate(pieces)
    return packed[rng.permutation(packed.size)].astype(np.int64)


def stratified_bootstrap_distribution(
    values: FloatArray,
    labels: IntArray,
    geography: IntArray,
    statistic: Callable[[FloatArray, IntArray], float],
    resamples: int = 1000,
    seed: int = 42,
) -> FloatArray:
    if values.size != labels.size or labels.size != geography.size:
        raise ValueError("Bootstrap inputs must have equal length")
    strata = combined_strata(labels, geography)
    rng = np.random.default_rng(seed)
    distribution = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = stratified_resample_indices(strata, rng)
        distribution[index] = statistic(values[selection], labels[selection])
    return distribution


def jackknife_distribution(
    values: FloatArray,
    labels: IntArray,
    statistic: Callable[[FloatArray, IntArray], float],
) -> FloatArray:
    estimates = np.empty(values.size, dtype=np.float64)
    mask = np.ones(values.size, dtype=bool)
    for index in range(values.size):
        mask[index] = False
        estimates[index] = statistic(values[mask], labels[mask])
        mask[index] = True
    return estimates


def bca_interval(
    estimate: float,
    bootstrap: FloatArray,
    jackknife: FloatArray,
    confidence: float = 0.95,
) -> tuple[float, float]:
    less = np.sum(bootstrap < estimate)
    equal = np.sum(bootstrap == estimate)
    proportion = (less + 0.5 * equal) / bootstrap.size
    proportion = np.clip(proportion, 1.0 / (2 * bootstrap.size), 1.0 - 1.0 / (2 * bootstrap.size))
    bias = stats.norm.ppf(proportion)
    jackknife_mean = jackknife.mean()
    deviations = jackknife_mean - jackknife
    numerator = np.sum(deviations**3)
    denominator = 6.0 * np.sum(deviations**2) ** 1.5
    acceleration = numerator / denominator if denominator > 0.0 else 0.0
    alpha = 1.0 - confidence
    normal_quantiles = stats.norm.ppf([alpha / 2.0, 1.0 - alpha / 2.0])
    adjusted = []
    for quantile in normal_quantiles:
        numerator_value = bias + quantile
        denominator_value = 1.0 - acceleration * numerator_value
        adjusted.append(stats.norm.cdf(bias + numerator_value / denominator_value))
    lower, upper = np.quantile(bootstrap, np.clip(adjusted, 0.0, 1.0))
    return float(lower), float(upper)


def bootstrap_confidence_interval(
    values: FloatArray,
    labels: IntArray,
    geography: IntArray,
    statistic: Callable[[FloatArray, IntArray], float],
    resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    estimate = statistic(values, labels)
    bootstrap = stratified_bootstrap_distribution(
        values,
        labels,
        geography,
        statistic,
        resamples=resamples,
        seed=seed,
    )
    jackknife = jackknife_distribution(values, labels, statistic)
    lower, upper = bca_interval(estimate, bootstrap, jackknife, confidence)
    return ConfidenceInterval(
        estimate=estimate,
        lower=lower,
        upper=upper,
        confidence=confidence,
        resamples=resamples,
    )


def compute_midrank(values: FloatArray) -> FloatArray:
    order = np.argsort(values)
    sorted_values = values[order]
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[start:end] = 0.5 * (start + end - 1) + 1.0
        start = end
    result = np.empty(values.size, dtype=np.float64)
    result[order] = ranks
    return result


def fast_delong(predictions: FloatArray, positive_count: int) -> tuple[FloatArray, FloatArray]:
    if predictions.ndim != 2:
        raise ValueError("Predictions must have classifier and sample dimensions")
    classifier_count, sample_count = predictions.shape
    negative_count = sample_count - positive_count
    positive = predictions[:, :positive_count]
    negative = predictions[:, positive_count:]
    positive_ranks = np.empty_like(positive)
    negative_ranks = np.empty_like(negative)
    combined_ranks = np.empty_like(predictions)
    for classifier in range(classifier_count):
        positive_ranks[classifier] = compute_midrank(positive[classifier])
        negative_ranks[classifier] = compute_midrank(negative[classifier])
        combined_ranks[classifier] = compute_midrank(predictions[classifier])
    aucs = combined_ranks[:, :positive_count].sum(axis=1) / (positive_count * negative_count)
    aucs -= (positive_count + 1.0) / (2.0 * negative_count)
    positive_components = (combined_ranks[:, :positive_count] - positive_ranks) / negative_count
    negative_components = 1.0 - (combined_ranks[:, positive_count:] - negative_ranks) / positive_count
    positive_covariance = np.atleast_2d(np.cov(positive_components))
    negative_covariance = np.atleast_2d(np.cov(negative_components))
    covariance = positive_covariance / positive_count + negative_covariance / negative_count
    return aucs, covariance


def delong_test(reference: FloatArray, candidate: FloatArray, labels: IntArray) -> DelongResult:
    if reference.shape != candidate.shape or reference.shape != labels.shape:
        raise ValueError("DeLong inputs must have equal shapes")
    order = np.argsort(-labels)
    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))
    if positive_count < 2 or negative_count < 2:
        raise ValueError("DeLong test requires at least two samples per class")
    predictions = np.vstack((reference[order], candidate[order]))
    aucs, covariance = fast_delong(predictions, positive_count)
    contrast = np.array([-1.0, 1.0])
    variance = float(contrast @ covariance @ contrast.T)
    difference = float(aucs[1] - aucs[0])
    z_score = difference / math.sqrt(max(variance, np.finfo(float).eps))
    p_value = float(2.0 * stats.norm.sf(abs(z_score)))
    return DelongResult(
        auc_reference=float(aucs[0]),
        auc_candidate=float(aucs[1]),
        difference=difference,
        variance=variance,
        z_score=z_score,
        p_value=p_value,
    )


def exact_binomial_probability(successes: int, trials: int, probability: float) -> float:
    coefficient = math.comb(trials, successes)
    return coefficient * probability**successes * (1.0 - probability) ** (trials - successes)


def mcnemar_mid_p(reference_correct: IntArray, candidate_correct: IntArray) -> HypothesisTest:
    if reference_correct.shape != candidate_correct.shape:
        raise ValueError("McNemar inputs must have equal shapes")
    reference_only = int(np.sum((reference_correct == 1) & (candidate_correct == 0)))
    candidate_only = int(np.sum((reference_correct == 0) & (candidate_correct == 1)))
    discordant = reference_only + candidate_only
    if discordant == 0:
        return HypothesisTest(statistic=0.0, p_value=1.0, method="McNemar mid-p")
    smaller = min(reference_only, candidate_only)
    tail = sum(exact_binomial_probability(value, discordant, 0.5) for value in range(smaller + 1))
    observed = exact_binomial_probability(smaller, discordant, 0.5)
    p_value = min(1.0, 2.0 * tail - observed)
    statistic = (abs(reference_only - candidate_only) - 1.0) ** 2 / discordant
    return HypothesisTest(statistic=float(statistic), p_value=float(p_value), method="McNemar mid-p")


def holm_adjust(p_values: Sequence[float]) -> FloatArray:
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    count = values.size
    for rank, index in enumerate(order):
        candidate = (count - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def benjamini_hochberg_adjust(p_values: Sequence[float]) -> FloatArray:
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)[::-1]
    adjusted = np.empty_like(values)
    running = 1.0
    count = values.size
    for reverse_rank, index in enumerate(order):
        rank = count - reverse_rank
        candidate = values[index] * count / rank
        running = min(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def benjamini_hochberg_rejections(p_values: Sequence[float], q: float = 0.1) -> NDArray[np.bool_]:
    return benjamini_hochberg_adjust(p_values) <= q


def cochran_q_test(effects: FloatArray, variances: FloatArray) -> HeterogeneityResult:
    if effects.shape != variances.shape:
        raise ValueError("Effects and variances must have equal shapes")
    if effects.size < 2:
        raise ValueError("Heterogeneity requires at least two cohorts")
    if np.any(variances <= 0.0):
        raise ValueError("Variances must be positive")
    fixed_weights = 1.0 / variances
    fixed_effect = float(np.sum(fixed_weights * effects) / np.sum(fixed_weights))
    q_value = float(np.sum(fixed_weights * (effects - fixed_effect) ** 2))
    degrees = effects.size - 1
    p_value = float(stats.chi2.sf(q_value, degrees))
    i_squared = max(0.0, (q_value - degrees) / q_value) * 100.0 if q_value > 0.0 else 0.0
    correction = np.sum(fixed_weights) - np.sum(fixed_weights**2) / np.sum(fixed_weights)
    tau_squared = max(0.0, (q_value - degrees) / correction) if correction > 0.0 else 0.0
    random_weights = 1.0 / (variances + tau_squared)
    pooled = float(np.sum(random_weights * effects) / np.sum(random_weights))
    standard_error = math.sqrt(1.0 / np.sum(random_weights))
    return HeterogeneityResult(
        cochran_q=q_value,
        degrees_of_freedom=degrees,
        p_value=p_value,
        i_squared=i_squared,
        tau_squared=float(tau_squared),
        pooled_effect=pooled,
        pooled_standard_error=standard_error,
    )


def fisher_z_correlation(values: FloatArray) -> FloatArray:
    clipped = np.clip(values, -1.0 + 1e-12, 1.0 - 1e-12)
    return np.arctanh(clipped)


def inverse_fisher_z(values: FloatArray) -> FloatArray:
    return np.tanh(values)


def random_effects_correlation(correlations: FloatArray, sample_sizes: IntArray) -> HeterogeneityResult:
    transformed = fisher_z_correlation(correlations)
    variances = 1.0 / np.maximum(sample_sizes - 3, 1)
    result = cochran_q_test(transformed, variances)
    pooled_correlation = float(inverse_fisher_z(np.asarray([result.pooled_effect]))[0])
    return HeterogeneityResult(
        cochran_q=result.cochran_q,
        degrees_of_freedom=result.degrees_of_freedom,
        p_value=result.p_value,
        i_squared=result.i_squared,
        tau_squared=result.tau_squared,
        pooled_effect=pooled_correlation,
        pooled_standard_error=result.pooled_standard_error,
    )


def paired_bootstrap_difference(
    reference: FloatArray,
    candidate: FloatArray,
    labels: IntArray,
    geography: IntArray,
    statistic: Callable[[FloatArray, IntArray], float],
    resamples: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval:
    if not (reference.shape == candidate.shape == labels.shape == geography.shape):
        raise ValueError("Paired bootstrap inputs must have equal shapes")
    estimate = statistic(candidate, labels) - statistic(reference, labels)
    strata = combined_strata(labels, geography)
    rng = np.random.default_rng(seed)
    distribution = np.empty(resamples, dtype=np.float64)
    for index in range(resamples):
        selection = stratified_resample_indices(strata, rng)
        distribution[index] = statistic(candidate[selection], labels[selection]) - statistic(
            reference[selection], labels[selection]
        )
    lower, upper = np.quantile(distribution, [0.025, 0.975])
    return ConfidenceInterval(
        estimate=float(estimate),
        lower=float(lower),
        upper=float(upper),
        confidence=0.95,
        resamples=resamples,
    )


def permutation_test(
    reference: FloatArray,
    candidate: FloatArray,
    statistic: Callable[[FloatArray], float],
    permutations: int = 10000,
    seed: int = 42,
) -> HypothesisTest:
    if reference.shape != candidate.shape:
        raise ValueError("Permutation inputs must have equal shapes")
    differences = candidate - reference
    observed = statistic(differences)
    rng = np.random.default_rng(seed)
    extreme = 0
    for _ in range(permutations):
        signs = rng.choice(np.array([-1.0, 1.0]), size=differences.size)
        permuted = statistic(differences * signs)
        extreme += int(abs(permuted) >= abs(observed))
    p_value = (extreme + 1.0) / (permutations + 1.0)
    return HypothesisTest(statistic=float(observed), p_value=float(p_value), method="paired permutation")
