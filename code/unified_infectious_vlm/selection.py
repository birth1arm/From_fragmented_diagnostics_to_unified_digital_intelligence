from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SearchSpace:
    backbone_lr: tuple[float, float] = (1e-5, 3e-4)
    decoder_lr: tuple[float, float] = (1e-6, 1e-4)
    anchor_lr: tuple[float, float] = (1e-5, 1e-3)
    calibration_weight: tuple[float, float] = (0.0, 0.2)
    brier_weight: tuple[float, float] = (0.0, 0.2)
    net_benefit_weight: tuple[float, float] = (0.0, 0.5)
    ordering_weight: tuple[float, float] = (0.0, 5.0)
    temperature: tuple[float, float] = (0.1, 2.0)


@dataclass(frozen=True)
class TrialParameters:
    backbone_lr: float
    decoder_lr: float
    anchor_lr: float
    calibration_weight: float
    brier_weight: float
    net_benefit_weight: float
    ordering_weight: float
    temperature: float


@dataclass(frozen=True)
class TrialResult:
    number: int
    parameters: TrialParameters
    aggregate_auroc: float
    worst_group_ece: float
    maximum_calibration_intercept: float
    objective: float
    feasible: bool


@dataclass(frozen=True)
class SearchResult:
    trials: tuple[TrialResult, ...]
    best_trial: TrialResult


def log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    lower, upper = bounds
    if lower <= 0.0 or upper <= lower:
        raise ValueError("Log-uniform bounds must be positive and ordered")
    return float(np.exp(rng.uniform(np.log(lower), np.log(upper))))


def uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    lower, upper = bounds
    if upper < lower:
        raise ValueError("Uniform bounds must be ordered")
    return float(rng.uniform(lower, upper))


def random_parameters(rng: np.random.Generator, space: SearchSpace) -> TrialParameters:
    return TrialParameters(
        backbone_lr=log_uniform(rng, space.backbone_lr),
        decoder_lr=log_uniform(rng, space.decoder_lr),
        anchor_lr=log_uniform(rng, space.anchor_lr),
        calibration_weight=uniform(rng, space.calibration_weight),
        brier_weight=uniform(rng, space.brier_weight),
        net_benefit_weight=uniform(rng, space.net_benefit_weight),
        ordering_weight=uniform(rng, space.ordering_weight),
        temperature=log_uniform(rng, space.temperature),
    )


def gaussian_log_density(value: float, means: FloatArray, bandwidth: float) -> float:
    standardized = (value - means) / bandwidth
    log_components = -0.5 * standardized**2 - math.log(bandwidth) - 0.5 * math.log(2.0 * math.pi)
    maximum = float(log_components.max())
    return maximum + math.log(float(np.exp(log_components - maximum).mean()))


def split_trials(
    trials: Sequence[TrialResult], fraction: float = 0.2
) -> tuple[tuple[TrialResult, ...], tuple[TrialResult, ...]]:
    feasible = [trial for trial in trials if trial.feasible]
    infeasible = [trial for trial in trials if not trial.feasible]
    ordered = sorted(feasible, key=lambda trial: trial.objective, reverse=True)
    count = max(1, math.ceil(len(ordered) * fraction)) if ordered else 0
    good = tuple(ordered[:count])
    bad = tuple(ordered[count:] + infeasible)
    return good, bad


def parameter_vector(parameters: TrialParameters) -> FloatArray:
    return np.asarray(
        [
            np.log(parameters.backbone_lr),
            np.log(parameters.decoder_lr),
            np.log(parameters.anchor_lr),
            parameters.calibration_weight,
            parameters.brier_weight,
            parameters.net_benefit_weight,
            parameters.ordering_weight,
            np.log(parameters.temperature),
        ],
        dtype=np.float64,
    )


def vector_parameters(vector: FloatArray) -> TrialParameters:
    return TrialParameters(
        backbone_lr=float(np.exp(vector[0])),
        decoder_lr=float(np.exp(vector[1])),
        anchor_lr=float(np.exp(vector[2])),
        calibration_weight=float(vector[3]),
        brier_weight=float(vector[4]),
        net_benefit_weight=float(vector[5]),
        ordering_weight=float(vector[6]),
        temperature=float(np.exp(vector[7])),
    )


def bounds_vectors(space: SearchSpace) -> tuple[FloatArray, FloatArray]:
    lower = np.asarray(
        [
            np.log(space.backbone_lr[0]),
            np.log(space.decoder_lr[0]),
            np.log(space.anchor_lr[0]),
            space.calibration_weight[0],
            space.brier_weight[0],
            space.net_benefit_weight[0],
            space.ordering_weight[0],
            np.log(space.temperature[0]),
        ]
    )
    upper = np.asarray(
        [
            np.log(space.backbone_lr[1]),
            np.log(space.decoder_lr[1]),
            np.log(space.anchor_lr[1]),
            space.calibration_weight[1],
            space.brier_weight[1],
            space.net_benefit_weight[1],
            space.ordering_weight[1],
            np.log(space.temperature[1]),
        ]
    )
    return lower, upper


def tpe_candidate(
    trials: Sequence[TrialResult],
    space: SearchSpace,
    rng: np.random.Generator,
    candidates: int = 64,
) -> TrialParameters:
    good, bad = split_trials(trials)
    if len(good) < 2 or len(bad) < 2:
        return random_parameters(rng, space)
    good_vectors = np.stack([parameter_vector(trial.parameters) for trial in good])
    bad_vectors = np.stack([parameter_vector(trial.parameters) for trial in bad])
    lower, upper = bounds_vectors(space)
    bandwidth = np.maximum(good_vectors.std(axis=0), (upper - lower) / 100.0)
    best_score = -float("inf")
    best_vector = good_vectors[0]
    for _ in range(candidates):
        center = good_vectors[rng.integers(0, len(good_vectors))]
        vector = np.clip(rng.normal(center, bandwidth), lower, upper)
        good_density = sum(
            gaussian_log_density(vector[index], good_vectors[:, index], bandwidth[index])
            for index in range(vector.size)
        )
        bad_bandwidth = np.maximum(bad_vectors.std(axis=0), (upper - lower) / 100.0)
        bad_density = sum(
            gaussian_log_density(vector[index], bad_vectors[:, index], bad_bandwidth[index])
            for index in range(vector.size)
        )
        score = good_density - bad_density
        if score > best_score:
            best_score = score
            best_vector = vector
    return vector_parameters(best_vector)


def constrained_objective(
    aggregate_auroc: float,
    worst_group_ece: float,
    maximum_calibration_intercept: float,
) -> tuple[float, bool]:
    feasible = worst_group_ece < 0.05
    intercept_penalty = max(0.0, abs(maximum_calibration_intercept) - 0.10)
    ece_penalty = max(0.0, worst_group_ece - 0.05)
    objective = aggregate_auroc - 2.0 * intercept_penalty - 10.0 * ece_penalty
    return objective, feasible


def run_search(
    evaluate: Callable[[TrialParameters], tuple[float, float, float]],
    trials: int = 50,
    seed: int = 42,
    startup_trials: int = 10,
    space: SearchSpace | None = None,
) -> SearchResult:
    selected_space = space or SearchSpace()
    rng = np.random.default_rng(seed)
    results = []
    for number in range(trials):
        if number < startup_trials:
            parameters = random_parameters(rng, selected_space)
        else:
            parameters = tpe_candidate(results, selected_space, rng)
        aggregate_auroc, worst_group_ece, calibration_intercept = evaluate(parameters)
        objective, feasible = constrained_objective(
            aggregate_auroc,
            worst_group_ece,
            calibration_intercept,
        )
        results.append(
            TrialResult(
                number=number,
                parameters=parameters,
                aggregate_auroc=aggregate_auroc,
                worst_group_ece=worst_group_ece,
                maximum_calibration_intercept=calibration_intercept,
                objective=objective,
                feasible=feasible,
            )
        )
    feasible_results = [result for result in results if result.feasible]
    candidates = feasible_results or results
    best = max(candidates, key=lambda result: result.objective)
    return SearchResult(trials=tuple(results), best_trial=best)


def save_search(result: SearchResult, path: str | Path) -> None:
    Path(path).write_text(json.dumps(asdict(result), indent=2, sort_keys=True), encoding="utf-8")


def load_search(path: str | Path) -> SearchResult:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    trials = tuple(
        TrialResult(
            number=int(item["number"]),
            parameters=TrialParameters(**item["parameters"]),
            aggregate_auroc=float(item["aggregate_auroc"]),
            worst_group_ece=float(item["worst_group_ece"]),
            maximum_calibration_intercept=float(item["maximum_calibration_intercept"]),
            objective=float(item["objective"]),
            feasible=bool(item["feasible"]),
        )
        for item in payload["trials"]
    )
    best_number = int(payload["best_trial"]["number"])
    best = next(trial for trial in trials if trial.number == best_number)
    return SearchResult(trials=trials, best_trial=best)


def summarize_search(result: SearchResult) -> dict[str, float | int]:
    objectives = np.asarray([trial.objective for trial in result.trials])
    feasible = sum(trial.feasible for trial in result.trials)
    return {
        "trial_count": len(result.trials),
        "feasible_count": feasible,
        "best_trial": result.best_trial.number,
        "best_objective": result.best_trial.objective,
        "mean_objective": float(objectives.mean()),
        "objective_std": float(objectives.std(ddof=1)),
    }
