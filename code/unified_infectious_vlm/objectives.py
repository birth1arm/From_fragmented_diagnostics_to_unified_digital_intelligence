from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GroupCalibration:
    group_id: int
    count: int
    soft_ece: Tensor
    brier: Tensor


@dataclass(frozen=True)
class ObjectiveTerms:
    total: Tensor
    cross_entropy: Tensor
    ece_variance: Tensor
    brier_variance: Tensor
    decision: Tensor
    screen_net_benefit: Tensor
    confirm_net_benefit: Tensor
    ordering: Tensor


def normalized_gaussian_membership(probabilities: Tensor, centers: Tensor, bandwidth: float) -> Tensor:
    if bandwidth <= 0.0:
        raise ValueError("Bandwidth must be positive")
    distances = probabilities.unsqueeze(-1) - centers
    unnormalized = torch.exp(-distances.square() / (2.0 * bandwidth * bandwidth))
    return unnormalized / unnormalized.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def soft_expected_calibration_error(
    probabilities: Tensor,
    targets: Tensor,
    bins: int = 10,
    bandwidth: float = 0.05,
) -> Tensor:
    if probabilities.numel() == 0:
        return probabilities.new_zeros(())
    centers = torch.linspace(0.05, 0.95, bins, device=probabilities.device, dtype=probabilities.dtype)
    membership = normalized_gaussian_membership(probabilities, centers, bandwidth)
    mass = membership.sum(dim=0).clamp_min(1e-12)
    confidence = (membership * probabilities.unsqueeze(-1)).sum(dim=0) / mass
    accuracy = (membership * targets.to(probabilities.dtype).unsqueeze(-1)).sum(dim=0) / mass
    fractions = mass / mass.sum()
    return (fractions * (confidence - accuracy).abs()).sum()


def binary_brier_score(probabilities: Tensor, targets: Tensor) -> Tensor:
    return (probabilities - targets.to(probabilities.dtype)).square().mean()


def group_calibration_statistics(
    probabilities: Tensor,
    targets: Tensor,
    group_ids: Tensor,
    bins: int,
    bandwidth: float,
) -> tuple[GroupCalibration, ...]:
    records = []
    for group_id in torch.unique(group_ids, sorted=True).tolist():
        selected = group_ids == int(group_id)
        group_probabilities = probabilities[selected]
        group_targets = targets[selected]
        records.append(
            GroupCalibration(
                group_id=int(group_id),
                count=int(selected.sum().item()),
                soft_ece=soft_expected_calibration_error(group_probabilities, group_targets, bins, bandwidth),
                brier=binary_brier_score(group_probabilities, group_targets),
            )
        )
    return tuple(records)


def population_variance(values: Iterable[Tensor], reference: Tensor) -> Tensor:
    packed = tuple(values)
    if len(packed) < 2:
        return reference.new_zeros(())
    return torch.stack(packed).var(unbiased=False)


def differentiable_rate(probabilities: Tensor, targets: Tensor, threshold: Tensor, positive: bool) -> Tensor:
    temperature = 0.02
    predictions = torch.sigmoid((probabilities - threshold) / temperature)
    selector = targets.bool() if positive else ~targets.bool()
    selected = predictions[selector]
    if selected.numel() == 0:
        return probabilities.new_zeros(())
    if positive:
        return selected.mean()
    return selected.mean()


def vickers_net_benefit(probabilities: Tensor, targets: Tensor, threshold: Tensor, prior: Tensor) -> Tensor:
    true_positive_rate = differentiable_rate(probabilities, targets, threshold, positive=True)
    false_positive_rate = differentiable_rate(probabilities, targets, threshold, positive=False)
    odds = prior / (1.0 - prior).clamp_min(1e-6)
    return true_positive_rate - false_positive_rate * odds


def integrated_net_benefit(
    probabilities: Tensor,
    targets: Tensor,
    threshold: Tensor,
    prior_low: float,
    prior_high: float,
    points: int = 16,
) -> Tensor:
    priors = torch.linspace(
        prior_low, prior_high, points, device=probabilities.device, dtype=probabilities.dtype
    )
    values = [vickers_net_benefit(probabilities, targets, threshold, prior) for prior in priors]
    return torch.stack(values).mean()


class EquityAwareCalibrationLoss(nn.Module):
    def __init__(
        self,
        bins: int = 10,
        bandwidth: float = 0.05,
        calibration_weight: float = 0.1,
        brier_weight: float = 0.05,
    ) -> None:
        super().__init__()
        self.bins = bins
        self.bandwidth = bandwidth
        self.calibration_weight = calibration_weight
        self.brier_weight = brier_weight

    def forward(
        self,
        logits: Tensor,
        targets: Tensor,
        group_ids: Tensor,
        weight_scale: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        cross_entropy = F.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype))
        probabilities = torch.sigmoid(logits)
        statistics = group_calibration_statistics(
            probabilities,
            targets,
            group_ids,
            bins=self.bins,
            bandwidth=self.bandwidth,
        )
        ece_variance = population_variance((item.soft_ece for item in statistics), probabilities)
        brier_variance = population_variance((item.brier for item in statistics), probabilities)
        value = cross_entropy + weight_scale * (
            self.calibration_weight * ece_variance + self.brier_weight * brier_variance
        )
        return value, cross_entropy, ece_variance, brier_variance


class DualThresholdLoss(nn.Module):
    def __init__(
        self,
        ordering_weight: float = 1.0,
        screen_band: tuple[float, float] = (0.05, 0.10),
        confirm_band: tuple[float, float] = (0.20, 0.30),
    ) -> None:
        super().__init__()
        self.ordering_weight = ordering_weight
        self.screen_band = screen_band
        self.confirm_band = confirm_band

    def forward(
        self,
        probabilities: Tensor,
        targets: Tensor,
        screen_threshold: Tensor,
        confirm_threshold: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        screen = integrated_net_benefit(
            probabilities,
            targets,
            screen_threshold,
            self.screen_band[0],
            self.screen_band[1],
        )
        confirm = integrated_net_benefit(
            probabilities,
            targets,
            confirm_threshold,
            self.confirm_band[0],
            self.confirm_band[1],
        )
        ordering = F.relu(screen_threshold - confirm_threshold).square().mean()
        value = -screen - confirm + self.ordering_weight * ordering
        return value, screen, confirm, ordering


class UnifiedObjective(nn.Module):
    def __init__(
        self,
        bins: int = 10,
        bandwidth: float = 0.05,
        calibration_weight: float = 0.1,
        brier_weight: float = 0.05,
        net_benefit_weight: float = 0.2,
        ordering_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.calibration = EquityAwareCalibrationLoss(
            bins=bins,
            bandwidth=bandwidth,
            calibration_weight=calibration_weight,
            brier_weight=brier_weight,
        )
        self.decisions = DualThresholdLoss(ordering_weight=ordering_weight)
        self.net_benefit_weight = net_benefit_weight

    def forward(
        self,
        logits: Tensor,
        targets: Tensor,
        group_ids: Tensor,
        screen_threshold: Tensor,
        confirm_threshold: Tensor,
        calibration_scale: float = 1.0,
    ) -> ObjectiveTerms:
        calibration, cross_entropy, ece_variance, brier_variance = self.calibration(
            logits,
            targets,
            group_ids,
            weight_scale=calibration_scale,
        )
        probabilities = torch.sigmoid(logits)
        decision, screen, confirm, ordering = self.decisions(
            probabilities,
            targets,
            screen_threshold,
            confirm_threshold,
        )
        total = calibration + self.net_benefit_weight * decision
        return ObjectiveTerms(
            total=total,
            cross_entropy=cross_entropy,
            ece_variance=ece_variance,
            brier_variance=brier_variance,
            decision=decision,
            screen_net_benefit=screen,
            confirm_net_benefit=confirm,
            ordering=ordering,
        )
