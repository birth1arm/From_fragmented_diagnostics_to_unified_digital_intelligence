from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class TransportResult:
    distance: Tensor
    plan: Tensor
    iterations: int
    residual: float


def pairwise_squared_distance(left: Tensor, right: Tensor) -> Tensor:
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("Inputs must be matrices")
    if left.shape[1] != right.shape[1]:
        raise ValueError("Feature dimensions must agree")
    left_norm = left.square().sum(dim=1, keepdim=True)
    right_norm = right.square().sum(dim=1).unsqueeze(0)
    return (left_norm + right_norm - 2.0 * left @ right.transpose(0, 1)).clamp_min(0.0)


def uniform_weights(count: int, reference: Tensor) -> Tensor:
    if count < 1:
        raise ValueError("Count must be positive")
    return torch.full((count,), 1.0 / count, dtype=reference.dtype, device=reference.device)


def sinkhorn_distance(
    left: Tensor,
    right: Tensor,
    epsilon: float = 0.05,
    tolerance: float = 1e-5,
    max_iterations: int = 200,
) -> TransportResult:
    if epsilon <= 0.0:
        raise ValueError("Epsilon must be positive")
    cost = pairwise_squared_distance(left, right).sqrt()
    source = uniform_weights(left.shape[0], left)
    target = uniform_weights(right.shape[0], right)
    kernel = torch.exp(-cost / epsilon).clamp_min(torch.finfo(left.dtype).tiny)
    u = torch.ones_like(source)
    v = torch.ones_like(target)
    residual = float("inf")
    completed = 0
    for index in range(max_iterations):
        previous = u
        u = source / (kernel @ v).clamp_min(torch.finfo(left.dtype).eps)
        v = target / (kernel.transpose(0, 1) @ u).clamp_min(torch.finfo(left.dtype).eps)
        residual_tensor = (u - previous).abs().sum() / previous.abs().sum().clamp_min(1e-12)
        residual = float(residual_tensor.detach().cpu())
        completed = index + 1
        if residual <= tolerance:
            break
    plan = u[:, None] * kernel * v[None, :]
    distance = (plan * cost).sum()
    return TransportResult(distance=distance, plan=plan, iterations=completed, residual=residual)


class OrthogonalTokenProjector(nn.Module):
    def __init__(self, input_width: int = 1024, output_width: int = 256) -> None:
        super().__init__()
        if output_width > input_width:
            raise ValueError("Output width cannot exceed input width")
        basis = torch.empty(input_width, output_width)
        nn.init.orthogonal_(basis)
        self.basis = nn.Parameter(basis)

    def orthogonalized_basis(self) -> Tensor:
        basis, _ = torch.linalg.qr(self.basis, mode="reduced")
        return basis

    def forward(self, tokens: Tensor) -> Tensor:
        return tokens @ self.orthogonalized_basis()

    def reconstruction(self, tokens: Tensor) -> Tensor:
        basis = self.orthogonalized_basis()
        return tokens @ basis @ basis.transpose(0, 1)

    def reconstruction_loss(self, tokens: Tensor) -> Tensor:
        reconstructed = self.reconstruction(tokens)
        return torch.nn.functional.mse_loss(reconstructed, tokens)

    def explained_variance(self, tokens: Tensor) -> Tensor:
        centered = tokens - tokens.mean(dim=-2, keepdim=True)
        reconstructed = self.reconstruction(centered)
        total = centered.square().sum().clamp_min(1e-12)
        residual = (centered - reconstructed).square().sum()
        return 1.0 - residual / total


class EmpiricalTokenBank(nn.Module):
    def __init__(self, source_count: int, token_count: int, feature_width: int) -> None:
        super().__init__()
        self.source_count = source_count
        self.token_count = token_count
        self.feature_width = feature_width
        self.register_buffer("tokens", torch.zeros(source_count, token_count, feature_width))
        self.register_buffer("counts", torch.zeros(source_count, dtype=torch.long))

    @torch.no_grad()
    def update(self, source_ids: Tensor, projected_tokens: Tensor) -> None:
        if projected_tokens.ndim != 3:
            raise ValueError("Projected tokens must have batch, token, feature dimensions")
        for source in source_ids.unique().tolist():
            index = int(source)
            selected = projected_tokens[source_ids == index]
            if selected.numel() == 0:
                continue
            new_mean = selected.mean(dim=0)
            count = int(self.counts[index].item())
            weight = float(count) / float(count + selected.shape[0])
            self.tokens[index].mul_(weight).add_(new_mean, alpha=1.0 - weight)
            self.counts[index].add_(selected.shape[0])

    def ready(self) -> bool:
        return bool(torch.all(self.counts > 0).item())

    def distances(
        self,
        sample_tokens: Tensor,
        epsilon: float,
        tolerance: float,
        max_iterations: int,
    ) -> Tensor:
        values = []
        for source in range(self.source_count):
            result = sinkhorn_distance(
                sample_tokens,
                self.tokens[source],
                epsilon=epsilon,
                tolerance=tolerance,
                max_iterations=max_iterations,
            )
            values.append(result.distance)
        return torch.stack(values)


class SiteAnchoredVisualTokens(nn.Module):
    def __init__(
        self,
        source_count: int = 12,
        feature_width: int = 1024,
        projected_width: int = 256,
        token_count: int = 32,
        temperature: float = 0.5,
        epsilon: float = 0.05,
        tolerance: float = 1e-5,
        max_iterations: int = 200,
    ) -> None:
        super().__init__()
        self.source_count = source_count
        self.temperature = temperature
        self.epsilon = epsilon
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.anchors = nn.Parameter(torch.empty(source_count, feature_width))
        nn.init.normal_(self.anchors, mean=0.0, std=0.02)
        self.projector = OrthogonalTokenProjector(feature_width, projected_width)
        self.bank = EmpiricalTokenBank(source_count, token_count, projected_width)

    def training_prefix(self, source_ids: Tensor) -> Tensor:
        return self.anchors[source_ids].unsqueeze(1)

    def routing_weights(self, visual_tokens: Tensor) -> Tensor:
        projected = self.projector(visual_tokens)
        rows = []
        for sample in projected:
            distances = self.bank.distances(
                sample,
                epsilon=self.epsilon,
                tolerance=self.tolerance,
                max_iterations=self.max_iterations,
            )
            rows.append(torch.softmax(-distances / self.temperature, dim=0))
        return torch.stack(rows)

    def routed_prefix(self, visual_tokens: Tensor) -> tuple[Tensor, Tensor]:
        weights = self.routing_weights(visual_tokens)
        prefix = weights @ self.anchors
        return prefix.unsqueeze(1), weights

    def forward(self, visual_tokens: Tensor, source_ids: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.training and source_ids is not None:
            prefix = self.training_prefix(source_ids)
            weights = torch.nn.functional.one_hot(source_ids, self.source_count).to(visual_tokens.dtype)
        else:
            prefix, weights = self.routed_prefix(visual_tokens)
        return torch.cat((prefix, visual_tokens), dim=1), weights
