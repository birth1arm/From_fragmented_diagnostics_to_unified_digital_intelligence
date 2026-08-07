from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor, nn

from .configuration import ExperimentConfig
from .transport import SiteAnchoredVisualTokens


class TokenEncoder(Protocol):
    def __call__(self, images: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class ModelOutput:
    logits: Tensor
    screen_threshold: Tensor
    confirm_threshold: Tensor
    routing_weights: Tensor
    visual_tokens: Tensor
    projected_tokens: Tensor


class PatchVisualEncoder(nn.Module):
    def __init__(self, image_size: int, patch_size: int, width: int, token_count: int) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.width = width
        self.token_count = token_count
        self.stem = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        self.normalization = nn.LayerNorm(width)
        self.pool_queries = nn.Parameter(torch.empty(token_count, width))
        self.pool_attention = nn.MultiheadAttention(width, num_heads=16, batch_first=True)
        nn.init.normal_(self.pool_queries, std=0.02)

    def forward(self, images: Tensor) -> Tensor:
        features = self.stem(images)
        features = features.flatten(2).transpose(1, 2)
        features = self.normalization(features)
        queries = self.pool_queries.unsqueeze(0).expand(images.shape[0], -1, -1)
        pooled, _ = self.pool_attention(queries, features, features, need_weights=False)
        return pooled


class MedicalProjection(nn.Module):
    def __init__(self, input_width: int, output_width: int) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_width)
        self.gate = nn.Linear(input_width, output_width)
        self.value = nn.Linear(input_width, output_width)
        self.output = nn.Sequential(
            nn.GELU(),
            nn.Linear(output_width, output_width),
            nn.LayerNorm(output_width),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        normalized = self.input_norm(tokens)
        projected = torch.sigmoid(self.gate(normalized)) * self.value(normalized)
        return self.output(projected)


class PrefixReasoner(nn.Module):
    def __init__(self, width: int, layers: int = 6, heads: int = 16) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(width)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.final_norm(self.layers(tokens))


class DiseaseHead(nn.Module):
    def __init__(self, width: int, classes: int) -> None:
        super().__init__()
        self.attention = nn.Linear(width, 1)
        self.classifier = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(width // 2, classes),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        weights = torch.softmax(self.attention(tokens).squeeze(-1), dim=-1)
        pooled = torch.einsum("bt,btd->bd", weights, tokens)
        return self.classifier(pooled)


class DualThresholdDecisionHead(nn.Module):
    def __init__(self, site_width: int, hidden_width: int = 512) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(site_width),
            nn.Linear(site_width, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, hidden_width),
            nn.GELU(),
            nn.Linear(hidden_width, 2),
        )

    def forward(self, site_embedding: Tensor) -> tuple[Tensor, Tensor]:
        raw = torch.sigmoid(self.network(site_embedding))
        return raw[:, 0], raw[:, 1]


class UnifiedInfectiousModel(nn.Module):
    def __init__(self, config: ExperimentConfig, visual_encoder: nn.Module | None = None) -> None:
        super().__init__()
        backbone = config.backbone
        anchors = config.anchors
        self.visual_encoder = visual_encoder or PatchVisualEncoder(
            image_size=backbone.image_size,
            patch_size=backbone.patch_size,
            width=backbone.visual_width,
            token_count=backbone.visual_tokens,
        )
        self.site_tokens = SiteAnchoredVisualTokens(
            source_count=anchors.count,
            feature_width=anchors.width,
            projected_width=anchors.projected_width,
            token_count=backbone.visual_tokens,
            temperature=anchors.temperature,
            epsilon=anchors.sinkhorn_epsilon,
            tolerance=anchors.sinkhorn_tolerance,
            max_iterations=anchors.sinkhorn_iterations,
        )
        self.projection = MedicalProjection(backbone.visual_width, backbone.projected_width)
        self.reasoner = PrefixReasoner(backbone.projected_width)
        self.disease_head = DiseaseHead(backbone.projected_width, backbone.disease_classes)
        self.decision_head = DualThresholdDecisionHead(backbone.visual_width)

    def set_visual_frozen(self, frozen: bool) -> None:
        for parameter in self.visual_encoder.parameters():
            parameter.requires_grad_(not frozen)

    def set_anchors_frozen(self, frozen: bool) -> None:
        self.site_tokens.anchors.requires_grad_(not frozen)

    def forward(self, images: Tensor, source_ids: Tensor | None = None) -> ModelOutput:
        visual_tokens = self.visual_encoder(images)
        augmented, routing_weights = self.site_tokens(visual_tokens, source_ids)
        projected = self.projection(augmented)
        reasoned = self.reasoner(projected)
        multiclass_logits = self.disease_head(reasoned)
        logits = torch.logsumexp(multiclass_logits, dim=-1) - multiclass_logits[:, 0]
        site_embedding = augmented[:, 0]
        screen, confirm = self.decision_head(site_embedding)
        return ModelOutput(
            logits=logits,
            screen_threshold=screen,
            confirm_threshold=confirm,
            routing_weights=routing_weights,
            visual_tokens=visual_tokens,
            projected_tokens=projected,
        )
