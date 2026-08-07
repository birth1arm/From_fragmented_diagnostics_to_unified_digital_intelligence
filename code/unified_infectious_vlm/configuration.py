from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class BackboneConfig:
    visual_model: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_large_patch14_336"
    decoder_model: str = "meta-llama/Llama-3.3-70B-Instruct"
    projection_checkpoint: str = "LLaVA-Next-Med"
    image_size: int = 384
    patch_size: int = 14
    visual_width: int = 1024
    projected_width: int = 4096
    visual_tokens: int = 32
    context_length: int = 8192
    qlora_rank: int = 128
    qlora_alpha: int = 256
    qlora_dropout: float = 0.05
    decoder_bits: int = 4
    disease_classes: int = 3


@dataclass(frozen=True)
class AnchorConfig:
    count: int = 12
    width: int = 1024
    projected_width: int = 256
    temperature: float = 0.5
    sinkhorn_epsilon: float = 0.05
    sinkhorn_tolerance: float = 1e-5
    sinkhorn_iterations: int = 200
    initialization_std: float = 0.02


@dataclass(frozen=True)
class CalibrationConfig:
    bins: int = 10
    bandwidth: float = 0.05
    calibration_weight: float = 0.1
    brier_weight: float = 0.05
    net_benefit_weight: float = 0.2
    ordering_weight: float = 1.0
    calibration_warmup_steps: int = 1000
    subgroup_count: int = 5


@dataclass(frozen=True)
class TrainingConfig:
    optimizer: str = "adamw"
    backbone_lr: float = 1e-4
    decoder_lr: float = 5e-5
    anchor_lr: float = 3e-4
    projection_lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1500
    warmup_epochs: int = 3
    joint_epochs: int = 7
    micro_batch_size: int = 4
    gradient_accumulation: int = 8
    world_size: int = 8
    precision: str = "bf16"
    gradient_clip: float = 1.0
    seed: int = 42
    seeds: tuple[int, ...] = (42, 43, 89, 137, 211, 313, 401, 503, 601, 743)
    fsdp: bool = True
    tensor_parallel: int = 8
    activation_checkpointing: bool = True
    flash_attention: bool = True

    @property
    def effective_batch_size(self) -> int:
        return self.micro_batch_size * self.gradient_accumulation


@dataclass(frozen=True)
class EvaluationConfig:
    bootstrap_resamples: int = 1000
    bootstrap_method: str = "BCa"
    fixed_specificity: float = 0.95
    decision_threshold_min: float = 0.05
    decision_threshold_max: float = 0.25
    decision_threshold_steps: int = 201
    familywise_alpha: float = 0.05
    subgroup_fdr: float = 0.1
    calibration_bins: int = 10


@dataclass(frozen=True)
class DataConfig:
    manifest: str = "data/manifest.csv"
    image_root: str = "data/images"
    patient_column: str = "patient_id"
    image_column: str = "image_path"
    label_column: str = "label"
    cohort_column: str = "cohort"
    geographic_column: str = "geography"
    disease_column: str = "disease"
    sex_column: str = "sex"
    age_column: str = "age_stratum"
    severity_column: str = "severity"
    workers: int = 16
    pin_memory: bool = True
    persistent_workers: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    anchors: AnchorConfig = field(default_factory=AnchorConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    data: DataConfig = field(default_factory=DataConfig)

    def to_mapping(self) -> dict[str, Any]:
        return asdict(self)


def _section(cls: type[Any], payload: Mapping[str, Any], name: str) -> Any:
    values = payload.get(name, {})
    if not isinstance(values, Mapping):
        raise TypeError(f"Configuration section {name} must be a mapping")
    fields = cls.__dataclass_fields__
    unknown = set(values).difference(fields)
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown fields in {name}: {names}")
    return cls(**dict(values))


def load_config(path: str | Path) -> ExperimentConfig:
    source = Path(path)
    payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    if payload is None:
        payload = {}
    if not isinstance(payload, Mapping):
        raise TypeError("Configuration root must be a mapping")
    return ExperimentConfig(
        backbone=_section(BackboneConfig, payload, "backbone"),
        anchors=_section(AnchorConfig, payload, "anchors"),
        calibration=_section(CalibrationConfig, payload, "calibration"),
        training=_section(TrainingConfig, payload, "training"),
        evaluation=_section(EvaluationConfig, payload, "evaluation"),
        data=_section(DataConfig, payload, "data"),
    )
