from __future__ import annotations

import contextlib
import json
import logging
import os
import random
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR

from .architecture import ModelOutput, UnifiedInfectiousModel
from .configuration import ExperimentConfig
from .data import ImageBatch
from .objectives import ObjectiveTerms, UnifiedObjective

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepReport:
    step: int
    epoch: int
    phase: str
    loss: float
    cross_entropy: float
    ece_variance: float
    brier_variance: float
    decision_loss: float
    screen_net_benefit: float
    confirm_net_benefit: float
    ordering_loss: float
    learning_rates: tuple[float, ...]
    gradient_norm: float
    duration_seconds: float


@dataclass(frozen=True)
class EpochReport:
    epoch: int
    phase: str
    steps: int
    mean_loss: float
    mean_cross_entropy: float
    mean_ece_variance: float
    mean_brier_variance: float
    mean_decision_loss: float
    duration_seconds: float


@dataclass
class TrainingState:
    epoch: int = 0
    global_step: int = 0
    optimizer_step: int = 0
    best_validation_loss: float = float("inf")
    phase: str = "warmup"


@dataclass(frozen=True)
class CheckpointMetadata:
    epoch: int
    global_step: int
    optimizer_step: int
    best_validation_loss: float
    phase: str
    seed: int
    created_at: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def distributed_available() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def rank() -> int:
    return torch.distributed.get_rank() if distributed_available() else 0


def world_size() -> int:
    return torch.distributed.get_world_size() if distributed_available() else 1


def is_primary() -> bool:
    return rank() == 0


def barrier() -> None:
    if distributed_available():
        torch.distributed.barrier()


def reduce_mean(value: Tensor) -> Tensor:
    if not distributed_available():
        return value
    result = value.detach().clone()
    torch.distributed.all_reduce(result, op=torch.distributed.ReduceOp.SUM)
    return result / world_size()


def initialize_distributed(backend: str = "nccl") -> None:
    if distributed_available():
        return
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    if not all(name in os.environ for name in required):
        return
    torch.distributed.init_process_group(backend=backend, init_method="env://")
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def shutdown_distributed() -> None:
    if distributed_available():
        torch.distributed.destroy_process_group()


def cosine_warmup_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    if total_steps <= warmup_steps:
        raise ValueError("Total steps must exceed warmup steps")
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0)))


def build_optimizer(model: UnifiedInfectiousModel, config: ExperimentConfig) -> Optimizer:
    training = config.training
    named_groups = (
        (model.visual_encoder.parameters(), training.backbone_lr, "visual"),
        (model.reasoner.parameters(), training.decoder_lr, "decoder"),
        (model.site_tokens.parameters(), training.anchor_lr, "anchors"),
        (model.projection.parameters(), training.projection_lr, "projection"),
        (model.disease_head.parameters(), training.decoder_lr, "disease_head"),
        (model.decision_head.parameters(), training.decoder_lr, "decision_head"),
    )
    groups = []
    seen: set[int] = set()
    for parameters, learning_rate, name in named_groups:
        selected = []
        for parameter in parameters:
            identifier = id(parameter)
            if parameter.requires_grad and identifier not in seen:
                selected.append(parameter)
                seen.add(identifier)
        if selected:
            groups.append(
                {
                    "params": selected,
                    "lr": learning_rate,
                    "initial_lr": learning_rate,
                    "weight_decay": training.weight_decay,
                    "name": name,
                }
            )
    return AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


def build_scheduler(optimizer: Optimizer, warmup_steps: int, total_steps: int) -> LambdaLR:
    return LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_warmup_factor(step, warmup_steps, total_steps),
    )


def calibration_scale(step: int, warmup_steps: int) -> float:
    return min(1.0, float(step + 1) / float(max(1, warmup_steps)))


def move_batch(batch: ImageBatch, device: torch.device) -> ImageBatch:
    return ImageBatch(
        images=batch.images.to(device, non_blocking=True),
        labels=batch.labels.to(device, non_blocking=True),
        source_ids=batch.source_ids.to(device, non_blocking=True),
        geography_ids=batch.geography_ids.to(device, non_blocking=True),
        disease_ids=batch.disease_ids.to(device, non_blocking=True),
        sex_ids=batch.sex_ids.to(device, non_blocking=True),
        age_ids=batch.age_ids.to(device, non_blocking=True),
        severity_ids=batch.severity_ids.to(device, non_blocking=True),
        paths=batch.paths,
    )


def autocast_context(device: torch.device, precision: str) -> contextlib.AbstractContextManager[Any]:
    if device.type != "cuda":
        return contextlib.nullcontext()
    if precision == "bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "fp16":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def select_group_ids(batch: ImageBatch, step: int) -> Tensor:
    groups = (
        batch.geography_ids,
        batch.disease_ids,
        batch.sex_ids,
        batch.age_ids,
        batch.severity_ids,
    )
    return groups[step % len(groups)]


def configure_phase(model: UnifiedInfectiousModel, epoch: int, warmup_epochs: int) -> str:
    if epoch < warmup_epochs:
        model.set_visual_frozen(True)
        model.set_anchors_frozen(False)
        return "warmup"
    model.set_visual_frozen(False)
    model.set_anchors_frozen(True)
    return "joint"


def gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    norms = []
    for parameter in parameters:
        if parameter.grad is not None:
            norms.append(parameter.grad.detach().norm(2))
    if not norms:
        return 0.0
    return float(torch.stack(norms).norm(2).cpu())


def atomic_torch_save(payload: Mapping[str, Any], destination: str | Path) -> None:
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=target.name, suffix=".tmp", dir=target.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(dict(payload), temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


class CheckpointManager:
    def __init__(self, directory: str | Path, keep_last: int = 3) -> None:
        self.directory = Path(directory)
        self.keep_last = keep_last
        self.directory.mkdir(parents=True, exist_ok=True)

    def checkpoint_path(self, state: TrainingState) -> Path:
        return self.directory / f"epoch_{state.epoch:03d}_step_{state.global_step:09d}.pt"

    def save(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LambdaLR,
        state: TrainingState,
        config: ExperimentConfig,
    ) -> Path:
        metadata = CheckpointMetadata(
            epoch=state.epoch,
            global_step=state.global_step,
            optimizer_step=state.optimizer_step,
            best_validation_loss=state.best_validation_loss,
            phase=state.phase,
            seed=config.training.seed,
            created_at=time.time(),
        )
        path = self.checkpoint_path(state)
        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "metadata": asdict(metadata),
            "config": config.to_mapping(),
            "rng": capture_rng_state(),
        }
        if is_primary():
            atomic_torch_save(payload, path)
            self._prune()
        barrier()
        return path

    def _prune(self) -> None:
        paths = sorted(self.directory.glob("epoch_*_step_*.pt"), key=lambda path: path.stat().st_mtime)
        for path in paths[: max(0, len(paths) - self.keep_last)]:
            path.unlink()

    def latest(self) -> Path | None:
        paths = sorted(self.directory.glob("epoch_*_step_*.pt"), key=lambda path: path.stat().st_mtime)
        return paths[-1] if paths else None

    def restore(
        self,
        path: str | Path,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LambdaLR,
    ) -> TrainingState:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        restore_rng_state(payload["rng"])
        metadata = payload["metadata"]
        return TrainingState(
            epoch=int(metadata["epoch"]),
            global_step=int(metadata["global_step"]),
            optimizer_step=int(metadata["optimizer_step"]),
            best_validation_loss=float(metadata["best_validation_loss"]),
            phase=str(metadata["phase"]),
        )


class JsonlReporter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, report: StepReport | EpochReport) -> None:
        if not is_primary():
            return
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(report), sort_keys=True) + "\n")


class Trainer:
    def __init__(
        self,
        model: UnifiedInfectiousModel,
        objective: UnifiedObjective,
        optimizer: Optimizer,
        scheduler: LambdaLR,
        config: ExperimentConfig,
        device: torch.device,
        checkpoint_manager: CheckpointManager,
        reporter: JsonlReporter,
    ) -> None:
        self.model = model
        self.objective = objective
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.device = device
        self.checkpoint_manager = checkpoint_manager
        self.reporter = reporter
        self.state = TrainingState()

    def _forward(self, batch: ImageBatch) -> tuple[ModelOutput, ObjectiveTerms]:
        output = self.model(batch.images, batch.source_ids)
        groups = select_group_ids(batch, self.state.global_step)
        scale = calibration_scale(
            self.state.global_step,
            self.config.calibration.calibration_warmup_steps,
        )
        terms = self.objective(
            logits=output.logits,
            targets=batch.labels,
            group_ids=groups,
            screen_threshold=output.screen_threshold,
            confirm_threshold=output.confirm_threshold,
            calibration_scale=scale,
        )
        return output, terms

    def train_step(self, batch: ImageBatch, accumulation_index: int) -> StepReport:
        started = time.perf_counter()
        batch = move_batch(batch, self.device)
        synchronize = accumulation_index + 1 == self.config.training.gradient_accumulation
        sync_context = contextlib.nullcontext()
        if isinstance(self.model, FullyShardedDataParallel) and not synchronize:
            sync_context = self.model.no_sync()
        with sync_context, autocast_context(self.device, self.config.training.precision):
            _, terms = self._forward(batch)
            scaled_loss = terms.total / self.config.training.gradient_accumulation
        scaled_loss.backward()
        norm = gradient_norm(self.model.parameters())
        if synchronize:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.gradient_clip)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.state.optimizer_step += 1
        self.state.global_step += 1
        report = StepReport(
            step=self.state.global_step,
            epoch=self.state.epoch,
            phase=self.state.phase,
            loss=float(reduce_mean(terms.total).detach().cpu()),
            cross_entropy=float(reduce_mean(terms.cross_entropy).detach().cpu()),
            ece_variance=float(reduce_mean(terms.ece_variance).detach().cpu()),
            brier_variance=float(reduce_mean(terms.brier_variance).detach().cpu()),
            decision_loss=float(reduce_mean(terms.decision).detach().cpu()),
            screen_net_benefit=float(reduce_mean(terms.screen_net_benefit).detach().cpu()),
            confirm_net_benefit=float(reduce_mean(terms.confirm_net_benefit).detach().cpu()),
            ordering_loss=float(reduce_mean(terms.ordering).detach().cpu()),
            learning_rates=tuple(float(group["lr"]) for group in self.optimizer.param_groups),
            gradient_norm=norm,
            duration_seconds=time.perf_counter() - started,
        )
        self.reporter.write(report)
        return report

    def train_epoch(self, batches: Iterable[ImageBatch]) -> EpochReport:
        started = time.perf_counter()
        self.model.train()
        self.state.phase = configure_phase(
            self.model,
            self.state.epoch,
            self.config.training.warmup_epochs,
        )
        reports = []
        self.optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(batches):
            accumulation_index = index % self.config.training.gradient_accumulation
            reports.append(self.train_step(batch, accumulation_index))
        if not reports:
            raise ValueError("Training loader produced no batches")
        report = EpochReport(
            epoch=self.state.epoch,
            phase=self.state.phase,
            steps=len(reports),
            mean_loss=float(np.mean([item.loss for item in reports])),
            mean_cross_entropy=float(np.mean([item.cross_entropy for item in reports])),
            mean_ece_variance=float(np.mean([item.ece_variance for item in reports])),
            mean_brier_variance=float(np.mean([item.brier_variance for item in reports])),
            mean_decision_loss=float(np.mean([item.decision_loss for item in reports])),
            duration_seconds=time.perf_counter() - started,
        )
        self.reporter.write(report)
        self.state.epoch += 1
        return report

    @torch.no_grad()
    def validation_loss(self, batches: Iterable[ImageBatch]) -> float:
        self.model.eval()
        values = []
        for batch in batches:
            batch = move_batch(batch, self.device)
            with autocast_context(self.device, self.config.training.precision):
                _, terms = self._forward(batch)
            values.append(float(reduce_mean(terms.total).cpu()))
        if not values:
            raise ValueError("Validation loader produced no batches")
        return float(np.mean(values))

    def fit(self, training_batches: Iterable[ImageBatch], validation_batches: Iterable[ImageBatch]) -> None:
        epochs = self.config.training.warmup_epochs + self.config.training.joint_epochs
        while self.state.epoch < epochs:
            report = self.train_epoch(training_batches)
            validation = self.validation_loss(validation_batches)
            self.state.best_validation_loss = min(self.state.best_validation_loss, validation)
            self.checkpoint_manager.save(
                self.model,
                self.optimizer,
                self.scheduler,
                self.state,
                self.config,
            )
            LOGGER.info(
                "epoch=%d phase=%s train_loss=%.6f validation_loss=%.6f",
                report.epoch,
                report.phase,
                report.mean_loss,
                validation,
            )
