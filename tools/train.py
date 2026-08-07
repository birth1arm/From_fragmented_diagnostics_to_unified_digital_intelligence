from __future__ import annotations

import argparse
import functools
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from unified_infectious_vlm.architecture import UnifiedInfectiousModel
from unified_infectious_vlm.configuration import load_config
from unified_infectious_vlm.data import (
    BalancedSourceBatchSampler,
    ChestRadiographDataset,
    ChestRadiographTransform,
    SubgroupEncoder,
    collate_radiographs,
    make_patient_splits,
    read_manifest,
    select_split,
)
from unified_infectious_vlm.objectives import UnifiedObjective
from unified_infectious_vlm.runtime import configure_logging, enable_training_backends, validate_runtime
from unified_infectious_vlm.training import (
    CheckpointManager,
    JsonlReporter,
    Trainer,
    build_optimizer,
    build_scheduler,
    initialize_distributed,
    set_seed,
    shutdown_distributed,
)

LOGGER = logging.getLogger("train")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="train")
    parser.add_argument("--config", default="configs/main.yaml")
    parser.add_argument("--run-directory", default="runs/main")
    parser.add_argument("--allow-runtime-mismatch", action="store_true")
    return parser.parse_args()


def loader(
    records: tuple[object, ...],
    image_root: str,
    image_size: int,
    batch_size: int,
    workers: int,
    training: bool,
    encoder: SubgroupEncoder,
    seed: int,
) -> DataLoader[object]:
    dataset = ChestRadiographDataset(
        records,
        image_root,
        ChestRadiographTransform(size=image_size, training=training),
    )
    collate = functools.partial(collate_radiographs, encoder=encoder)
    if training:
        sampler = BalancedSourceBatchSampler(records, batch_size=batch_size, seed=seed, drop_last=True)
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
            collate_fn=collate,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        collate_fn=collate,
    )


def main() -> None:
    args = arguments()
    configure_logging()
    initialize_distributed()
    enable_training_backends()
    config = load_config(args.config)
    issues = validate_runtime(config.training.world_size)
    if issues and not args.allow_runtime_mismatch:
        raise RuntimeError("; ".join(issues))
    for issue in issues:
        LOGGER.warning(issue)
    set_seed(config.training.seed)
    records = read_manifest(config.data.manifest)
    splits = make_patient_splits(records, seed=config.training.seed)
    training_records = select_split(records, splits, "train")
    validation_records = select_split(records, splits, "validation")
    encoder = SubgroupEncoder(records)
    training_loader = loader(
        training_records,
        config.data.image_root,
        config.backbone.image_size,
        config.training.micro_batch_size,
        config.data.workers,
        True,
        encoder,
        config.training.seed,
    )
    validation_loader = loader(
        validation_records,
        config.data.image_root,
        config.backbone.image_size,
        config.training.micro_batch_size,
        config.data.workers,
        False,
        encoder,
        config.training.seed,
    )
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    model = UnifiedInfectiousModel(config).to(device)
    objective = UnifiedObjective(
        bins=config.calibration.bins,
        bandwidth=config.calibration.bandwidth,
        calibration_weight=config.calibration.calibration_weight,
        brier_weight=config.calibration.brier_weight,
        net_benefit_weight=config.calibration.net_benefit_weight,
        ordering_weight=config.calibration.ordering_weight,
    ).to(device)
    optimizer = build_optimizer(model, config)
    total_epochs = config.training.warmup_epochs + config.training.joint_epochs
    optimizer_steps = total_epochs * len(training_loader) // config.training.gradient_accumulation
    scheduler = build_scheduler(optimizer, config.training.warmup_steps, optimizer_steps)
    run_directory = Path(args.run_directory)
    trainer = Trainer(
        model=model,
        objective=objective,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
        checkpoint_manager=CheckpointManager(run_directory / "states"),
        reporter=JsonlReporter(run_directory / "metrics.jsonl"),
    )
    trainer.fit(training_loader, validation_loader)
    shutdown_distributed()


if __name__ == "__main__":
    main()
