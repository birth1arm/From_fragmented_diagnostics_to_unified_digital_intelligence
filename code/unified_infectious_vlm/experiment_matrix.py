from __future__ import annotations

import itertools
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class ComponentSwitches:
    savt: bool = True
    ecl: bool = True
    dtdl: bool = True

    @property
    def name(self) -> str:
        active = []
        if self.savt:
            active.append("savt")
        if self.ecl:
            active.append("ecl")
        if self.dtdl:
            active.append("dtdl")
        return "_".join(active) if active else "backbone"


@dataclass(frozen=True)
class Hyperparameters:
    backbone_lr: float = 1e-4
    decoder_lr: float = 5e-5
    anchor_lr: float = 3e-4
    calibration_weight: float = 0.1
    brier_weight: float = 0.05
    net_benefit_weight: float = 0.2
    ordering_weight: float = 1.0
    anchor_temperature: float = 0.5
    qlora_rank: int = 128
    anchor_count: int = 12
    warmup_epochs: int = 3
    joint_epochs: int = 7
    micro_batch_size: int = 4
    gradient_accumulation: int = 8
    seed: int = 42


@dataclass(frozen=True)
class Experiment:
    name: str
    components: ComponentSwitches
    hyperparameters: Hyperparameters
    held_out_cohort: str | None = None
    baseline: str | None = None
    notes: str = ""


@dataclass(frozen=True)
class BaselineRecipe:
    name: str
    optimizer: str
    learning_rate: float
    effective_batch_size: int
    context_length: int | None
    image_size: int
    adaptation: str
    source: str


BASELINES = (
    BaselineRecipe(
        name="LLaVA-Med-1.5",
        optimizer="AdamW",
        learning_rate=2e-5,
        effective_batch_size=32,
        context_length=4096,
        image_size=384,
        adaptation="full projection and language adapters",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="Med-Flamingo-9B",
        optimizer="AdamW",
        learning_rate=1e-5,
        effective_batch_size=16,
        context_length=None,
        image_size=384,
        adaptation="cross-attention resampler",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="RadFM",
        optimizer="AdamW",
        learning_rate=5e-5,
        effective_batch_size=32,
        context_length=None,
        image_size=384,
        adaptation="single-image turn",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="RaDialog",
        optimizer="AdamW",
        learning_rate=1e-4,
        effective_batch_size=32,
        context_length=None,
        image_size=384,
        adaptation="single dialog round",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="BiomedCLIP-Large",
        optimizer="AdamW",
        learning_rate=1e-4,
        effective_batch_size=64,
        context_length=None,
        image_size=384,
        adaptation="end-to-end classifier head",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="CheXagent-8B",
        optimizer="AdamW",
        learning_rate=8e-5,
        effective_batch_size=32,
        context_length=None,
        image_size=384,
        adaptation="CheXinstruct prompt template",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="MedDr",
        optimizer="AdamW",
        learning_rate=5e-5,
        effective_batch_size=32,
        context_length=None,
        image_size=384,
        adaptation="diagnostic instruction tuning",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="MedVersa",
        optimizer="AdamW",
        learning_rate=5e-5,
        effective_batch_size=32,
        context_length=None,
        image_size=384,
        adaptation="chest imaging task adapters",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="Lingshu-32B",
        optimizer="AdamW",
        learning_rate=3e-5,
        effective_batch_size=16,
        context_length=None,
        image_size=384,
        adaptation="8-bit rank-128 LoRA",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="CXR-LLaVA-v2",
        optimizer="AdamW",
        learning_rate=1e-4,
        effective_batch_size=32,
        context_length=None,
        image_size=384,
        adaptation="rank-128 LoRA",
        source="publicly released weights",
    ),
    BaselineRecipe(
        name="MoME",
        optimizer="AdamW",
        learning_rate=8e-5,
        effective_batch_size=32,
        context_length=None,
        image_size=384,
        adaptation="eight token-routed expert paths",
        source="publicly released weights",
    ),
)


LOCO_COHORTS = (
    "MIMIC-CXR-JPG",
    "ChestX-ray14",
    "RSNA-Pneumonia",
    "CheXpert",
    "PadChest",
    "BIMCV-COVID19+",
    "Montgomery-TB",
    "VinDr-CXR",
    "BRAX",
    "Shenzhen-TB",
    "TB-Portals",
    "SIIM-FISABIO-RSNA",
)


SEEDS = (42, 43, 89, 137, 211, 313, 401, 503, 601, 743)


def main_experiment() -> Experiment:
    return Experiment(
        name="main",
        components=ComponentSwitches(),
        hyperparameters=Hyperparameters(),
        notes="primary multi-cohort training partition",
    )


def component_ablations() -> tuple[Experiment, ...]:
    switches = (
        ComponentSwitches(False, True, True),
        ComponentSwitches(True, False, True),
        ComponentSwitches(True, True, False),
        ComponentSwitches(False, False, True),
        ComponentSwitches(False, True, False),
        ComponentSwitches(True, False, False),
        ComponentSwitches(False, False, False),
    )
    return tuple(
        Experiment(
            name=f"ablation_{switch.name}",
            components=switch,
            hyperparameters=Hyperparameters(),
            notes="component contribution analysis",
        )
        for switch in switches
    )


def temperature_sensitivity() -> tuple[Experiment, ...]:
    values = (0.1, 0.3, 0.5, 0.7, 1.0, 2.0)
    return tuple(
        Experiment(
            name=f"temperature_{str(value).replace('.', '_')}",
            components=ComponentSwitches(),
            hyperparameters=replace(Hyperparameters(), anchor_temperature=value),
            notes="SAVT routing temperature sensitivity",
        )
        for value in values
    )


def calibration_sensitivity() -> tuple[Experiment, ...]:
    pairs = (
        (0.0, 0.0),
        (0.05, 0.0),
        (0.05, 0.05),
        (0.10, 0.0),
        (0.10, 0.05),
        (0.10, 0.10),
        (0.20, 0.05),
        (0.20, 0.20),
    )
    return tuple(
        Experiment(
            name=f"calibration_{calibration:g}_{brier:g}".replace(".", "_"),
            components=ComponentSwitches(),
            hyperparameters=replace(
                Hyperparameters(),
                calibration_weight=calibration,
                brier_weight=brier,
            ),
            notes="calibration parity coefficient sensitivity",
        )
        for calibration, brier in pairs
    )


def ordering_sensitivity() -> tuple[Experiment, ...]:
    values = (0.0, 0.5, 1.0, 2.0, 5.0)
    return tuple(
        Experiment(
            name=f"ordering_{str(value).replace('.', '_')}",
            components=ComponentSwitches(),
            hyperparameters=replace(Hyperparameters(), ordering_weight=value),
            notes="dual-threshold ordering sensitivity",
        )
        for value in values
    )


def anchor_learning_rate_sensitivity() -> tuple[Experiment, ...]:
    values = (1e-5, 5e-5, 1e-4, 3e-4, 1e-3)
    return tuple(
        Experiment(
            name=f"anchor_lr_{value:.0e}".replace("-", "m"),
            components=ComponentSwitches(),
            hyperparameters=replace(Hyperparameters(), anchor_lr=value),
            notes="per-anchor learning-rate sensitivity",
        )
        for value in values
    )


def seed_experiments() -> tuple[Experiment, ...]:
    return tuple(
        Experiment(
            name=f"seed_{seed}",
            components=ComponentSwitches(),
            hyperparameters=replace(Hyperparameters(), seed=seed),
            notes="seed variability estimation",
        )
        for seed in SEEDS
    )


def loco_experiments() -> tuple[Experiment, ...]:
    return tuple(
        Experiment(
            name=f"loco_{cohort.lower().replace('-', '_').replace('+', 'plus')}",
            components=ComponentSwitches(),
            hyperparameters=Hyperparameters(),
            held_out_cohort=cohort,
            notes="leave-one-cohort-out validation",
        )
        for cohort in LOCO_COHORTS
    )


def baseline_experiments() -> tuple[Experiment, ...]:
    return tuple(
        Experiment(
            name=f"baseline_{recipe.name.lower().replace('-', '_')}",
            components=ComponentSwitches(False, False, False),
            hyperparameters=replace(
                Hyperparameters(),
                backbone_lr=recipe.learning_rate,
                micro_batch_size=recipe.effective_batch_size,
                gradient_accumulation=1,
            ),
            baseline=recipe.name,
            notes=recipe.adaptation,
        )
        for recipe in BASELINES
    )


def all_experiments() -> tuple[Experiment, ...]:
    collections = (
        (main_experiment(),),
        component_ablations(),
        temperature_sensitivity(),
        calibration_sensitivity(),
        ordering_sensitivity(),
        anchor_learning_rate_sensitivity(),
        seed_experiments(),
        loco_experiments(),
        baseline_experiments(),
    )
    return tuple(itertools.chain.from_iterable(collections))


def experiment_lookup() -> dict[str, Experiment]:
    experiments = all_experiments()
    lookup = {experiment.name: experiment for experiment in experiments}
    if len(lookup) != len(experiments):
        raise RuntimeError("Experiment names are not unique")
    return lookup


def select_experiments(prefix: str) -> tuple[Experiment, ...]:
    return tuple(experiment for experiment in all_experiments() if experiment.name.startswith(prefix))


def serialize_experiment(experiment: Experiment) -> dict[str, object]:
    return asdict(experiment)


def write_experiment_index(path: str | Path) -> None:
    payload = [serialize_experiment(experiment) for experiment in all_experiments()]
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def validate_experiment(experiment: Experiment) -> tuple[str, ...]:
    issues = []
    parameters = experiment.hyperparameters
    if parameters.micro_batch_size * parameters.gradient_accumulation != 32:
        issues.append("Effective batch size differs from 32")
    if parameters.anchor_count != 12:
        issues.append("Anchor count differs from 12")
    if parameters.qlora_rank != 128:
        issues.append("QLoRA rank differs from 128")
    if parameters.warmup_epochs != 3 or parameters.joint_epochs != 7:
        issues.append("Training schedule differs from 3 warmup and 7 joint epochs")
    if experiment.held_out_cohort is not None and experiment.held_out_cohort not in LOCO_COHORTS:
        issues.append("Unknown held-out cohort")
    if experiment.baseline is not None and experiment.baseline not in {item.name for item in BASELINES}:
        issues.append("Unknown baseline")
    return tuple(issues)


def validated_experiments() -> Iterator[Experiment]:
    for experiment in all_experiments():
        issues = validate_experiment(experiment)
        allowed = experiment.name.startswith(("temperature_", "calibration_", "ordering_", "anchor_lr_"))
        if issues and not allowed:
            raise ValueError(f"Invalid experiment {experiment.name}: {'; '.join(issues)}")
        yield experiment
