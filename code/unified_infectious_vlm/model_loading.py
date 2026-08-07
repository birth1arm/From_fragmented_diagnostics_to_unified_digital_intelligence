from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class AdapterTarget:
    module_name: str
    input_width: int
    output_width: int
    rank: int
    alpha: float
    dropout: float


@dataclass(frozen=True)
class QuantizationPlan:
    bits: int
    compute_dtype: torch.dtype
    quantization_type: str
    double_quantization: bool
    modules_to_exclude: tuple[str, ...]


@dataclass(frozen=True)
class LoadingReport:
    loaded_keys: tuple[str, ...]
    missing_keys: tuple[str, ...]
    unexpected_keys: tuple[str, ...]
    shape_mismatches: tuple[str, ...]
    trainable_parameters: int
    total_parameters: int


class LowRankLinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank < 1 or rank > min(base.in_features, base.out_features):
            raise ValueError("Adapter rank is outside the valid range")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.adapter_a = nn.Linear(base.in_features, rank, bias=False)
        self.adapter_b = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.adapter_a.weight, a=5**0.5)
        nn.init.zeros_(self.adapter_b.weight)
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    def forward(self, inputs: Tensor) -> Tensor:
        base_output = self.base(inputs)
        adapter_output = self.adapter_b(self.adapter_a(self.dropout(inputs)))
        return base_output + adapter_output * self.scaling

    def merge(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        update = self.adapter_b.weight @ self.adapter_a.weight
        merged.weight.data.copy_(self.base.weight + update * self.scaling)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.data.copy_(self.base.bias)
        return merged


def parent_and_attribute(model: nn.Module, path: str) -> tuple[nn.Module, str]:
    components = path.split(".")
    parent = model
    for component in components[:-1]:
        parent = getattr(parent, component)
        if not isinstance(parent, nn.Module):
            raise TypeError(f"Path component is not a module: {component}")
    return parent, components[-1]


def eligible_linear_modules(
    model: nn.Module,
    target_suffixes: Sequence[str],
    excluded_prefixes: Sequence[str] = (),
) -> tuple[tuple[str, nn.Linear], ...]:
    selected = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not any(name.endswith(suffix) for suffix in target_suffixes):
            continue
        if any(name.startswith(prefix) for prefix in excluded_prefixes):
            continue
        selected.append((name, module))
    return tuple(selected)


def inject_low_rank_adapters(
    model: nn.Module,
    target_suffixes: Sequence[str],
    rank: int = 128,
    alpha: float = 256.0,
    dropout: float = 0.05,
    excluded_prefixes: Sequence[str] = (),
) -> tuple[AdapterTarget, ...]:
    targets = eligible_linear_modules(model, target_suffixes, excluded_prefixes)
    records = []
    for name, module in targets:
        parent, attribute = parent_and_attribute(model, name)
        adapter = LowRankLinear(module, rank=rank, alpha=alpha, dropout=dropout)
        setattr(parent, attribute, adapter)
        records.append(
            AdapterTarget(
                module_name=name,
                input_width=module.in_features,
                output_width=module.out_features,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
            )
        )
    return tuple(records)


def merge_low_rank_adapters(model: nn.Module) -> tuple[str, ...]:
    names = [name for name, module in model.named_modules() if isinstance(module, LowRankLinear)]
    for name in names:
        parent, attribute = parent_and_attribute(model, name)
        module = getattr(parent, attribute)
        if not isinstance(module, LowRankLinear):
            raise TypeError(f"Expected low-rank module at {name}")
        setattr(parent, attribute, module.merge())
    return tuple(names)


def freeze_all(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def unfreeze_by_name(model: nn.Module, prefixes: Sequence[str]) -> tuple[str, ...]:
    selected = []
    for name, parameter in model.named_parameters():
        if any(name.startswith(prefix) for prefix in prefixes):
            parameter.requires_grad_(True)
            selected.append(name)
    return tuple(selected)


def parameter_counts(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return trainable, total


def parameter_memory_bytes(model: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def buffer_memory_bytes(model: nn.Module) -> int:
    return sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())


def state_shapes(model: nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(value.shape) for name, value in model.state_dict().items()}


def filter_compatible_state(
    model: nn.Module,
    state: Mapping[str, Tensor],
) -> tuple[dict[str, Tensor], tuple[str, ...], tuple[str, ...]]:
    expected = model.state_dict()
    compatible = {}
    unexpected = []
    mismatches = []
    for name, value in state.items():
        if name not in expected:
            unexpected.append(name)
        elif expected[name].shape != value.shape:
            mismatches.append(name)
        else:
            compatible[name] = value
    return compatible, tuple(unexpected), tuple(mismatches)


def load_compatible_state(model: nn.Module, state: Mapping[str, Tensor]) -> LoadingReport:
    compatible, unexpected, mismatches = filter_compatible_state(model, state)
    result = model.load_state_dict(compatible, strict=False)
    trainable, total = parameter_counts(model)
    return LoadingReport(
        loaded_keys=tuple(sorted(compatible)),
        missing_keys=tuple(sorted(result.missing_keys)),
        unexpected_keys=tuple(sorted(set(unexpected).union(result.unexpected_keys))),
        shape_mismatches=tuple(sorted(mismatches)),
        trainable_parameters=trainable,
        total_parameters=total,
    )


def default_quantization_plan() -> QuantizationPlan:
    return QuantizationPlan(
        bits=4,
        compute_dtype=torch.bfloat16,
        quantization_type="nf4",
        double_quantization=True,
        modules_to_exclude=("lm_head", "visual_encoder", "projection", "decision_head"),
    )


def validate_quantization_plan(plan: QuantizationPlan) -> tuple[str, ...]:
    issues = []
    if plan.bits not in (4, 8):
        issues.append("Quantization bits must be 4 or 8")
    if plan.compute_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        issues.append("Unsupported compute dtype")
    if plan.quantization_type not in ("nf4", "fp4", "int8"):
        issues.append("Unsupported quantization type")
    if plan.bits == 8 and plan.quantization_type != "int8":
        issues.append("Eight-bit loading requires int8 quantization")
    return tuple(issues)


def find_constructor_parameters(cls: type[nn.Module]) -> tuple[str, ...]:
    signature = inspect.signature(cls.__init__)
    return tuple(
        name
        for name, parameter in signature.parameters.items()
        if name != "self" and parameter.kind not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    )


def module_inventory(model: nn.Module) -> dict[str, int]:
    inventory: dict[str, int] = {}
    for module in model.modules():
        name = type(module).__name__
        inventory[name] = inventory.get(name, 0) + 1
    return dict(sorted(inventory.items()))


def trainable_inventory(model: nn.Module) -> dict[str, int]:
    inventory: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        prefix = name.split(".", 1)[0]
        inventory[prefix] = inventory.get(prefix, 0) + parameter.numel()
    return dict(sorted(inventory.items()))


def assert_finite_parameters(model: nn.Module) -> None:
    invalid = []
    for name, parameter in model.named_parameters():
        if not torch.isfinite(parameter).all():
            invalid.append(name)
    if invalid:
        raise FloatingPointError(f"Non-finite parameters: {', '.join(invalid)}")


def assert_finite_gradients(model: nn.Module) -> None:
    invalid = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            invalid.append(name)
    if invalid:
        raise FloatingPointError(f"Non-finite gradients: {', '.join(invalid)}")


def named_parameter_groups(model: nn.Module) -> dict[str, tuple[nn.Parameter, ...]]:
    groups: dict[str, list[nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        prefix = name.split(".", 1)[0]
        groups.setdefault(prefix, []).append(parameter)
    return {name: tuple(parameters) for name, parameters in groups.items()}


def adapter_state_dict(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: value
        for name, value in model.state_dict().items()
        if ".adapter_a." in name or ".adapter_b." in name
    }


def load_adapter_state(model: nn.Module, state: Mapping[str, Tensor]) -> LoadingReport:
    unexpected_non_adapter = [
        name for name in state if ".adapter_a." not in name and ".adapter_b." not in name
    ]
    if unexpected_non_adapter:
        raise ValueError("Adapter state contains non-adapter parameters")
    return load_compatible_state(model, state)
