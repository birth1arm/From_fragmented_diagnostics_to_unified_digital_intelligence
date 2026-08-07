from __future__ import annotations

import logging
import os
import platform
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class RuntimeEnvironment:
    python_version: str
    torch_version: str
    cuda_version: str | None
    cudnn_version: int | None
    platform: str
    gpu_count: int
    gpu_names: tuple[str, ...]
    distributed_rank: int
    distributed_world_size: int


def runtime_environment() -> RuntimeEnvironment:
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    gpu_count = torch.cuda.device_count()
    return RuntimeEnvironment(
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version(),
        platform=platform.platform(),
        gpu_count=gpu_count,
        gpu_names=tuple(torch.cuda.get_device_name(index) for index in range(gpu_count)),
        distributed_rank=torch.distributed.get_rank() if distributed else 0,
        distributed_world_size=torch.distributed.get_world_size() if distributed else 1,
    )


def validate_runtime(expected_world_size: int = 8, require_bfloat16: bool = True) -> tuple[str, ...]:
    issues = []
    environment = runtime_environment()
    if not torch.cuda.is_available():
        issues.append("CUDA is unavailable")
    if environment.gpu_count < expected_world_size:
        issues.append(f"Expected {expected_world_size} GPUs, found {environment.gpu_count}")
    if require_bfloat16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        issues.append("Bfloat16 is unsupported")
    if environment.distributed_world_size not in (1, expected_world_size):
        issues.append(
            f"Distributed world size is {environment.distributed_world_size}, expected {expected_world_size}"
        )
    return tuple(issues)


def configure_logging(level: str = "INFO", destination: str | Path | None = None) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if destination is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
        force=True,
    )


def distributed_environment() -> dict[str, str]:
    names = (
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "NCCL_DEBUG",
        "CUDA_VISIBLE_DEVICES",
    )
    return {name: os.environ[name] for name in names if name in os.environ}


def memory_snapshot() -> dict[str, int | float]:
    if not torch.cuda.is_available():
        return {}
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    return {
        "device": device,
        "free_bytes": free,
        "total_bytes": total,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "utilization": 1.0 - free / total,
    }


def enable_training_backends() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def verify_paths(paths: Mapping[str, str | Path]) -> tuple[str, ...]:
    issues = []
    for name, value in paths.items():
        path = Path(value)
        if not path.exists():
            issues.append(f"Missing {name}: {path}")
    return tuple(issues)
