from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageOps
from torch import Tensor
from torch.utils.data import Dataset, Sampler

COHORTS = (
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


@dataclass(frozen=True)
class StudyRecord:
    image_path: str
    patient_id: str
    label: int
    cohort: str
    geography: str
    disease: str
    sex: str
    age_stratum: str
    severity: str
    source_id: int

    def subgroup_values(self) -> tuple[str, ...]:
        return self.geography, self.disease, self.sex, self.age_stratum, self.severity


@dataclass(frozen=True)
class ImageBatch:
    images: Tensor
    labels: Tensor
    source_ids: Tensor
    geography_ids: Tensor
    disease_ids: Tensor
    sex_ids: Tensor
    age_ids: Tensor
    severity_ids: Tensor
    paths: tuple[str, ...]


class CategoryVocabulary:
    def __init__(self, values: Iterable[str]) -> None:
        ordered = sorted(set(values))
        self.values = tuple(ordered)
        self.indices = {value: index for index, value in enumerate(ordered)}

    def encode(self, value: str) -> int:
        if value not in self.indices:
            raise KeyError(f"Unknown category: {value}")
        return self.indices[value]

    def decode(self, index: int) -> str:
        return self.values[index]

    def __len__(self) -> int:
        return len(self.values)


class SubgroupEncoder:
    def __init__(self, records: Sequence[StudyRecord]) -> None:
        self.geography = CategoryVocabulary(record.geography for record in records)
        self.disease = CategoryVocabulary(record.disease for record in records)
        self.sex = CategoryVocabulary(record.sex for record in records)
        self.age = CategoryVocabulary(record.age_stratum for record in records)
        self.severity = CategoryVocabulary(record.severity for record in records)

    def encode(self, record: StudyRecord) -> tuple[int, int, int, int, int]:
        return (
            self.geography.encode(record.geography),
            self.disease.encode(record.disease),
            self.sex.encode(record.sex),
            self.age.encode(record.age_stratum),
            self.severity.encode(record.severity),
        )


def parse_record(row: Mapping[str, str]) -> StudyRecord:
    required = (
        "image_path",
        "patient_id",
        "label",
        "cohort",
        "geography",
        "disease",
        "sex",
        "age_stratum",
        "severity",
        "source_id",
    )
    missing = [name for name in required if name not in row or row[name] == ""]
    if missing:
        raise ValueError(f"Missing manifest fields: {', '.join(missing)}")
    label = int(row["label"])
    if label not in (0, 1):
        raise ValueError("Labels must be binary")
    source_id = int(row["source_id"])
    if not 0 <= source_id < 12:
        raise ValueError("Source id must be between 0 and 11")
    return StudyRecord(
        image_path=row["image_path"],
        patient_id=row["patient_id"],
        label=label,
        cohort=row["cohort"],
        geography=row["geography"],
        disease=row["disease"],
        sex=row["sex"],
        age_stratum=row["age_stratum"],
        severity=row["severity"],
        source_id=source_id,
    )


def read_manifest(path: str | Path) -> tuple[StudyRecord, ...]:
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        records = tuple(parse_record(row) for row in reader)
    if not records:
        raise ValueError("Manifest is empty")
    return records


def patient_disjoint(records: Sequence[StudyRecord], assignments: Mapping[str, str]) -> bool:
    seen: dict[str, str] = {}
    for record in records:
        split = assignments[record.image_path]
        previous = seen.setdefault(record.patient_id, split)
        if previous != split:
            return False
    return True


def stable_patient_fold(patient_id: str, folds: int, seed: int) -> int:
    payload = f"{seed}:{patient_id}".encode()
    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:8], "big")
    return value % folds


def make_patient_splits(
    records: Sequence[StudyRecord],
    validation_fraction: float = 0.1,
    calibration_fraction: float = 0.1,
    seed: int = 42,
) -> dict[str, str]:
    if validation_fraction + calibration_fraction >= 1.0:
        raise ValueError("Held-out fractions must sum to less than one")
    denominator = 10000
    validation_cutoff = int(validation_fraction * denominator)
    calibration_cutoff = validation_cutoff + int(calibration_fraction * denominator)
    assignments: dict[str, str] = {}
    patient_splits: dict[str, str] = {}
    for record in records:
        if record.patient_id not in patient_splits:
            position = stable_patient_fold(record.patient_id, denominator, seed)
            if position < validation_cutoff:
                split = "validation"
            elif position < calibration_cutoff:
                split = "calibration"
            else:
                split = "train"
            patient_splits[record.patient_id] = split
        assignments[record.image_path] = patient_splits[record.patient_id]
    return assignments


def five_fold_assignments(records: Sequence[StudyRecord], seed: int = 42) -> dict[str, int]:
    return {record.image_path: stable_patient_fold(record.patient_id, 5, seed) for record in records}


class ChestRadiographTransform:
    def __init__(
        self,
        size: int = 384,
        training: bool = False,
        contrast_range: tuple[float, float] = (0.9, 1.1),
        horizontal_flip_probability: float = 0.5,
    ) -> None:
        self.size = size
        self.training = training
        self.contrast_range = contrast_range
        self.horizontal_flip_probability = horizontal_flip_probability

    def _random_uniform(self, low: float, high: float) -> float:
        return float(torch.empty(()).uniform_(low, high).item())

    def _prepare(self, image: Image.Image) -> Image.Image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("L")
        image = ImageOps.autocontrast(image)
        image = ImageOps.pad(image, (self.size, self.size), method=Image.Resampling.BICUBIC, color=0)
        return image

    def _augment(self, image: Image.Image) -> Image.Image:
        contrast = self._random_uniform(*self.contrast_range)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        if self._random_uniform(0.0, 1.0) < self.horizontal_flip_probability:
            image = ImageOps.mirror(image)
        return image

    def _tensor(self, image: Image.Image) -> Tensor:
        storage = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        tensor = storage.reshape(self.size, self.size).to(torch.float32).div_(255.0)
        tensor = tensor.unsqueeze(0).expand(3, -1, -1)
        mean = tensor.mean(dim=(1, 2), keepdim=True)
        std = tensor.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        return (tensor - mean) / std

    def __call__(self, image: Image.Image) -> Tensor:
        prepared = self._prepare(image)
        if self.training:
            prepared = self._augment(prepared)
        return self._tensor(prepared)


class ChestRadiographDataset(Dataset[tuple[Tensor, StudyRecord]]):
    def __init__(
        self,
        records: Sequence[StudyRecord],
        image_root: str | Path,
        transform: Callable[[Image.Image], Tensor],
    ) -> None:
        self.records = tuple(records)
        self.image_root = Path(image_root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, StudyRecord]:
        record = self.records[index]
        image_path = self.image_root / record.image_path
        with Image.open(image_path) as image:
            tensor = self.transform(image)
        return tensor, record


def collate_radiographs(
    samples: Sequence[tuple[Tensor, StudyRecord]], encoder: SubgroupEncoder
) -> ImageBatch:
    images = torch.stack([sample[0] for sample in samples])
    records = [sample[1] for sample in samples]
    encoded = [encoder.encode(record) for record in records]
    groups = torch.tensor(encoded, dtype=torch.long)
    return ImageBatch(
        images=images,
        labels=torch.tensor([record.label for record in records], dtype=torch.long),
        source_ids=torch.tensor([record.source_id for record in records], dtype=torch.long),
        geography_ids=groups[:, 0],
        disease_ids=groups[:, 1],
        sex_ids=groups[:, 2],
        age_ids=groups[:, 3],
        severity_ids=groups[:, 4],
        paths=tuple(record.image_path for record in records),
    )


class BalancedSourceBatchSampler(Sampler[list[int]]):
    def __init__(
        self,
        records: Sequence[StudyRecord],
        batch_size: int,
        seed: int = 42,
        drop_last: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.records = tuple(records)
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        source_indices: dict[int, list[int]] = defaultdict(list)
        for index, record in enumerate(records):
            source_indices[record.source_id].append(index)
        self.source_indices = dict(source_indices)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.records) // self.batch_size
        return math.ceil(len(self.records) / self.batch_size)

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        pools = {
            source: torch.tensor(indices)[torch.randperm(len(indices), generator=generator)].tolist()
            for source, indices in self.source_indices.items()
        }
        positions = {source: 0 for source in pools}
        sources = tuple(sorted(pools))
        for _ in range(len(self)):
            batch = []
            while len(batch) < self.batch_size:
                source = sources[len(batch) % len(sources)]
                pool = pools[source]
                position = positions[source]
                if position >= len(pool):
                    order = torch.randperm(len(pool), generator=generator).tolist()
                    pool = [pool[index] for index in order]
                    pools[source] = pool
                    position = 0
                batch.append(pool[position])
                positions[source] = position + 1
            yield batch


def cohort_counts(records: Sequence[StudyRecord]) -> dict[str, int]:
    return dict(Counter(record.cohort for record in records))


def disease_counts(records: Sequence[StudyRecord]) -> dict[str, int]:
    return dict(Counter(record.disease for record in records))


def label_counts(records: Sequence[StudyRecord]) -> dict[int, int]:
    return dict(Counter(record.label for record in records))


def validate_manifest(records: Sequence[StudyRecord], image_root: str | Path) -> tuple[str, ...]:
    issues = []
    root = Path(image_root)
    patient_cohorts: dict[str, set[str]] = defaultdict(set)
    paths = set()
    for record in records:
        if record.image_path in paths:
            issues.append(f"Duplicate image path: {record.image_path}")
        paths.add(record.image_path)
        patient_cohorts[record.patient_id].add(record.cohort)
        if not (root / record.image_path).is_file():
            issues.append(f"Missing image: {record.image_path}")
    for patient_id, cohorts in patient_cohorts.items():
        if len(cohorts) > 1:
            issues.append(f"Patient appears in multiple cohorts: {patient_id}")
    return tuple(issues)


def manifest_digest(records: Sequence[StudyRecord]) -> str:
    payload = [record.__dict__ for record in sorted(records, key=lambda item: item.image_path)]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def select_split(
    records: Sequence[StudyRecord], assignments: Mapping[str, str], split: str
) -> tuple[StudyRecord, ...]:
    return tuple(record for record in records if assignments[record.image_path] == split)


def select_cohort(records: Sequence[StudyRecord], cohort: str) -> tuple[StudyRecord, ...]:
    return tuple(record for record in records if record.cohort == cohort)


def leave_one_cohort_out(
    records: Sequence[StudyRecord], cohort: str
) -> tuple[tuple[StudyRecord, ...], tuple[StudyRecord, ...]]:
    training = tuple(record for record in records if record.cohort != cohort)
    held_out = tuple(record for record in records if record.cohort == cohort)
    if not held_out:
        raise ValueError(f"Unknown cohort: {cohort}")
    return training, held_out
