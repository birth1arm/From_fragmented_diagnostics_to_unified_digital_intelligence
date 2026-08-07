from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class RawStudy:
    source_path: str
    patient_id: str
    study_id: str
    label: int
    cohort: str
    geography: str
    disease: str
    sex: str
    age_years: float | None
    severity: str
    acquisition: str


@dataclass(frozen=True)
class PreparedStudy:
    image_path: str
    patient_id: str
    study_id: str
    label: int
    cohort: str
    geography: str
    disease: str
    sex: str
    age_stratum: str
    severity: str
    source_id: int
    image_sha256: str
    width: int
    height: int


@dataclass(frozen=True)
class PreparationSummary:
    cohort: str
    source_count: int
    prepared_count: int
    skipped_count: int
    positive_count: int
    negative_count: int
    manifest_sha256: str


def normalize_identifier(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    normalized = normalized.strip("._-")
    if not normalized:
        raise ValueError("Identifier is empty after normalization")
    return normalized


def anonymized_identifier(value: str, namespace: str) -> str:
    digest = hashlib.sha256(f"{namespace}:{value}".encode()).hexdigest()
    return digest[:24]


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def age_stratum(age_years: float | None) -> str:
    if age_years is None or not np.isfinite(age_years):
        return "unknown"
    if age_years < 0.0 or age_years > 120.0:
        raise ValueError("Age is outside the accepted range")
    if age_years < 18.0:
        return "pediatric"
    if age_years < 65.0:
        return "adult"
    return "elderly"


def normalize_sex(value: str) -> str:
    normalized = value.strip().lower()
    mapping = {
        "m": "male",
        "male": "male",
        "man": "male",
        "f": "female",
        "female": "female",
        "woman": "female",
        "o": "other",
        "other": "other",
        "unknown": "unknown",
        "": "unknown",
    }
    return mapping.get(normalized, "unknown")


def normalize_label(value: str | int | float, positive_values: Sequence[str]) -> int:
    normalized = str(value).strip().lower()
    positives = {item.strip().lower() for item in positive_values}
    return int(normalized in positives)


def acquisition_source_id(cohort: str, acquisition: str, fold: int) -> int:
    normalized_cohort = cohort.lower()
    normalized_acquisition = acquisition.lower()
    if normalized_cohort == "mimic-cxr-jpg":
        if "portable" in normalized_acquisition:
            return 2
        if "cr" in normalized_acquisition:
            return 0
        return 1
    if normalized_cohort == "chestx-ray14":
        match = re.search(r"(19|20)\d{2}", normalized_acquisition)
        year = int(match.group(0)) if match else 2010
        if year <= 2003:
            return 3
        if year <= 2010:
            return 4
        return 5
    if normalized_cohort == "rsna-pneumonia":
        return 6 if "pediatric" in normalized_acquisition else 7
    return 8 + fold % 4


def stable_fold(patient_id: str, folds: int = 4) -> int:
    digest = hashlib.blake2b(patient_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % folds


def inspect_image(path: str | Path) -> tuple[int, int, str]:
    source = Path(path)
    with Image.open(source) as image:
        image.verify()
    with Image.open(source) as image:
        width, height = image.size
        mode = image.mode
    if width < 128 or height < 128:
        raise ValueError("Image dimensions are too small")
    return width, height, mode


def normalize_image(source: str | Path, destination: str | Path, size: int = 384) -> None:
    source_path = Path(source)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as image:
        image = ImageOps.exif_transpose(image).convert("L")
        image = ImageOps.autocontrast(image)
        image = ImageOps.pad(image, (size, size), method=Image.Resampling.LANCZOS, color=0)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=destination_path.stem,
            suffix=".png",
            dir=destination_path.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            image.save(temporary, format="PNG", optimize=True)
            os.replace(temporary, destination_path)
        finally:
            if temporary.exists():
                temporary.unlink()


def prepared_path(record: RawStudy) -> Path:
    patient = anonymized_identifier(record.patient_id, record.cohort)
    study = anonymized_identifier(record.study_id, record.cohort)
    cohort = normalize_identifier(record.cohort)
    return Path(cohort) / patient[:2] / patient / f"{study}.png"


def prepare_record(record: RawStudy, output_root: str | Path, size: int = 384) -> PreparedStudy:
    relative_path = prepared_path(record)
    destination = Path(output_root) / relative_path
    normalize_image(record.source_path, destination, size=size)
    width, height, _ = inspect_image(destination)
    patient = anonymized_identifier(record.patient_id, record.cohort)
    study = anonymized_identifier(record.study_id, record.cohort)
    fold = stable_fold(patient)
    source_id = acquisition_source_id(record.cohort, record.acquisition, fold)
    return PreparedStudy(
        image_path=relative_path.as_posix(),
        patient_id=patient,
        study_id=study,
        label=record.label,
        cohort=record.cohort,
        geography=record.geography,
        disease=record.disease,
        sex=normalize_sex(record.sex),
        age_stratum=age_stratum(record.age_years),
        severity=record.severity.lower(),
        source_id=source_id,
        image_sha256=sha256_file(destination),
        width=width,
        height=height,
    )


def validate_raw_studies(records: Sequence[RawStudy]) -> tuple[str, ...]:
    issues = []
    studies: set[tuple[str, str]] = set()
    patients: dict[str, str] = {}
    for record in records:
        key = record.cohort, record.study_id
        if key in studies:
            issues.append(f"Duplicate study: {record.cohort}/{record.study_id}")
        studies.add(key)
        if record.label not in (0, 1):
            issues.append(f"Invalid label: {record.study_id}")
        if not Path(record.source_path).is_file():
            issues.append(f"Missing source image: {record.source_path}")
        previous = patients.setdefault(record.patient_id, record.cohort)
        if previous != record.cohort:
            issues.append(f"Patient crosses cohorts: {record.patient_id}")
    return tuple(issues)


def prepare_cohort(
    records: Sequence[RawStudy],
    output_root: str | Path,
    manifest_path: str | Path,
    size: int = 384,
) -> PreparationSummary:
    issues = validate_raw_studies(records)
    if issues:
        raise ValueError("; ".join(issues))
    prepared = []
    skipped = 0
    for record in records:
        try:
            prepared.append(prepare_record(record, output_root, size=size))
        except (OSError, ValueError):
            skipped += 1
    write_manifest(prepared, manifest_path)
    cohort = prepared[0].cohort if prepared else records[0].cohort
    return PreparationSummary(
        cohort=cohort,
        source_count=len(records),
        prepared_count=len(prepared),
        skipped_count=skipped,
        positive_count=sum(record.label for record in prepared),
        negative_count=sum(1 - record.label for record in prepared),
        manifest_sha256=sha256_file(manifest_path),
    )


def write_manifest(records: Sequence[PreparedStudy], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = tuple(PreparedStudy.__dataclass_fields__)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=destination.name, suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for record in sorted(records, key=lambda item: item.image_path):
                writer.writerow(asdict(record))
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def merge_manifests(paths: Sequence[str | Path], destination: str | Path) -> None:
    rows = []
    fields: tuple[str, ...] | None = None
    for path in paths:
        with Path(path).open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            current_fields = tuple(reader.fieldnames or ())
            if fields is None:
                fields = current_fields
            elif fields != current_fields:
                raise ValueError("Manifest schemas differ")
            rows.extend(reader)
    if fields is None:
        raise ValueError("No manifests supplied")
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with destination_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["image_path"]))


def image_inventory(root: str | Path) -> Iterator[Path]:
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.suffix.lower() in extensions:
            yield path


def directory_digest(root: str | Path) -> str:
    base = Path(root)
    digest = hashlib.sha256()
    for path in image_inventory(base):
        relative = path.relative_to(base).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(sha256_file(path).encode("ascii"))
    return digest.hexdigest()


def cohort_summary(records: Sequence[PreparedStudy]) -> dict[str, object]:
    by_cohort: dict[str, list[PreparedStudy]] = defaultdict(list)
    for record in records:
        by_cohort[record.cohort].append(record)
    result: dict[str, object] = {}
    for cohort, values in sorted(by_cohort.items()):
        result[cohort] = {
            "images": len(values),
            "patients": len(set(value.patient_id for value in values)),
            "positive": sum(value.label for value in values),
            "negative": sum(1 - value.label for value in values),
            "diseases": sorted(set(value.disease for value in values)),
            "geographies": sorted(set(value.geography for value in values)),
        }
    return result


def write_summary(records: Sequence[PreparedStudy], path: str | Path) -> None:
    Path(path).write_text(json.dumps(cohort_summary(records), indent=2, sort_keys=True), encoding="utf-8")
