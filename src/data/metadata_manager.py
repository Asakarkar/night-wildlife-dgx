"""Metadata manifest management and validation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ImageMetadataRecord:
    """Structured metadata record for a single wildlife image."""

    image_id: str
    relative_path: str
    species: str
    domain: str
    source_name: str
    source_url: str = ""
    sha256: str = ""
    width: int | None = None
    height: int | None = None
    license: str = ""
    status: str = "downloaded"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MetadataValidationResult:
    """Validation summary for dataset metadata and label consistency."""

    valid: bool
    total_records: int
    invalid_species: list[str] = field(default_factory=list)
    invalid_domains: list[str] = field(default_factory=list)
    missing_metadata_files: list[str] = field(default_factory=list)
    incomplete_records: list[str] = field(default_factory=list)


class MetadataManager:
    """Read, write, and validate dataset download manifests."""

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path

    def load(self) -> dict[str, Any]:
        """Load manifest JSON if it exists, otherwise return an empty structure."""
        if not self.manifest_path.is_file():
            return {"records": []}
        with self.manifest_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict) or "records" not in data:
            return {"records": []}
        return data

    def save(self, records: list[ImageMetadataRecord], summary: dict[str, Any] | None = None) -> Path:
        """Persist manifest records and optional summary to disk."""
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "records": [asdict(record) for record in records],
        }
        if summary is not None:
            payload["summary"] = summary
        with self.manifest_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        return self.manifest_path

    @staticmethod
    def validate_records(
        records: list[dict[str, Any]],
        allowed_species: set[str],
        allowed_domains: set[str],
        image_files: list[Path] | None = None,
        project_root: Path | None = None,
        require_metadata: bool = False,
    ) -> MetadataValidationResult:
        """Validate species labels, strict day/night domains, completeness, and coverage."""
        invalid_species: list[str] = []
        invalid_domains: list[str] = []
        incomplete_records: list[str] = []
        recorded_rel_paths: set[str] = set()

        for rec in records:
            image_id = str(rec.get("image_id", "<unknown>"))
            rel_path = str(rec.get("relative_path", "")).strip()
            species = str(rec.get("species", "")).strip().lower()
            domain = str(rec.get("domain", "")).strip().lower()
            status = str(rec.get("status", "")).strip().lower()

            if not rel_path or not species or not domain:
                incomplete_records.append(image_id)
            else:
                recorded_rel_paths.add(Path(rel_path).as_posix())

            if species not in allowed_species:
                invalid_species.append(f"{image_id}: '{species}'")

            # Never assume unknown illumination is day or night.
            if domain not in allowed_domains:
                invalid_domains.append(f"{image_id}: '{domain}'")

            if status and status != "downloaded":
                incomplete_records.append(f"{image_id} (status={status})")

        missing_metadata_files: list[str] = []
        if require_metadata and image_files is not None and project_root is not None:
            for img_path in image_files:
                try:
                    rel = img_path.resolve().relative_to(project_root.resolve()).as_posix()
                except ValueError:
                    rel = img_path.as_posix()
                if rel not in recorded_rel_paths:
                    missing_metadata_files.append(rel)

        is_valid = (
            not invalid_species
            and not invalid_domains
            and not incomplete_records
            and not missing_metadata_files
        )
        return MetadataValidationResult(
            valid=is_valid,
            total_records=len(records),
            invalid_species=invalid_species,
            invalid_domains=invalid_domains,
            missing_metadata_files=missing_metadata_files,
            incomplete_records=incomplete_records,
        )
