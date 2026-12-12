"""Dataset source definitions and metadata inspection adapters."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.utils.exceptions import DatasetValidationError


@dataclass(frozen=True)
class DatasetSourceConfig:
    """Configuration for a single dataset source."""

    name: str
    source_type: str
    enabled: bool = False
    selective_download: bool = True
    requires_full_archive: bool = False
    api_url: str = ""
    manifest_path: str = ""
    description: str = ""


@dataclass(frozen=True)
class CandidateImage:
    """Metadata-inspected image candidate prior to selective download."""

    image_id: str
    url: str
    species_raw: str
    domain_raw: str
    source_name: str
    license: str = ""
    extension: str = ".jpg"
    raw_metadata: dict[str, Any] = field(default_factory=dict)


def parse_sources_config(sources_cfg: list[dict[str, Any]]) -> list[DatasetSourceConfig]:
    """Parse source entries from dataset.yaml."""
    parsed: list[DatasetSourceConfig] = []
    for entry in sources_cfg:
        parsed.append(
            DatasetSourceConfig(
                name=str(entry.get("name", "unnamed_source")),
                source_type=str(entry.get("type", "unknown")),
                enabled=bool(entry.get("enabled", False)),
                selective_download=bool(entry.get("selective_download", False)),
                requires_full_archive=bool(entry.get("requires_full_archive", False)),
                api_url=str(entry.get("api_url", "")),
                manifest_path=str(entry.get("manifest_path", "")),
                description=str(entry.get("description", "")),
            )
        )
    return parsed


def _infer_extension(url: str, default: str = ".jpg") -> str:
    clean = url.split("?", 1)[0].split("#", 1)[0]
    suffix = Path(clean).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        return suffix
    return default


class MetadataManifestSource:
    """Inspects a local JSON, JSONL, or CSV metadata file for individual image URLs."""

    def __init__(self, source_cfg: DatasetSourceConfig, project_root: Path) -> None:
        self.source_cfg = source_cfg
        self.project_root = project_root

    def inspect_metadata(self) -> list[CandidateImage]:
        """Load candidate image metadata from a local manifest without downloading images."""
        if not self.source_cfg.manifest_path:
            return []

        path = Path(self.source_cfg.manifest_path)
        if not path.is_absolute():
            path = (self.project_root / path).resolve()

        if not path.is_file():
            raise DatasetValidationError(
                f"Metadata manifest file not found for source '{self.source_cfg.name}': {path}"
            )

        suffix = path.suffix.lower()
        rows: list[dict[str, Any]]
        if suffix == ".json":
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            rows = data if isinstance(data, list) else data.get("records", data.get("images", []))
        elif suffix == ".jsonl":
            rows = []
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if stripped:
                        rows.append(json.loads(stripped))
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        else:
            raise DatasetValidationError(
                f"Unsupported metadata manifest format '{suffix}' for {path}. Use .json, .jsonl, or .csv."
            )

        candidates: list[CandidateImage] = []
        for idx, row in enumerate(rows):
            url = str(row.get("url") or row.get("image_url") or "").strip()
            if not url:
                continue
            image_id = str(row.get("image_id") or row.get("id") or f"{self.source_cfg.name}_{idx}")
            species_raw = str(row.get("species") or row.get("label") or "").strip()
            domain_raw = str(
                row.get("domain") or row.get("illumination") or row.get("time_of_day") or ""
            ).strip()
            license_str = str(row.get("license", "")).strip()
            candidates.append(
                CandidateImage(
                    image_id=image_id,
                    url=url,
                    species_raw=species_raw,
                    domain_raw=domain_raw,
                    source_name=self.source_cfg.name,
                    license=license_str,
                    extension=_infer_extension(url),
                    raw_metadata=dict(row),
                )
            )
        return candidates


class GBIFOccurrenceSource:
    """Inspects GBIF Occurrence API metadata for individual media URLs."""

    def __init__(
        self,
        source_cfg: DatasetSourceConfig,
        user_agent: str = "night-wildlife-gan-downloader/1.0",
        timeout_seconds: int = 20,
    ) -> None:
        self.source_cfg = source_cfg
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds

    def inspect_species(self, query_name: str, limit: int = 50) -> list[CandidateImage]:
        """Query GBIF occurrence metadata for a single species without downloading images."""
        params = urlencode(
            {
                "q": query_name,
                "mediaType": "StillImage",
                "limit": limit,
            }
        )
        url = f"{self.source_cfg.api_url}?{params}"
        req = Request(url, headers={"User-Agent": self.user_agent})
        with urlopen(req, timeout=self.timeout_seconds) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        candidates: list[CandidateImage] = []
        for item in payload.get("results", []):
            occ_key = str(item.get("key", ""))
            species_raw = str(item.get("species") or item.get("vernacularName") or query_name)
            event_time = str(item.get("eventTime") or item.get("verbatimEventDate") or "")
            license_str = str(item.get("license", ""))
            for m_idx, media in enumerate(item.get("media", [])):
                img_url = str(media.get("identifier", "")).strip()
                if not img_url:
                    continue
                candidates.append(
                    CandidateImage(
                        image_id=f"gbif_{occ_key}_{m_idx}",
                        url=img_url,
                        species_raw=species_raw,
                        domain_raw=event_time,
                        source_name=self.source_cfg.name,
                        license=license_str,
                        extension=_infer_extension(img_url),
                        raw_metadata={"eventTime": event_time, "occurrenceKey": occ_key},
                    )
                )
        return candidates
