"""Selective dataset downloader with resumption, deduplication, retries, and manifest."""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image, UnidentifiedImageError

from src.data.downloader.filters import DomainFilter, QuotaTracker, SpeciesFilter
from src.data.downloader.sources import (
    CandidateImage,
    DatasetSourceConfig,
    GBIFOccurrenceSource,
    MetadataManifestSource,
    parse_sources_config,
)
from src.data.duplicate_detector import compute_bytes_sha256, compute_file_sha256
from src.data.metadata_manager import ImageMetadataRecord, MetadataManager
from src.utils.config import ProjectConfig


@dataclass
class DownloadStats:
    """Summary statistics from a selective download run."""

    inspected: int = 0
    filtered_species: int = 0
    filtered_domain: int = 0
    filtered_quota: int = 0
    skipped_existing: int = 0
    skipped_duplicate: int = 0
    downloaded: int = 0
    failed: int = 0
    archive_only_sources: list[str] = field(default_factory=list)


class SelectiveDownloader:
    """Selectively downloads only species- and domain-matched wildlife images."""

    _RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        config: ProjectConfig,
        logger: logging.Logger | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("night_wildlife_gan")
        self.progress_callback = progress_callback

        ds = config.dataset
        self.paths_cfg = ds["paths"]
        self.download_cfg = ds.get("download", {})
        self.targets_cfg = ds.get("targets", {})
        self.species_cfg = ds.get("species", {})
        self.domains_cfg = ds.get("domains", {})
        self.image_cfg = ds["image"]

        self.species_filter = SpeciesFilter(
            target_species=self.species_cfg.get("targets", []),
            aliases=self.species_cfg.get("aliases", {}),
        )
        self.domain_filter = DomainFilter(
            selected_domains=self.domains_cfg.get("selected", ["day", "night"]),
            day_keywords=self.domains_cfg.get("day_keywords", ["day", "daytime"]),
            night_keywords=self.domains_cfg.get("night_keywords", ["night", "nighttime"]),
        )

        manifests_dir = self.config.resolve_path(self.paths_cfg.get("manifests", "datasets/manifests"))
        manifest_name = str(self.download_cfg.get("manifest_filename", "download_manifest.json"))
        self.metadata_manager = MetadataManager(manifests_dir / manifest_name)

    def _collect_existing_hashes(self) -> set[str]:
        """Collect SHA-256 hashes of all existing images in raw day/night and evaluation dirs."""
        hashes: set[str] = set()
        valid_exts = {ext.lower() for ext in self.image_cfg["extensions"]}
        for key in ("raw_day", "raw_night", "evaluation_night"):
            if key not in self.paths_cfg:
                continue
            directory = self.config.resolve_path(self.paths_cfg[key])
            if not directory.is_dir():
                continue
            for item in directory.rglob("*"):
                if item.is_file() and item.suffix.lower() in valid_exts:
                    hashes.add(compute_file_sha256(item))
        return hashes

    def _build_quota_tracker(self) -> QuotaTracker:
        tracker = QuotaTracker(
            per_species_per_domain=int(self.targets_cfg.get("per_species_per_domain", 200)),
            per_domain=int(self.targets_cfg.get("per_domain", 1000)),
            total_images=int(self.targets_cfg.get("total_images", 2000)),
        )
        valid_exts = {ext.lower() for ext in self.image_cfg["extensions"]}
        for domain, path_key in (("day", "raw_day"), ("night", "raw_night")):
            base_dir = self.config.resolve_path(self.paths_cfg[path_key])
            for sp in self.species_filter.target_species:
                sp_dir = base_dir / sp
                if sp_dir.is_dir():
                    count = sum(
                        1
                        for item in sp_dir.iterdir()
                        if item.is_file() and item.suffix.lower() in valid_exts
                    )
                    if count > 0:
                        tracker.seed_existing(domain=domain, species=sp, count=count)
        return tracker

    def inspect_sources(
        self,
        sources_override: list[DatasetSourceConfig] | None = None,
    ) -> tuple[list[CandidateImage], list[str]]:
        """Inspect metadata from enabled selective sources and report archive-only sources."""
        sources = (
            sources_override
            if sources_override is not None
            else parse_sources_config(self.config.dataset.get("sources", []))
        )
        candidates: list[CandidateImage] = []
        archive_only: list[str] = []

        for src in sources:
            if src.requires_full_archive or not src.selective_download or src.source_type == "archive_only":
                archive_only.append(src.name)
                self.logger.info(
                    "Source '%s' requires a complete archive download and is excluded from selective download.",
                    src.name,
                )
                continue

            if not src.enabled:
                continue

            if src.source_type == "metadata_manifest":
                adapter = MetadataManifestSource(src, self.config.project_root)
                candidates.extend(adapter.inspect_metadata())
            elif src.source_type == "gbif_api":
                gbif = GBIFOccurrenceSource(
                    src,
                    user_agent=str(self.download_cfg.get("user_agent", "night-wildlife-gan-downloader/1.0")),
                    timeout_seconds=int(self.download_cfg.get("timeout_seconds", 20)),
                )
                per_sp_limit = int(self.targets_cfg.get("per_species_per_domain", 200))
                for sp in self.species_filter.target_species:
                    candidates.extend(gbif.inspect_species(sp, limit=per_sp_limit))

        return candidates, archive_only

    def _download_bytes_with_retry(self, url: str) -> bytes:
        timeout = int(self.download_cfg.get("timeout_seconds", 20))
        max_retries = int(self.download_cfg.get("max_retries", 3))
        backoff = float(self.download_cfg.get("backoff_factor", 1.5))
        user_agent = str(self.download_cfg.get("user_agent", "night-wildlife-gan-downloader/1.0"))

        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            req = Request(url, headers={"User-Agent": user_agent})
            try:
                with urlopen(req, timeout=timeout) as resp:
                    return resp.read()
            except HTTPError as exc:
                last_exc = exc
                if exc.code not in self._RETRYABLE_HTTP_CODES or attempt == max_retries:
                    raise
            except (URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt == max_retries:
                    raise

            sleep_sec = backoff * (2**attempt)
            time.sleep(min(sleep_sec, 10.0))

        assert last_exc is not None  # pragma: no cover
        raise last_exc

    def run(
        self,
        dry_run: bool = False,
        sources_override: list[DatasetSourceConfig] | None = None,
    ) -> DownloadStats:
        """Inspect metadata, filter by species/domain/quotas, and selectively download images."""
        candidates, archive_only = self.inspect_sources(sources_override=sources_override)
        stats = DownloadStats(inspected=len(candidates), archive_only_sources=archive_only)

        quota = self._build_quota_tracker()
        existing_manifest = self.metadata_manager.load()
        records_by_id: dict[str, ImageMetadataRecord] = {}
        for rec in existing_manifest.get("records", []):
            records_by_id[str(rec["image_id"])] = ImageMetadataRecord(**rec)

        resume_enabled = bool(self.download_cfg.get("resume", True))
        dedup_enabled = bool(self.download_cfg.get("deduplicate", True))
        rate_delay = float(self.download_cfg.get("rate_limit_delay_seconds", 0.0))
        known_hashes = self._collect_existing_hashes() if dedup_enabled else set()

        filtered: list[tuple[CandidateImage, str, str]] = []
        for cand in candidates:
            species = self.species_filter.match(cand.species_raw)
            if species is None:
                stats.filtered_species += 1
                continue

            domain = self.domain_filter.classify(cand.domain_raw)
            if domain is None:
                stats.filtered_domain += 1
                continue

            if not quota.can_accept(domain=domain, species=species):
                stats.filtered_quota += 1
                continue

            filtered.append((cand, domain, species))
            quota.record(domain=domain, species=species)

        if dry_run:
            self.logger.info(
                "Dry-run complete: inspected=%d, matched=%d, filtered_species=%d, filtered_domain=%d, filtered_quota=%d",
                stats.inspected,
                len(filtered),
                stats.filtered_species,
                stats.filtered_domain,
                stats.filtered_quota,
            )
            return stats

        total_to_process = len(filtered)
        failed_records: list[dict[str, str]] = []
        for idx, (cand, domain, species) in enumerate(filtered, start=1):
            domain_key = "raw_day" if domain == "day" else "raw_night"
            target_dir = self.config.resolve_path(self.paths_cfg[domain_key]) / species
            target_dir.mkdir(parents=True, exist_ok=True)
            safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in cand.image_id)
            target_path = target_dir / f"{safe_id}{cand.extension}"

            if resume_enabled and target_path.is_file():
                stats.skipped_existing += 1
                if self.progress_callback:
                    self.progress_callback(idx, total_to_process, f"skipped_existing:{target_path.name}")
                continue

            try:
                data = self._download_bytes_with_retry(cand.url)
                with Image.open(BytesIO(data)) as img:
                    img.verify()
                with Image.open(BytesIO(data)) as img:
                    width, height = img.size

                sha256 = compute_bytes_sha256(data)
                if dedup_enabled and sha256 in known_hashes:
                    stats.skipped_duplicate += 1
                    continue

                part_path = target_path.with_suffix(target_path.suffix + ".part")
                part_path.write_bytes(data)
                part_path.replace(target_path)
                known_hashes.add(sha256)

                rel_path = target_path.resolve().relative_to(self.config.project_root.resolve()).as_posix()
                preserved_meta = dict(cand.raw_metadata)
                preserved_meta.setdefault("classification_basis", "provisional_timestamp")
                records_by_id[cand.image_id] = ImageMetadataRecord(
                    image_id=cand.image_id,
                    relative_path=rel_path,
                    species=species,
                    domain=domain,
                    source_name=cand.source_name,
                    source_url=cand.url,
                    sha256=sha256,
                    width=width,
                    height=height,
                    license=cand.license,
                    status="downloaded",
                    metadata=preserved_meta,
                )
                stats.downloaded += 1
                if self.progress_callback:
                    self.progress_callback(idx, total_to_process, f"downloaded:{target_path.name}")

                if rate_delay > 0:
                    time.sleep(rate_delay)
            except (HTTPError, URLError, TimeoutError, OSError, UnidentifiedImageError, ValueError) as exc:
                stats.failed += 1
                failed_records.append(
                    {
                        "image_id": cand.image_id,
                        "url": cand.url,
                        "species": species,
                        "domain": domain,
                        "reason": str(exc),
                    }
                )
                self.logger.warning("Failed downloading %s (%s): %s", cand.image_id, cand.url, exc)

        summary_payload = asdict(stats)
        summary_payload["failed_records"] = failed_records
        self.metadata_manager.save(
            records=list(records_by_id.values()),
            summary=summary_payload,
        )
        return stats
