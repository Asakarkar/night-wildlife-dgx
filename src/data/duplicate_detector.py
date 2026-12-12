"""Content-hash duplicate image detection utilities."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass
class DuplicateReport:
    """Summary of duplicate detection across a collection of files."""

    total_files: int
    unique_files: int
    duplicate_groups: dict[str, list[Path]] = field(default_factory=dict)
    duplicate_count: int = 0


def compute_file_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_bytes_sha256(data: bytes) -> str:
    """Compute SHA-256 hex digest of an in-memory byte buffer."""
    return hashlib.sha256(data).hexdigest()


def detect_duplicates(paths: Iterable[Path]) -> DuplicateReport:
    """Identify duplicate files based on SHA-256 content hashes."""
    hash_to_paths: dict[str, list[Path]] = defaultdict(list)
    total = 0

    for path in paths:
        if not path.is_file():
            continue
        total += 1
        file_hash = compute_file_sha256(path)
        hash_to_paths[file_hash].append(path)

    duplicate_groups = {
        file_hash: group for file_hash, group in hash_to_paths.items() if len(group) > 1
    }
    duplicate_count = sum(len(group) - 1 for group in duplicate_groups.values())

    return DuplicateReport(
        total_files=total,
        unique_files=len(hash_to_paths),
        duplicate_groups=duplicate_groups,
        duplicate_count=duplicate_count,
    )
