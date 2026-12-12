"""Species, day/night domain, and quota filters for selective dataset collection."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Iterable


class SpeciesFilter:
    """Normalizes and filters candidate species against configured target species."""

    def __init__(
        self,
        target_species: Iterable[str],
        aliases: dict[str, list[str]] | None = None,
    ) -> None:
        self.target_species = [s.strip().lower() for s in target_species]
        self._alias_to_canonical: dict[str, str] = {}
        for sp in self.target_species:
            self._alias_to_canonical[sp] = sp
            self._alias_to_canonical[sp.replace("_", " ")] = sp

        if aliases:
            for canonical, alias_list in aliases.items():
                canonical_norm = canonical.strip().lower()
                if canonical_norm not in self.target_species:
                    continue
                for alias in alias_list:
                    self._alias_to_canonical[alias.strip().lower()] = canonical_norm

    def match(self, raw_species: str) -> str | None:
        """Return canonical target species name, or None if not in target list."""
        cleaned = raw_species.strip().lower()
        if not cleaned:
            return None
        if cleaned in self._alias_to_canonical:
            return self._alias_to_canonical[cleaned]
        for alias, canonical in self._alias_to_canonical.items():
            if alias in cleaned:
                return canonical
        return None


class DomainFilter:
    """Strictly classifies day/night domain without assuming unknown illumination."""

    _TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})(?::\d{2})?\b")

    def __init__(
        self,
        selected_domains: Iterable[str] = ("day", "night"),
        day_keywords: Iterable[str] = ("day", "daytime", "diurnal", "daylight"),
        night_keywords: Iterable[str] = ("night", "nighttime", "nocturnal", "infrared", "ir", "thermal"),
    ) -> None:
        self.selected_domains = {d.strip().lower() for d in selected_domains}
        self.day_keywords = {k.strip().lower() for k in day_keywords}
        self.night_keywords = {k.strip().lower() for k in night_keywords}

    def classify(self, raw_domain: str) -> str | None:
        """Return 'day' or 'night' only when explicit evidence exists; otherwise None."""
        cleaned = raw_domain.strip().lower()
        if not cleaned or cleaned in {"unknown", "na", "n/a", "none", "null"}:
            return None

        tokens = set(re.split(r"[\s_\-,;/]+", cleaned))
        is_day = bool(tokens & self.day_keywords)
        is_night = bool(tokens & self.night_keywords)

        if is_day and not is_night:
            return "day" if "day" in self.selected_domains else None
        if is_night and not is_day:
            return "night" if "night" in self.selected_domains else None

        # Fallback: explicit 24-hour timestamp (e.g. "09:30:00" -> day, "22:15:00" -> night).
        # Ambiguous twilight hours (05, 06, 18, 19) are treated as unknown.
        match = self._TIME_RE.search(cleaned)
        if match:
            hour = int(match.group(1))
            if 7 <= hour <= 17 and "day" in self.selected_domains:
                return "day"
            if (hour >= 20 or hour <= 4) and "night" in self.selected_domains:
                return "night"

        return None


class QuotaTracker:
    """Tracks per-species-per-domain, per-domain, and total image quotas."""

    def __init__(
        self,
        per_species_per_domain: int = 200,
        per_domain: int = 1000,
        total_images: int = 2000,
    ) -> None:
        self.per_species_per_domain = per_species_per_domain
        self.per_domain = per_domain
        self.total_images = total_images
        self._counts: dict[tuple[str, str], int] = defaultdict(int)
        self._domain_counts: dict[str, int] = defaultdict(int)
        self._total: int = 0

    def seed_existing(self, domain: str, species: str, count: int) -> None:
        """Initialize counts with already-downloaded images for resumption."""
        self._counts[(domain, species)] += count
        self._domain_counts[domain] += count
        self._total += count

    def can_accept(self, domain: str, species: str) -> bool:
        """Return True if accepting one more (domain, species) image stays within limits."""
        if self._total >= self.total_images:
            return False
        if self._domain_counts[domain] >= self.per_domain:
            return False
        if self._counts[(domain, species)] >= self.per_species_per_domain:
            return False
        return True

    def record(self, domain: str, species: str) -> None:
        """Increment quota counters after a successful download or existing file match."""
        self._counts[(domain, species)] += 1
        self._domain_counts[domain] += 1
        self._total += 1
