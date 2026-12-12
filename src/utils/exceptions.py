"""Custom exceptions for night-wildlife-gan."""


class NightWildlifeGANError(Exception):
    """Base exception for all night-wildlife-gan errors."""


class ConfigurationError(NightWildlifeGANError):
    """Raised when configuration files are missing, malformed, or invalid."""


class DatasetValidationError(NightWildlifeGANError):
    """Raised when dataset directories or contents fail validation."""


class DeviceError(NightWildlifeGANError):
    """Raised when the requested compute device is invalid or unavailable."""
