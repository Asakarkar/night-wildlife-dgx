"""Image readability and dimension validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class ImageCheckResult:
    """Validation result for a single image file."""

    path: Path
    valid: bool
    width: int | None = None
    height: int | None = None
    mode: str | None = None
    error: str | None = None


def validate_image_file(
    path: Path,
    min_width: int = 64,
    min_height: int = 64,
    verify_headers: bool = True,
) -> ImageCheckResult:
    """Verify an image file is readable, non-corrupted, and meets minimum dimensions."""
    if not path.is_file():
        return ImageCheckResult(path=path, valid=False, error="File does not exist.")

    try:
        if verify_headers:
            with Image.open(path) as img:
                img.verify()

        with Image.open(path) as img:
            img.load()
            width, height = img.size
            mode = img.mode
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ImageCheckResult(path=path, valid=False, error=f"Corrupted or unreadable image: {exc}")

    if width < min_width or height < min_height:
        return ImageCheckResult(
            path=path,
            valid=False,
            width=width,
            height=height,
            mode=mode,
            error=f"Dimensions {width}x{height} below minimum {min_width}x{min_height}.",
        )

    return ImageCheckResult(
        path=path,
        valid=True,
        width=width,
        height=height,
        mode=mode,
    )


def validate_image_directory(
    directory: Path,
    valid_extensions: set[str],
    min_width: int = 64,
    min_height: int = 64,
    verify_headers: bool = True,
) -> list[ImageCheckResult]:
    """Recursively validate all image files under directory."""
    if not directory.is_dir():
        return []

    normalized_exts = {ext.lower() for ext in valid_extensions}
    results: list[ImageCheckResult] = []
    for item in sorted(directory.rglob("*")):
        if item.is_file() and item.suffix.lower() in normalized_exts:
            results.append(
                validate_image_file(
                    path=item,
                    min_width=min_width,
                    min_height=min_height,
                    verify_headers=verify_headers,
                )
            )
    return results
