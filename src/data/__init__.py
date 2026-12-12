"""Data loading, downloading, and validation utilities."""

from src.data.cyclegan_dataset import UnpairedCycleGANDataset, create_cyclegan_dataloader, preprocess_image
from src.data.dataset_report import DatasetAuditReport, generate_dataset_report, save_dataset_report
from src.data.duplicate_detector import DuplicateReport, compute_bytes_sha256, compute_file_sha256, detect_duplicates
from src.data.image_validator import ImageCheckResult, validate_image_directory, validate_image_file
from src.data.metadata_manager import ImageMetadataRecord, MetadataManager, MetadataValidationResult
from src.data.preprocessing import PreprocessingSummary, preprocess_curated_dataset
from src.data.validation import DatasetValidationReport, validate_dataset_directories

__all__ = [
    "DatasetAuditReport",
    "DatasetValidationReport",
    "DuplicateReport",
    "ImageCheckResult",
    "ImageMetadataRecord",
    "MetadataManager",
    "MetadataValidationResult",
    "PreprocessingSummary",
    "UnpairedCycleGANDataset",
    "compute_bytes_sha256",
    "compute_file_sha256",
    "create_cyclegan_dataloader",
    "detect_duplicates",
    "generate_dataset_report",
    "preprocess_curated_dataset",
    "preprocess_image",
    "save_dataset_report",
    "validate_dataset_directories",
    "validate_image_directory",
    "validate_image_file",
]
