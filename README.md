# night-wildlife-gan

GAN-based framework using **CycleGAN** exclusively for realistic day-to-night wildlife image translation.

## Project Scope & Architecture Constraint

- **Model**: Standard CycleGAN architecture only (unpaired Day ↔ Night image-to-image translation).
- **Current Milestone**: Project initialization, configuration system, logging, device detection, dataset directory validation, and test suite.

## Directory Structure

```text
night-wildlife-gan/
├── configs/           # YAML configuration files (dataset, model, training)
├── datasets/
│   ├── raw/
│   │   ├── day/       # Place raw daytime wildlife images here
│   │   └── night/     # Place raw nighttime wildlife images here
│   ├── processed/     # Preprocessed datasets
│   ├── synthetic/     # Generated nighttime wildlife images
│   └── combined/      # Combined real + synthetic datasets
├── src/
│   ├── data/          # Dataset validation and data utilities
│   ├── models/        # CycleGAN architecture (upcoming milestone)
│   ├── training/      # Training loop (upcoming milestone)
│   ├── generation/    # Inference / translation pipeline
│   ├── quality/       # Synthetic image quality evaluation
│   ├── integration/   # Dataset merging and formatting
│   ├── detection/     # Downstream wildlife detection
│   ├── evaluation/    # Quantitative evaluation metrics
│   └── utils/         # Config loader, logging, device detection, exceptions
├── experiments/       # Experiment tracking artifacts
├── checkpoints/       # Saved model checkpoints
├── outputs/           # Visual outputs and samples
├── logs/              # Runtime logs
├── tests/             # Unit tests (pytest)
├── main.py            # CLI entry point
├── requirements.txt   # Python dependencies
└── README.md
```

## Environment Setup

Target environment: **Python 3.11+** (tested locally on Windows CPU and designed for Linux CUDA / NVIDIA DGX B200).

1. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **Linux (DGX B200 / Ubuntu):**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   > On CUDA systems (such as NVIDIA DGX B200), install the matching CUDA-enabled PyTorch build if not already provided by your container/environment.

## Configuration

All parameters are centralized in YAML files under `configs/`:

- `configs/dataset.yaml`: Dataset paths, image resolution (`height`, `width`, `channels`), allowed extensions, DataLoader settings, and validation thresholds.
- `configs/model.yaml`: Standard CycleGAN generator/discriminator parameters and weight initialization settings.
- `configs/training.yaml`: Device preference (`auto`, `cuda`, `cpu`), GPU IDs, batch size, epochs, optimizer learning rate, loss weights (`gan`, `cycle_a`, `cycle_b`, `identity`), checkpointing, and logging.

## Usage

Validate project configuration, compute device detection, and dataset directories:

```bash
python main.py --mode validate
```

To require at least one image in both `datasets/raw/day` and `datasets/raw/night`:

```bash
python main.py --mode validate --strict-data
```

## Running Tests

```bash
pytest
```
