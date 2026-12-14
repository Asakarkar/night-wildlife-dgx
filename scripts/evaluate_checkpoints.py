from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from src.models.cyclegan import CycleGAN
from src.utils.config import load_config


SPECIES = ["deer", "elephant", "leopard", "tiger", "wild_boar"]
EPOCHS = [100, 150, 190, 200]
SEED = 42


def load_candidates(manifest: Path, root: Path):
    groups = defaultdict(list)

    with manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["approved_domain"] != "day":
                continue
            if row["cluster_role"] not in {"unique", "representative"}:
                continue

            path = Path(row["processed_path"])
            if not path.is_absolute():
                path = root / path

            if path.is_file():
                groups[row["species"]].append({
                    "species": row["species"],
                    "path": path.resolve(),
                    "location": row.get("location", ""),
                    "seq_id": row.get("seq_id", ""),
                    "cluster": row.get("near_duplicate_cluster_id", ""),
                })

    return groups


def select_samples(groups, count=5):
    rng = random.Random(SEED)
    selected = []

    for species in SPECIES:
        candidates = list(groups.get(species, []))

        # Require a known cluster so selected images can be
        # checked for near-duplicate leakage.
        candidates = [
            item for item in candidates
            if item["cluster"]
        ]

        rng.shuffle(candidates)

        chosen = []
        used_clusters = set()
        used_locations = set()
        used_sequences = set()

        # First pass: maximize cluster, location and sequence diversity.
        for item in candidates:
            cluster = item["cluster"]
            location = item["location"]
            sequence = item["seq_id"]

            if cluster in used_clusters:
                continue
            if location and location in used_locations:
                continue
            if sequence and sequence in used_sequences:
                continue

            chosen.append(item)
            used_clusters.add(cluster)

            if location:
                used_locations.add(location)
            if sequence:
                used_sequences.add(sequence)

            if len(chosen) == count:
                break

        # Second pass: relax location/sequence constraints,
        # but NEVER relax the distinct-cluster requirement.
        if len(chosen) < count:
            for item in candidates:
                if item["cluster"] in used_clusters:
                    continue

                chosen.append(item)
                used_clusters.add(item["cluster"])

                if len(chosen) == count:
                    break

        if len(chosen) < count:
            raise RuntimeError(
                f"{species}: only {len(chosen)} distinct eligible "
                f"clusters available; need {count}. "
                "No duplicate-cluster fallback was used."
            )

        selected.extend(chosen)
        print(
            f"{species}: selected {len(chosen)} images "
            f"from {len(used_clusters)} distinct clusters"
        )

    return selected


def tensor_to_image(tensor):
    tensor = tensor.detach().float().cpu().clamp(-1, 1)
    tensor = ((tensor + 1.0) * 127.5).round().byte()
    array = tensor.permute(1, 2, 0).numpy()
    return Image.fromarray(array, mode="RGB")


def make_contact_sheet(records, output_path):
    thumb_w, thumb_h = 256, 256
    label_h = 28
    columns = 5
    rows = (len(records) + columns - 1) // columns

    sheet = Image.new(
        "RGB",
        (columns * thumb_w, rows * (thumb_h + label_h)),
        "white"
    )
    draw = ImageDraw.Draw(sheet)

    for index, record in enumerate(records):
        image = Image.open(record["output"]).convert("RGB")
        image.thumbnail((thumb_w, thumb_h))

        x = (index % columns) * thumb_w
        y = (index // columns) * (thumb_h + label_h)

        sheet.paste(image, (x, y + label_h))
        draw.text(
            (x + 5, y + 7),
            record["species"],
            fill="black"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=Path("checkpoints/full_200ep"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/checkpoint_evaluation"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    root = Path.cwd().resolve()
    config = load_config(
        config_dir=args.config_dir,
        project_root=root
    )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

    manifest = root / "datasets/processed/cyclegan/manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    groups = load_candidates(manifest, root)
    selected = select_samples(groups)

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = root / output_dir

    input_dir = output_dir / "selected_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Save exact input copies and a reproducible selection manifest.
    with (output_dir / "evaluation_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        fields = [
            "species", "input_path", "location",
            "seq_id", "cluster"
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for index, item in enumerate(selected):
            name = f"{item['species']}_{index + 1:02d}.png"
            input_copy = input_dir / name

            with Image.open(item["path"]) as im:
                im.convert("RGB").save(input_copy)

            writer.writerow({
                "species": item["species"],
                "input_path": str(item["path"]),
                "location": item["location"],
                "seq_id": item["seq_id"],
                "cluster": item["cluster"],
            })

    print(f"Selected {len(selected)} input images.")

    # Prepare deterministic input tensors once.
    tensors = []
    for item in selected:
        with Image.open(item["path"]) as im:
            im = im.convert("RGB").resize(
                (int(config.dataset["image"]["width"]),
                 int(config.dataset["image"]["height"])),
                Image.Resampling.BICUBIC
            )
            import numpy as np
            array = np.asarray(im, dtype=np.float32)
            array = (array / 127.5) - 1.0
            tensor = torch.from_numpy(
                array.transpose(2, 0, 1).copy()
            )
            tensors.append(tensor)

    all_records = {}

    for epoch in EPOCHS:
        checkpoint_path = (
            args.checkpoint_dir /
            f"cyclegan_epoch_{epoch:04d}.pth"
        )
        if not checkpoint_path.is_absolute():
            checkpoint_path = root / checkpoint_path

        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)

        print(f"\nEvaluating epoch {epoch}...")
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        model = CycleGAN.from_config(config, device=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        epoch_dir = output_dir / f"epoch_{epoch:04d}"
        epoch_dir.mkdir(parents=True, exist_ok=True)

        records = []

        with torch.inference_mode():
            for index, (item, tensor) in enumerate(zip(selected, tensors)):
                input_tensor = tensor.unsqueeze(0).to(device)
                generated = model.translate_day_to_night(input_tensor)
                image = tensor_to_image(generated[0])

                output_path = (
                    epoch_dir /
                    f"{item['species']}_{index + 1:02d}.png"
                )
                image.save(output_path)

                records.append({
                    "species": item["species"],
                    "input": str(item["path"]),
                    "output": str(output_path),
                })

        make_contact_sheet(
            records,
            output_dir / "comparison" /
            f"epoch_{epoch:04d}_contact_sheet.png"
        )
        all_records[epoch] = records

        del model, checkpoint
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"Saved {len(records)} outputs for epoch {epoch}.")

    # Combined CSV for all generated outputs.
    with (output_dir / "generated_outputs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "species", "input", "output"]
        )
        writer.writeheader()
        for epoch, records in all_records.items():
            for record in records:
                writer.writerow({"epoch": epoch, **record})

    print("\nEvaluation generation completed.")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
