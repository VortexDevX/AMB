"""Explicit overfit-training smoke CLI.

Importing this module is side-effect free so pytest collection never loads data,
starts training, or writes checkpoints.
"""

import argparse
import sys
from pathlib import Path
from typing import Sequence

project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root / "src"))

import torch

from amb.data import AMBDataset
from amb.models import BuilderTransformer
from amb.training.train import train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Overfit a small AMB model against an explicitly selected dataset."
    )
    parser.add_argument(
        "--schematic-dir",
        type=Path,
        required=True,
        help="Directory containing the schematics to train against.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=project_root / "checkpoints" / "overfit_test",
    )
    parser.add_argument("--max-size", type=int, default=16)
    parser.add_argument("--max-structures", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--augment-rotations", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.schematic_dir.is_dir():
        parser.error(f"schematic directory not found: {args.schematic_dir}")
    if min(args.max_size, args.max_structures, args.batch_size, args.epochs) < 1:
        parser.error("size, structure, batch, and epoch values must be positive")
    if args.learning_rate <= 0:
        parser.error("learning rate must be positive")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        print("CUDA unavailable; falling back to CPU.", file=sys.stderr)
        device = "cpu"

    dataset = AMBDataset(
        schematic_dir=str(args.schematic_dir),
        max_size=args.max_size,
        max_structures=args.max_structures,
        augment_rotations=args.augment_rotations,
        cache_samples=True,
    )
    if len(dataset) == 0:
        raise RuntimeError("dataset produced no training samples")

    print(f"Samples: {len(dataset)}")
    print(f"Device: {device}")
    model = BuilderTransformer(max_size=args.max_size, d_model=128, n_layers=4)
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True
    )
    train(
        model=model,
        train_loader=train_loader,
        val_loader=None,
        epochs=args.epochs,
        lr=args.learning_rate,
        checkpoint_dir=str(args.checkpoint_dir),
        device=device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
