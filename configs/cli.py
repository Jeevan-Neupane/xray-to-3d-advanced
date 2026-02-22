"""
Command-line interface for training configuration.
Parses arguments and applies overrides to a TrainConfig instance.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import fields

from configs.base_config import TrainConfig
from configs.registry import CONFIG_REGISTRY, list_configs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train X-Ray to 3D Bone Reconstruction Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python train.py --config swinx2s_femur
  python train.py --config transvert_hip --epochs 50
  python train.py --config swinx2s_verse19 --batch-size 2 --lr 5e-4
  python train.py --list-configs
""",
    )
    parser.add_argument("--config", type=str, help="Preset config name (e.g. swinx2s_femur)")
    parser.add_argument("--list-configs", action="store_true", help="Print configs and exit")

    # Training overrides
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--save-dir", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser


def parse_args_to_config() -> TrainConfig:
    """Parse CLI args and return a fully-resolved TrainConfig."""
    parser = build_parser()
    args = parser.parse_args()

    if args.list_configs:
        list_configs()
        raise SystemExit(0)

    if not args.config:
        parser.error("--config is required (use --list-configs to see options)")

    if args.config not in CONFIG_REGISTRY:
        available = ", ".join(sorted(CONFIG_REGISTRY))
        parser.error(f"Unknown config '{args.config}'. Available: {available}")

    cfg = copy.deepcopy(CONFIG_REGISTRY[args.config])

    # Apply CLI overrides
    if args.epochs is not None:
        cfg.num_epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.save_dir is not None:
        cfg.save_dir = args.save_dir
    if args.no_wandb:
        cfg.use_wandb = False
    if args.seed is not None:
        cfg.random_seed = args.seed
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    if args.device is not None:
        cfg.device = args.device

    return cfg
