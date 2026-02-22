"""
Dataclass-based configuration system.
All training parameters are defined here with sensible defaults.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Optional

import torch


@dataclass
class TrainConfig:
    """Complete training configuration using dataclass for type safety and immutability."""

    # ── Identifiers ──────────────────────────────────────────────────────────
    model_type: str = "swinx2s"          # "swinx2s" | "transvert"
    dataset_name: str = "femur"
    experiment_name: Optional[str] = None  # auto-generated if None

    # ── Paths ────────────────────────────────────────────────────────────────
    project_root: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_root: str = ""                  # set in __post_init__ or by registry
    save_dir: str = ""                   # set in __post_init__

    # ── Data ─────────────────────────────────────────────────────────────────
    img_size: List[int] = field(default_factory=lambda: [64, 128, 128])
    train_ratio: float = 0.7
    val_ratio: float = 0.2
    num_workers: int = 2
    random_seed: int = 42

    # ── SwinX2S architecture ─────────────────────────────────────────────────
    in_channels: int = 1
    out_channels: int = 1
    feature_size: int = 48
    depths: Tuple[int, ...] = (2, 2, 2, 2)
    num_heads: Tuple[int, ...] = (2, 4, 6, 8)
    window_size: Tuple[int, ...] = (8, 8)
    norm_name: str = "batch"
    fusion_depths: Tuple[int, ...] = (2, 2, 2, 2, 2, 2)
    spatial_dims: int = 3

    # ── TransVert architecture ───────────────────────────────────────────────
    mid_channels: int = 32
    intermediate_depth: int = 16

    # ── Training ─────────────────────────────────────────────────────────────
    batch_size: int = 1
    num_epochs: int = 20
    learning_rate: float = 1e-4
    grad_clip: float = 1.0
    patience: int = 10

    # ── Loss ─────────────────────────────────────────────────────────────────
    bce_weight: float = 0.5
    dice_weight: float = 0.5

    # ── Scheduler ────────────────────────────────────────────────────────────
    scheduler_factor: float = 0.5
    scheduler_patience: int = 5

    # ── Runtime ──────────────────────────────────────────────────────────────
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = torch.cuda.is_available()

    # ── Logging ──────────────────────────────────────────────────────────────
    use_wandb: bool = True
    wandb_project: str = "X-Ray-To-3D"

    # ── Inference helpers ────────────────────────────────────────────────────
    target_key: str = "vol"
    binary_thresh: float = 0.5

    def __post_init__(self):
        if not self.data_root:
            self.data_root = os.path.join(self.project_root, "datasets")
        if not self.save_dir:
            self.save_dir = os.path.join(self.project_root, "saved_models")
        if self.experiment_name is None:
            self.experiment_name = f"{self.model_type}_{self.dataset_name}"

    # ── Derived properties ───────────────────────────────────────────────────

    @property
    def img_size_2d(self) -> Tuple[int, int]:
        """2D spatial dimensions for X-ray inputs."""
        if self.model_type == "swinx2s":
            return tuple(self.img_size[1:])
        return tuple(self.img_size)

    @property
    def img_size_3d(self) -> Tuple[int, int, int]:
        """3D volume dimensions for reconstruction targets."""
        if self.model_type == "swinx2s":
            return tuple(self.img_size)
        return (self.intermediate_depth * 4, self.img_size[0], self.img_size[1])

    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.save_dir, f"{self.experiment_name}_best.pth")

    # ── Utilities ────────────────────────────────────────────────────────────

    def create_dirs(self):
        os.makedirs(self.save_dir, exist_ok=True)

    def to_dict(self) -> dict:
        return asdict(self)

    def print_summary(self):
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"  Configuration: {self.experiment_name}")
        print(sep)
        print(f"  Model Type      : {self.model_type}")
        print(f"  Dataset         : {self.dataset_name}")
        print(f"  Data Root       : {self.data_root}")
        print(f"  Save Dir        : {self.save_dir}")
        print(f"  Image Size      : {self.img_size}")
        print(f"  Batch Size      : {self.batch_size}")
        print(f"  Epochs          : {self.num_epochs}")
        print(f"  Learning Rate   : {self.learning_rate}")
        print(f"  Device          : {self.device.upper()}")
        if torch.cuda.is_available():
            print(f"  GPU             : {torch.cuda.get_device_name(0)}")
            mem_gb = torch.cuda.get_device_properties(0).total_mem / 1e9
            print(f"  GPU Memory      : {mem_gb:.2f} GB")
        print(sep + "\n")
