"""
Configuration registry – maps experiment names to TrainConfig instances.
Replaces the old 12-class hierarchy with a simple dictionary of configs.
"""
from __future__ import annotations

import os
from configs.base_config import TrainConfig


def _data_path(*parts: str) -> str:
    """Build an absolute dataset path relative to the project."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "datasets", *parts)


# ─── Preset configurations ──────────────────────────────────────────────────

_SWINX2S_DEFAULTS = dict(
    model_type="swinx2s",
    img_size=[64, 128, 128],
    in_channels=1,
    out_channels=1,
    feature_size=48,
    depths=(2, 2, 2, 2),
    num_heads=(2, 4, 6, 8),
    window_size=(8, 8),
    norm_name="batch",
    fusion_depths=(2, 2, 2, 2, 2, 2),
    spatial_dims=3,
)

_TRANSVERT_DEFAULTS = dict(
    model_type="transvert",
    img_size=[256, 256],
    in_channels=1,
    out_channels=1,
    mid_channels=32,
    intermediate_depth=16,
)


def _swinx2s(name: str, data_root: str, **overrides) -> TrainConfig:
    return TrainConfig(dataset_name=name, data_root=data_root, **{**_SWINX2S_DEFAULTS, **overrides})


def _transvert(name: str, data_root: str, **overrides) -> TrainConfig:
    return TrainConfig(dataset_name=name, data_root=data_root, **{**_TRANSVERT_DEFAULTS, **overrides})


CONFIG_REGISTRY: dict[str, TrainConfig] = {
    # SwinX2S
    "swinx2s_femur":    _swinx2s("femur",    _data_path("Total Segmentator", "Femur")),
    "swinx2s_hip":      _swinx2s("hip",      _data_path("Total Segmentator", "Hip")),
    "swinx2s_rib":      _swinx2s("rib",      _data_path("Total Segmentator", "Rib")),
    "swinx2s_verse19":  _swinx2s("verse19",  _data_path("Verse", "verse19")),
    "swinx2s_verse20":  _swinx2s("verse20",  _data_path("Verse", "verse20")),
    "swinx2s_ctpelvic": _swinx2s("ctpelvic", _data_path("ctpelvik")),
    # TransVert
    "transvert_femur":    _transvert("femur",    _data_path("Total Segmentator", "Femur")),
    "transvert_hip":      _transvert("hip",      _data_path("Total Segmentator", "Hip")),
    "transvert_rib":      _transvert("rib",      _data_path("Total Segmentator", "Rib")),
    "transvert_verse19":  _transvert("verse19",  _data_path("Verse", "verse19")),
    "transvert_verse20":  _transvert("verse20",  _data_path("Verse", "verse20")),
    "transvert_ctpelvic": _transvert("ctpelvic", _data_path("ctpelvik")),
}


def get_config(name: str) -> TrainConfig:
    """Retrieve a config by name, raising a clear error if not found."""
    if name not in CONFIG_REGISTRY:
        available = ", ".join(sorted(CONFIG_REGISTRY))
        raise ValueError(f"Unknown config '{name}'. Available: {available}")
    return CONFIG_REGISTRY[name]


def list_configs():
    """Print all available configurations to stdout."""
    sep = "=" * 70
    print(f"\n{sep}")
    print("  Available Configurations")
    print(sep)
    for key in sorted(CONFIG_REGISTRY):
        cfg = CONFIG_REGISTRY[key]
        print(f"  {key:<25s}  model={cfg.model_type}  dataset={cfg.dataset_name}")
    print(sep)
    print("  Usage: python train.py --config <config_name>")
    print(f"{sep}\n")
