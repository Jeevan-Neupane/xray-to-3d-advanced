# Configuration System Guide

## Overview

This project uses a flexible configuration system that allows you to train different models (SwinX2S, TransVert) on different datasets from the command line.

## Available Configurations

### SwinX2S Configurations
- `swinx2s_femur` - Train SwinX2S on Femur dataset
- `swinx2s_hip` - Train SwinX2S on Hip dataset
- `swinx2s_rib` - Train SwinX2S on Rib dataset
- `swinx2s_verse19` - Train SwinX2S on Verse19 dataset
- `swinx2s_verse20` - Train SwinX2S on Verse20 dataset
- `swinx2s_ctpelvic` - Train SwinX2S on CTPelvic dataset

### TransVert Configurations
- `transvert_femur` - Train TransVert on Femur dataset
- `transvert_hip` - Train TransVert on Hip dataset
- `transvert_rib` - Train TransVert on Rib dataset
- `transvert_verse19` - Train TransVert on Verse19 dataset
- `transvert_verse20` - Train TransVert on Verse20 dataset
- `transvert_ctpelvic` - Train TransVert on CTPelvic dataset

---

## Command-Line Usage

### List All Configurations
```bash
python train.py --list_configs
```

### Basic Training
```bash
# Train SwinX2S on Femur dataset
python train.py --config swinx2s_femur

# Train TransVert on Hip dataset
python train.py --config transvert_hip
```

### Training with Custom Parameters
```bash
# Custom epochs
python train.py --config swinx2s_verse19 --epochs 50

# Custom batch size and learning rate
python train.py --config transvert_femur --batch_size 2 --lr 5e-4

# Disable Weights & Biases logging
python train.py --config swinx2s_hip --no_wandb

# Custom save directory
python train.py --config transvert_rib --save_dir ./my_models

# Custom random seed
python train.py --config swinx2s_femur --seed 123
```

### Combine Multiple Overrides
```bash
python train.py --config swinx2s_femur --epochs 100 --batch_size 4 --lr 1e-3 --no_wandb
```

---

## Using Batch Scripts (Windows)

### Quick Start Scripts
```bash
# Train SwinX2S on Femur
scripts\train_swinx2s_femur.bat

# Train TransVert on Hip
scripts\train_transvert_hip.bat
```

### Create Your Own Batch Script
Create a `.bat` file with:
```batch
@echo off
python train.py --config <your_config> --epochs 50
pause
```

---

## Configuration Structure

### File Organization
```
configs/
├── config.py           # All configuration classes
├── args_parser.py      # Command-line argument parser
└── README.md          # This file

scripts/
├── list_configs.py    # List all available configs
├── train_swinx2s_femur.bat
└── train_transvert_hip.bat
```

### Configuration Class Hierarchy
```
BaseConfig (common settings)
    ├── SwinX2S_Femur
    ├── SwinX2S_Hip
    ├── TransVert_Femur
    └── ...
```

---

## Adding New Configurations

### Step 1: Create Config Class
Edit `configs/config.py`:

```python
class SwinX2S_MyDataset(BaseConfig):
    """SwinX2S configuration for My Dataset"""
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "mydataset"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "MyDataset")
    
    # Model architecture
    IMG_SIZE = [64, 128, 128]
    IN_CHANNELS = 1
    OUT_CHANNELS = 1
    FEATURE_SIZE = 48
    DEPTHS = (2, 2, 2, 2)
    NUM_HEADS = (2, 4, 6, 8)
    WINDOW_SIZE = (8, 8)
    NORM_NAME = "batch"
    FUSION_DEPTHS = (2, 2, 2, 2, 2, 2)
    SPATIAL_DIMS = 3
```

### Step 2: Register Config
Add to `CONFIG_REGISTRY` in `config.py`:

```python
CONFIG_REGISTRY = {
    # ... existing configs ...
    "swinx2s_mydataset": SwinX2S_MyDataset,
}
```

### Step 3: Use New Config
```bash
python train.py --config swinx2s_mydataset
```

---

## Configuration Parameters

### Common Parameters (BaseConfig)
| Parameter | Default | Description |
|-----------|---------|-------------|
| `MODEL_TYPE` | - | Model architecture ("swinx2s" or "transvert") |
| `DATASET_NAME` | - | Dataset identifier |
| `DATA_ROOT` | - | Path to dataset directory |
| `BATCH_SIZE` | 1 | Training batch size |
| `NUM_EPOCHS` | 20 | Number of training epochs |
| `LEARNING_RATE` | 1e-4 | Initial learning rate |
| `GRAD_CLIP` | 1.0 | Gradient clipping threshold |
| `PATIENCE` | 10 | Early stopping patience |
| `BCE_WEIGHT` | 0.5 | Binary cross-entropy loss weight |
| `DICE_WEIGHT` | 0.5 | Dice loss weight |
| `TRAIN_RATIO` | 0.7 | Training data ratio |
| `VAL_RATIO` | 0.2 | Validation data ratio |
| `RANDOM_SEED` | 42 | Random seed for reproducibility |
| `USE_WANDB` | True | Enable Weights & Biases logging |
| `WANDB_PROJECT` | "X-Ray-To-3D" | W&B project name |

### SwinX2S Specific Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `IMG_SIZE` | [64, 128, 128] | 3D volume size [D, H, W] |
| `FEATURE_SIZE` | 48 | Base feature dimension |
| `DEPTHS` | (2, 2, 2, 2) | Swin Transformer depths |
| `NUM_HEADS` | (2, 4, 6, 8) | Attention heads per stage |
| `WINDOW_SIZE` | (8, 8) | Swin window size |
| `NORM_NAME` | "batch" | Normalization type |
| `FUSION_DEPTHS` | (2, 2, 2, 2, 2, 2) | Cross-attention depths |
| `SPATIAL_DIMS` | 3 | Spatial dimensions |

### TransVert Specific Parameters
| Parameter | Default | Description |
|-----------|---------|-------------|
| `IMG_SIZE` | [256, 256] | 2D input size [H, W] |
| `MID_CHANNELS` | 32 | Feature dimension |
| `INTERMEDIATE_DEPTH` | 16 | Target depth after expansion |

---

## Command-Line Arguments Reference

### Required Arguments
- `--config <name>` - Configuration name (required unless using --list_configs)

### Optional Arguments
- `--list_configs` - List all available configurations and exit
- `--epochs <int>` - Override number of epochs
- `--batch_size <int>` - Override batch size
- `--lr <float>` - Override learning rate
- `--save_dir <path>` - Override save directory
- `--no_wandb` - Disable Weights & Biases logging
- `--seed <int>` - Override random seed

---

## Examples

### Example 1: Quick Training
```bash
python train.py --config swinx2s_femur
```

### Example 2: Long Training Run
```bash
python train.py --config swinx2s_verse19 --epochs 200 --batch_size 2
```

### Example 3: Hyperparameter Tuning
```bash
# Try different learning rates
python train.py --config transvert_hip --lr 1e-3 --save_dir ./models/lr_1e-3
python train.py --config transvert_hip --lr 5e-4 --save_dir ./models/lr_5e-4
python train.py --config transvert_hip --lr 1e-4 --save_dir ./models/lr_1e-4
```

### Example 4: Reproducible Training
```bash
python train.py --config swinx2s_femur --seed 42 --no_wandb
```

### Example 5: Multi-Dataset Training
```bash
# Train on all datasets sequentially
python train.py --config swinx2s_femur --epochs 50
python train.py --config swinx2s_hip --epochs 50
python train.py --config swinx2s_rib --epochs 50
```

---

## Troubleshooting

### Issue: Config not found
**Error:** `Config 'xxx' not found`

**Solution:** Run `python train.py --list_configs` to see available options

### Issue: Dataset path not found
**Error:** `FileNotFoundError: Dataset directory not found`

**Solution:** Check `DATA_ROOT` in your config matches your actual dataset location

### Issue: Out of memory
**Error:** `CUDA out of memory`

**Solutions:**
- Reduce batch size: `--batch_size 1`
- Reduce image size in config
- Use gradient checkpointing
- Use mixed precision (enabled by default on GPU)

### Issue: Slow training
**Solutions:**
- Increase batch size if memory allows
- Use GPU instead of CPU
- Reduce model size (FEATURE_SIZE, DEPTHS)
- Use TransVert instead of SwinX2S (faster)

---

## Best Practices

1. **Start Small:** Begin with default settings before tuning
2. **Monitor Training:** Use W&B or TensorBoard to track metrics
3. **Save Checkpoints:** Models are saved automatically in `SAVE_DIR`
4. **Reproducibility:** Always set `--seed` for reproducible results
5. **Experiment Tracking:** Use descriptive `--save_dir` names for experiments
6. **Data Validation:** Verify dataset paths before long training runs

---

## Integration with Training Script

Your `train.py` should use the config system like this:

```python
from configs.args_parser import parse_args, apply_args_to_config
from configs.config import get_config

# Parse arguments
args = parse_args()

# Get config class
config_class = get_config(args.config)

# Apply command-line overrides
config = apply_args_to_config(config_class, args)

# Print configuration
config.print_config()

# Create directories
config.create_dirs()

# Use config in training
model = create_model(config)
trainer = Trainer(config)
trainer.train()
```

---

## Summary

✅ **12 pre-configured setups** (6 datasets × 2 models)  
✅ **Command-line flexibility** with argument overrides  
✅ **Easy to extend** with new datasets/models  
✅ **Batch scripts** for quick Windows training  
✅ **Reproducible** with seed control  
✅ **Well-documented** with examples  

Start training with:
```bash
python train.py --config swinx2s_femur
```
