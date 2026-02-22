# Training Commands Reference

Complete guide for training X-Ray to 3D Bone Reconstruction models with all available configurations.

## Quick Start

```bash
# Quick test (5 epochs)
python train.py --config swinx2s_femur --model_size tiny --epochs 5

# Recommended training
python train.py --config swinx2s_femur --model_size small --epochs 50

# Production training
python train.py --config swinx2s_verse19 --model_size large --epochs 300
```

## Model Sizes Overview

| Size | Parameters | FLOPs | GPU Memory | Speed/Epoch | Best For |
|------|-----------|-------|------------|-------------|----------|
| **Tiny** | 32M | 0.42T | 4-6 GB | 1-2 min | Prototyping, testing |
| **Small** | 130M | 3.35T | 8-10 GB | 3-5 min | Balanced performance |
| **Base** | 314M | 7.54T | 12-16 GB | 8-12 min | High accuracy |
| **Large** | 558M | 13.38T | 20-24 GB | 15-20 min | Maximum capacity |

## Dataset Information

| Dataset | Patients | Recommended Size | Recommended Epochs |
|---------|----------|------------------|-------------------|
| **Verse19** | 1,168 | Base/Large | 100-300 |
| **Femur** | 931 | Small/Base | 50-200 |
| **CTPelvic** | 677 | Base | 50-200 |
| **Rib** | 481 | Small/Base | 50-200 |
| **Hip** | 446 | Small/Base | 50-200 |
| **Verse20** | 133 | Tiny/Small | 50-100 |

---

## SwinX2S Training Commands

### Tiny (32M params - Fastest)

```bash
# Femur
python train.py --config swinx2s_femur --model_size tiny --epochs 50

# Hip
python train.py --config swinx2s_hip --model_size tiny --epochs 50

# Rib
python train.py --config swinx2s_rib --model_size tiny --epochs 50

# Verse19
python train.py --config swinx2s_verse19 --model_size tiny --epochs 100

# Verse20
python train.py --config swinx2s_verse20 --model_size tiny --epochs 50

# CTPelvic
python train.py --config swinx2s_ctpelvic --model_size tiny --epochs 50
```

### Small (130M params - Balanced)

```bash
# Femur
python train.py --config swinx2s_femur --model_size small --epochs 50

# Hip
python train.py --config swinx2s_hip --model_size small --epochs 50

# Rib
python train.py --config swinx2s_rib --model_size small --epochs 50

# Verse19
python train.py --config swinx2s_verse19 --model_size small --epochs 100

# Verse20
python train.py --config swinx2s_verse20 --model_size small --epochs 50

# CTPelvic
python train.py --config swinx2s_ctpelvic --model_size small --epochs 50
```

### Base (314M params - High Accuracy)

```bash
# Femur
python train.py --config swinx2s_femur --model_size base --epochs 50

# Hip
python train.py --config swinx2s_hip --model_size base --epochs 50

# Rib
python train.py --config swinx2s_rib --model_size base --epochs 50

# Verse19
python train.py --config swinx2s_verse19 --model_size base --epochs 100

# Verse20
python train.py --config swinx2s_verse20 --model_size base --epochs 50

# CTPelvic
python train.py --config swinx2s_ctpelvic --model_size base --epochs 50
```

### Large (558M params - Maximum Capacity)

```bash
# Femur
python train.py --config swinx2s_femur --model_size large --epochs 50

# Hip
python train.py --config swinx2s_hip --model_size large --epochs 50

# Rib
python train.py --config swinx2s_rib --model_size large --epochs 50

# Verse19
python train.py --config swinx2s_verse19 --model_size large --epochs 100

# Verse20
python train.py --config swinx2s_verse20 --model_size large --epochs 50

# CTPelvic
python train.py --config swinx2s_ctpelvic --model_size large --epochs 50
```

---

## TransVert Training Commands

Lightweight CNN-based alternative to SwinX2S:

```bash
# Femur
python train.py --config transvert_femur --epochs 50

# Hip
python train.py --config transvert_hip --epochs 50

# Rib
python train.py --config transvert_rib --epochs 50

# Verse19
python train.py --config transvert_verse19 --epochs 100

# Verse20
python train.py --config transvert_verse20 --epochs 50

# CTPelvic
python train.py --config transvert_ctpelvic --epochs 50
```

---

## Custom Training Examples

### Override Hyperparameters

```bash
# Custom batch size and learning rate
python train.py --config swinx2s_femur --model_size small --epochs 100 --batch_size 2 --lr 5e-4

# Disable W&B logging
python train.py --config swinx2s_hip --model_size base --epochs 50 --no_wandb

# Custom save directory
python train.py --config swinx2s_verse19 --model_size large --epochs 200 --save_dir ./experiments/verse19_large

# Set random seed for reproducibility
python train.py --config swinx2s_rib --model_size base --epochs 50 --seed 42
```

### Quick Testing (5 epochs)

```bash
python train.py --config swinx2s_femur --model_size tiny --epochs 5
python train.py --config swinx2s_hip --model_size small --epochs 5
python train.py --config transvert_verse19 --epochs 5
```

---

## Recommended Configurations

### Small Datasets (< 200 patients)

Use Tiny or Small models to avoid overfitting:

```bash
python train.py --config swinx2s_verse20 --model_size small --epochs 50
```

### Medium Datasets (200-600 patients)

Use Small or Base models:

```bash
python train.py --config swinx2s_hip --model_size base --epochs 50
python train.py --config swinx2s_rib --model_size base --epochs 50
```

### Large Datasets (> 600 patients)

Use Base or Large models:

```bash
python train.py --config swinx2s_verse19 --model_size large --epochs 100
python train.py --config swinx2s_femur --model_size base --epochs 50
python train.py --config swinx2s_ctpelvic --model_size base --epochs 50
```

---

## Model Comparison

Compare all model sizes on the same dataset:

```bash
# Femur comparison
python train.py --config swinx2s_femur --model_size tiny --epochs 50 --save_dir ./compare/femur_tiny
python train.py --config swinx2s_femur --model_size small --epochs 50 --save_dir ./compare/femur_small
python train.py --config swinx2s_femur --model_size base --epochs 50 --save_dir ./compare/femur_base
python train.py --config swinx2s_femur --model_size large --epochs 50 --save_dir ./compare/femur_large
```

---

## Production Training

Long training runs with optimized learning rates:

```bash
# Femur - Production
python train.py --config swinx2s_femur --model_size base --epochs 200 --lr 1e-4

# Hip - Production
python train.py --config swinx2s_hip --model_size base --epochs 200 --lr 1e-4

# Rib - Production
python train.py --config swinx2s_rib --model_size large --epochs 200 --lr 1e-4

# Verse19 - Production (largest dataset)
python train.py --config swinx2s_verse19 --model_size large --epochs 300 --lr 1e-4

# CTPelvic - Production
python train.py --config swinx2s_ctpelvic --model_size base --epochs 200 --lr 1e-4
```

---

## Available Command-Line Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--config` | str | Required | Configuration name (e.g., swinx2s_femur) |
| `--model_size` | str | small | Model size: tiny/small/base/large |
| `--epochs` | int | From config | Number of training epochs |
| `--batch_size` | int | From config | Batch size |
| `--lr` | float | From config | Learning rate |
| `--save_dir` | str | ./checkpoints | Directory to save models |
| `--no_wandb` | flag | False | Disable Weights & Biases logging |
| `--seed` | int | 42 | Random seed |

---

## Tips & Best Practices

1. **Start Small**: Begin with Tiny model and 5 epochs to validate your setup
2. **Monitor GPU Memory**: Use `nvidia-smi` to check memory usage
3. **Adjust Batch Size**: Reduce if you encounter OOM errors
4. **Learning Rate**: Start with 1e-4 for production runs
5. **Checkpointing**: Models are saved automatically to `--save_dir`
6. **W&B Logging**: Use `--no_wandb` if you don't have an account
7. **Reproducibility**: Set `--seed` for consistent results

---

## Troubleshooting

### Out of Memory (OOM)

```bash
# Reduce batch size
python train.py --config swinx2s_femur --model_size base --batch_size 1

# Use smaller model
python train.py --config swinx2s_femur --model_size small
```

### Slow Training

```bash
# Use smaller model size
python train.py --config swinx2s_verse19 --model_size small

# Reduce volume dimensions (edit config file)
```

### Poor Convergence

```bash
# Increase epochs
python train.py --config swinx2s_femur --model_size base --epochs 200

# Adjust learning rate
python train.py --config swinx2s_femur --model_size base --lr 5e-5
```

---

## See Also

- [TRAINING_GUIDE.md](TRAINING_GUIDE.md) - Complete training documentation
- [DATASET_ANALYSIS.md](DATASET_ANALYSIS.md) - Dataset statistics and analysis
- [configs/OPTIMIZED_CONFIGS.md](configs/OPTIMIZED_CONFIGS.md) - Configuration details
- [BATCH_TRAINING.md](BATCH_TRAINING.md) - Batch training system guide
