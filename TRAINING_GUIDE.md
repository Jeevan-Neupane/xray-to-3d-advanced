# Training Guide - X-Ray to 3D Bone Reconstruction

Complete guide for training SwinX2S and TransVert models on bone datasets.

---

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Installation](#installation)
3. [Dataset Preparation](#dataset-preparation)
4. [Training Commands](#training-commands)
5. [Configuration](#configuration)
6. [Monitoring Training](#monitoring-training)
7. [Troubleshooting](#troubleshooting)

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare your dataset (see Dataset Preparation)

# 3. List available configurations
python train.py --list_configs

# 4. Start training
python train.py --config swinx2s_femur
```

---

## 📦 Installation

### Step 1: Clone Repository
```bash
git clone <repository-url>
cd X_Ray_To_3d_Bone_Reconstruction
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

**Expected Output:**
```
PyTorch: 2.x.x
CUDA Available: True  (or False if CPU-only)
```

---

## 📁 Dataset Preparation

### Required Directory Structure

```
datasets/
└── Total_Segmentator/
    └── Femur/
        ├── train/
        │   ├── p_0001/
        │   │   ├── x-ray/
        │   │   │   ├── femur_right-ap.png    # AP view (required)
        │   │   │   └── femur_right-lat.png   # Lateral view (required)
        │   │   └── ct-scan/
        │   │       └── femur_right_msk.nii.gz  # 3D volume (required)
        │   ├── p_0002/
        │   └── ...
        ├── val/    (optional - will auto-split if not provided)
        └── test/   (optional)
```

### File Naming Conventions

| File Type | Pattern | Example |
|-----------|---------|---------|
| AP X-ray | `*ap*.png` | `femur_right-ap.png` |
| Lateral X-ray | `*lat*.png` | `femur_right-lat.png` |
| CT Volume | `*.nii.gz` | `femur_right_msk.nii.gz` |

### Data Requirements

- **X-ray images:** Grayscale PNG (any resolution, will be resized)
- **CT volumes:** NIfTI format (`.nii` or `.nii.gz`)
- **Minimum samples:** 10+ for testing, 100+ for real training
- **Patient IDs:** Must start with `p_` (e.g., `p_0001`, `p_0042`)

### Verify Dataset

```bash
python scripts/list_configs.py
```

This will show if your dataset paths are correctly configured.

---

## 🎯 Training Commands

### Basic Training

#### Train SwinX2S on Femur Dataset
```bash
python train.py --config swinx2s_femur
```

#### Train TransVert on Hip Dataset
```bash
python train.py --config transvert_hip
```

### Training with Custom Parameters

#### Custom Epochs
```bash
python train.py --config swinx2s_femur --epochs 100
```

#### Custom Batch Size and Learning Rate
```bash
python train.py --config swinx2s_verse19 --batch_size 2 --lr 5e-4
```

#### Disable Weights & Biases Logging
```bash
python train.py --config transvert_rib --no_wandb
```

#### Custom Save Directory
```bash
python train.py --config swinx2s_hip --save_dir ./my_experiments/run_001
```

#### Multiple Overrides
```bash
python train.py --config swinx2s_femur \
    --epochs 200 \
    --batch_size 4 \
    --lr 1e-3 \
    --save_dir ./experiments/swinx2s_femur_v2 \
    --no_wandb
```

### Using Batch Scripts (Windows)

```bash
# Quick training with pre-configured scripts
scripts\train_swinx2s_femur.bat
scripts\train_transvert_hip.bat
```

---

## ⚙️ Configuration

### Available Configurations

Run to see all options:
```bash
python train.py --list_configs
```

**Output:**
```
🔹 SwinX2S Configs:
  - swinx2s_femur
  - swinx2s_hip
  - swinx2s_rib
  - swinx2s_verse19
  - swinx2s_verse20
  - swinx2s_ctpelvic

🔹 TransVert Configs:
  - transvert_femur
  - transvert_hip
  - transvert_rib
  - transvert_verse19
  - transvert_verse20
  - transvert_ctpelvic
```

### Configuration Parameters

Each config includes:

| Parameter | SwinX2S Default | TransVert Default | Description |
|-----------|----------------|-------------------|-------------|
| `IMG_SIZE` | [64, 128, 128] | [256, 256] | Input image size |
| `BATCH_SIZE` | 1 | 1 | Batch size |
| `NUM_EPOCHS` | 20 | 20 | Training epochs |
| `LEARNING_RATE` | 1e-4 | 1e-4 | Initial learning rate |
| `FEATURE_SIZE` | 48 | 32 (MID_CHANNELS) | Model capacity |

### Modifying Configurations

Edit `configs/config.py` to change defaults:

```python
class SwinX2S_Femur(BaseConfig):
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "femur"
    
    # Modify these
    IMG_SIZE = [64, 128, 128]
    BATCH_SIZE = 2  # Increase if you have GPU memory
    NUM_EPOCHS = 50
    LEARNING_RATE = 5e-4
```

### Adding New Dataset Configuration

```python
# In configs/config.py

class SwinX2S_MyDataset(BaseConfig):
    MODEL_TYPE = "swinx2s"
    DATASET_NAME = "mydataset"
    DATA_ROOT = os.path.join(BaseConfig.PROJECT_ROOT, "datasets", "MyDataset")
    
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

# Register it
CONFIG_REGISTRY = {
    # ... existing configs ...
    "swinx2s_mydataset": SwinX2S_MyDataset,
}
```

Then use:
```bash
python train.py --config swinx2s_mydataset
```

---

## 📊 Monitoring Training

### Console Output

Training progress is displayed in real-time:

```
======================================================================
⚙️  Configuration: SwinX2S_Femur
======================================================================
Model Type:      swinx2s
Dataset:         femur
Data Root:       C:\...\datasets\Total Segmentator\Femur
Batch Size:      1
Epochs:          20
Device:          CUDA
GPU:             NVIDIA GeForce RTX 3080
======================================================================

📊 Dataset Split:
   Total:  150
   Train:  105 (70%)
   Val:    30 (20%)
   Test:   15

🏗️  Creating SwinX2S model...
🔧 Model: 12,345,678 parameters (12.35M)

🚀 Starting training...

[Epoch 1/20] Train: 0.4523 | Val: 0.3891 | Dice: 0.6234 | LR: 1.00e-04
[Epoch 2/20] Train: 0.3876 | Val: 0.3456 | Dice: 0.6789 | LR: 1.00e-04
...
```

### Weights & Biases (W&B)

If enabled (default), training metrics are logged to W&B:

1. **First time setup:**
   ```bash
   wandb login
   ```

2. **View training:**
   - Go to https://wandb.ai
   - Find your project: "X-Ray-To-3D"
   - Monitor loss curves, Dice scores, learning rate

3. **Disable W&B:**
   ```bash
   python train.py --config swinx2s_femur --no_wandb
   ```

### Saved Models

Models are automatically saved to `saved_models/`:

```
saved_models/
├── swinx2s_femur_best.pth      # Best validation loss
├── transvert_hip_best.pth
└── ...
```

**Checkpoint contents:**
- Model weights
- Optimizer state
- Scheduler state
- Epoch number
- Best validation loss

---

## 🔧 Troubleshooting

### Issue 1: CUDA Out of Memory

**Error:**
```
RuntimeError: CUDA out of memory
```

**Solutions:**
```bash
# Reduce batch size
python train.py --config swinx2s_femur --batch_size 1

# Or reduce image size (edit config.py)
IMG_SIZE = [32, 64, 64]  # Smaller volume

# Or use TransVert (lighter model)
python train.py --config transvert_femur
```

### Issue 2: Dataset Not Found

**Error:**
```
❌ Error: Data directory '...' does not exist!
```

**Solutions:**
1. Check dataset path in `configs/config.py`
2. Verify folder structure matches expected layout
3. Ensure patient folders start with `p_`

### Issue 3: No Valid Samples

**Error:**
```
RuntimeError: No valid samples found under ...
```

**Causes:**
- Missing required files (AP, lateral, or CT)
- Incorrect file naming (must match `*ap*.png`, `*lat*.png`, `*.nii.gz`)
- Empty directories

**Solution:**
```bash
# Check your dataset structure
dir datasets\Total_Segmentator\Femur\train\p_0001\x-ray
dir datasets\Total_Segmentator\Femur\train\p_0001\ct-scan
```

### Issue 4: Slow Training

**Solutions:**
```bash
# Use GPU (check with)
python -c "import torch; print(torch.cuda.is_available())"

# Increase batch size if memory allows
python train.py --config swinx2s_femur --batch_size 4

# Use TransVert (faster than SwinX2S)
python train.py --config transvert_femur

# Reduce number of workers if CPU bottleneck
# Edit train.py: num_workers=0
```

### Issue 5: Poor Convergence

**Symptoms:**
- Loss not decreasing
- Dice score stays low (<0.3)

**Solutions:**
```bash
# Increase learning rate
python train.py --config swinx2s_femur --lr 5e-4

# Train longer
python train.py --config swinx2s_femur --epochs 100

# Check data quality
# - Verify X-rays and CT are aligned
# - Check for corrupted files
# - Ensure proper normalization
```

### Issue 6: Import Errors

**Error:**
```
ModuleNotFoundError: No module named 'nibabel'
```

**Solution:**
```bash
pip install -r requirements.txt
```

---

## 📈 Training Best Practices

### 1. Start Small
```bash
# Test with few epochs first
python train.py --config swinx2s_femur --epochs 5
```

### 2. Monitor Metrics
- Watch for overfitting (train loss << val loss)
- Dice score should increase over time
- Learning rate should decrease gradually

### 3. Use Checkpoints
- Best model is saved automatically
- Resume training from checkpoint if interrupted

### 4. Experiment Tracking
```bash
# Use descriptive save directories
python train.py --config swinx2s_femur \
    --save_dir ./experiments/femur_lr5e4_bs2 \
    --lr 5e-4 \
    --batch_size 2
```

### 5. Hyperparameter Tuning
```bash
# Try different learning rates
for lr in 1e-3 5e-4 1e-4; do
    python train.py --config swinx2s_femur \
        --lr $lr \
        --save_dir ./experiments/lr_$lr
done
```

---

## 🎓 Training Examples

### Example 1: Quick Test Run
```bash
python train.py --config transvert_femur --epochs 5 --no_wandb
```

### Example 2: Full Training with Monitoring
```bash
python train.py --config swinx2s_femur --epochs 100 --batch_size 2
```

### Example 3: Hyperparameter Search
```bash
# Learning rate sweep
python train.py --config swinx2s_femur --lr 1e-3 --save_dir ./exp/lr_1e3
python train.py --config swinx2s_femur --lr 5e-4 --save_dir ./exp/lr_5e4
python train.py --config swinx2s_femur --lr 1e-4 --save_dir ./exp/lr_1e4
```

### Example 4: Multi-Dataset Training
```bash
# Train on all bone types
python train.py --config swinx2s_femur --epochs 50
python train.py --config swinx2s_hip --epochs 50
python train.py --config swinx2s_rib --epochs 50
```

### Example 5: Reproducible Training
```bash
python train.py --config swinx2s_femur --seed 42 --epochs 100
```

---

## 📝 Training Checklist

Before starting training:

- [ ] Dataset prepared with correct structure
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] GPU available (check with `nvidia-smi` or `torch.cuda.is_available()`)
- [ ] Configuration selected (`python train.py --list_configs`)
- [ ] Sufficient disk space for checkpoints (~500MB per model)
- [ ] W&B account setup (if using logging)

During training:

- [ ] Monitor console output for errors
- [ ] Check W&B dashboard for metrics
- [ ] Verify loss is decreasing
- [ ] Watch for overfitting (val loss increasing)

After training:

- [ ] Best model saved in `saved_models/`
- [ ] Evaluate on test set
- [ ] Visualize predictions
- [ ] Document hyperparameters and results

---

## 🆘 Getting Help

1. **Check logs:** Review console output for error messages
2. **Verify dataset:** Ensure correct structure and file naming
3. **Test with small data:** Try with 5-10 samples first
4. **Check GPU:** Verify CUDA is available
5. **Review configs:** Ensure paths are correct in `configs/config.py`

---

## 📚 Additional Resources

- **Model Documentation:**
  - `models/swinX2S/README.md` - SwinX2S architecture guide
  - `models/README_TransVert.md` - TransVert architecture guide

- **Configuration Guide:**
  - `configs/README.md` - Complete configuration documentation

- **Loss Functions:**
  - `utils/losses.py` - DiceBCELoss implementation

---

## 🎯 Summary

**Quick training:**
```bash
python train.py --config swinx2s_femur
```

**Custom training:**
```bash
python train.py --config swinx2s_femur \
    --epochs 100 \
    --batch_size 2 \
    --lr 5e-4 \
    --save_dir ./my_experiment
```

**Monitor:** Check console output and W&B dashboard

**Results:** Find best model in `saved_models/`

Happy training! 🚀
