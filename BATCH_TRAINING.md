# Batch Training Guide

## Overview

Train multiple dataset-model combinations automatically using the batch training system.

---

## Quick Start

### 1. Configure Training Jobs

Edit `training_jobs.py` to specify which datasets to train with which models:

```python
TRAINING_JOBS = [
    ("transvert_femur", 50, "TransVert on Femur"),
    ("swinx2s_hip", 50, "SwinX2S on Hip"),
    ("swinx2s_verse19", 100, "SwinX2S on Verse19"),
]
```

### 2. Run Batch Training

```bash
python train_batch.py
```

The script will:
1. Show all jobs to be run
2. Ask for confirmation
3. Train each model sequentially
4. Show summary at the end

---

## Training Jobs Configuration

### Format

```python
(config_name, epochs, description)
```

- **config_name:** Configuration to use (e.g., "swinx2s_femur")
- **epochs:** Number of training epochs
- **description:** Human-readable description

### Available Configurations

**SwinX2S:**
- `swinx2s_femur`
- `swinx2s_hip`
- `swinx2s_rib`
- `swinx2s_verse19`
- `swinx2s_verse20`
- `swinx2s_ctpelvic`

**TransVert:**
- `transvert_femur`
- `transvert_hip`
- `transvert_rib`
- `transvert_verse19`
- `transvert_verse20`
- `transvert_ctpelvic`

---

## Recommended Combinations

### Default (Balanced)

```python
TRAINING_JOBS = [
    ("transvert_femur", 50, "TransVert on Femur (fast)"),
    ("swinx2s_hip", 50, "SwinX2S on Hip (complex joints)"),
    ("transvert_rib", 50, "TransVert on Rib (efficient)"),
    ("swinx2s_verse19", 100, "SwinX2S on Verse19 (largest dataset)"),
    ("transvert_verse20", 50, "TransVert on Verse20 (validation)"),
    ("swinx2s_ctpelvic", 50, "SwinX2S on CTPelvic (complex anatomy)"),
]
```

**Why these combinations?**
- **TransVert for Femur:** Faster, sufficient for simple bone
- **SwinX2S for Hip:** Better for complex joint structures
- **TransVert for Rib:** Efficient for large structures
- **SwinX2S for Verse19:** Largest dataset needs more capacity
- **TransVert for Verse20:** Small validation set
- **SwinX2S for CTPelvic:** Complex pelvic anatomy

### All SwinX2S (Maximum Accuracy)

```python
TRAINING_JOBS = [
    ("swinx2s_femur", 50, "SwinX2S on Femur"),
    ("swinx2s_hip", 50, "SwinX2S on Hip"),
    ("swinx2s_rib", 50, "SwinX2S on Rib"),
    ("swinx2s_verse19", 100, "SwinX2S on Verse19"),
    ("swinx2s_verse20", 50, "SwinX2S on Verse20"),
    ("swinx2s_ctpelvic", 50, "SwinX2S on CTPelvic"),
]
```

**Use when:** You want maximum accuracy and have GPU resources

### All TransVert (Fast Training)

```python
TRAINING_JOBS = [
    ("transvert_femur", 50, "TransVert on Femur"),
    ("transvert_hip", 50, "TransVert on Hip"),
    ("transvert_rib", 50, "TransVert on Rib"),
    ("transvert_verse19", 100, "TransVert on Verse19"),
    ("transvert_verse20", 50, "TransVert on Verse20"),
    ("transvert_ctpelvic", 50, "TransVert on CTPelvic"),
]
```

**Use when:** You want faster training or have limited GPU memory

### Quick Test (5 epochs each)

```python
TRAINING_JOBS = [
    ("transvert_femur", 5, "Quick test - Femur"),
    ("swinx2s_hip", 5, "Quick test - Hip"),
    ("transvert_verse19", 5, "Quick test - Verse19"),
]
```

**Use when:** Testing the pipeline before full training

---

## Usage Examples

### Example 1: Run Default Configuration

```bash
python train_batch.py
```

Output:
```
================================================================================
🎯 Batch Training Script
================================================================================

Total jobs: 6

Jobs to run:
  1. TransVert on Femur (transvert_femur, 50 epochs)
  2. SwinX2S on Hip (swinx2s_hip, 50 epochs)
  ...

Proceed with all training jobs? (yes/no): yes
```

### Example 2: Custom Configuration

Edit `training_jobs.py`:
```python
TRAINING_JOBS = [
    ("swinx2s_femur", 100, "Long training on Femur"),
    ("transvert_hip", 30, "Quick training on Hip"),
]
```

Then run:
```bash
python train_batch.py
```

### Example 3: Single Dataset, Both Models

```python
TRAINING_JOBS = [
    ("swinx2s_femur", 50, "SwinX2S on Femur"),
    ("transvert_femur", 50, "TransVert on Femur"),
]
```

Compare which model works better for Femur dataset.

---

## Features

### Automatic Job Management
- Runs jobs sequentially
- Shows progress for each job
- Tracks success/failure

### Error Handling
- Continues to next job if one fails
- Asks for confirmation before continuing
- Shows summary at the end

### Time Tracking
- Records start and end time
- Calculates total duration
- Shows per-job timing

### Summary Report
```
================================================================================
📊 BATCH TRAINING SUMMARY
================================================================================
Start time:  2024-01-15 10:00:00
End time:    2024-01-15 18:30:00
Duration:    8:30:00

Results:
  ✅ SUCCESS: TransVert on Femur
  ✅ SUCCESS: SwinX2S on Hip
  ❌ FAILED: TransVert on Rib
  ✅ SUCCESS: SwinX2S on Verse19

Total: 3/4 jobs completed successfully
================================================================================
```

---

## Advanced Usage

### Modify Epochs Per Dataset

```python
TRAINING_JOBS = [
    ("transvert_femur", 30, "Femur - quick"),
    ("swinx2s_verse19", 200, "Verse19 - long training"),
    ("transvert_ctpelvic", 50, "CTPelvic - standard"),
]
```

### Train Only Specific Datasets

```python
# Only vertebrae datasets
TRAINING_JOBS = [
    ("swinx2s_verse19", 100, "Verse19"),
    ("transvert_verse20", 50, "Verse20"),
]
```

### Train with Different Hyperparameters

Modify `train_batch.py` to add custom arguments:

```python
cmd = [
    sys.executable,
    "train.py",
    "--config", config_name,
    "--epochs", str(epochs),
    "--lr", "5e-4",  # Custom learning rate
    "--batch_size", "2",  # Custom batch size
]
```

---

## Monitoring Training

### During Training
- Watch console output for progress
- Check W&B dashboard (if enabled)
- Monitor GPU usage with `nvidia-smi`

### After Training
- Check `saved_models/` for trained models
- Review summary report
- Compare results across datasets

---

## Tips

### For Long Training Sessions
1. Use `screen` or `tmux` on Linux
2. Run overnight or over weekend
3. Enable W&B for remote monitoring

### For Limited GPU Memory
1. Use TransVert instead of SwinX2S
2. Reduce number of simultaneous jobs
3. Train one at a time

### For Quick Iteration
1. Start with 5-10 epochs
2. Test on small datasets first (Femur, Verse20)
3. Increase epochs after validation

---

## Troubleshooting

### Job Fails Immediately
- Check dataset path in config
- Verify dataset structure
- Check GPU memory availability

### Out of Memory
- Reduce batch size in config
- Use TransVert instead of SwinX2S
- Train datasets one at a time

### Training Interrupted
- Script will ask to continue
- Already completed jobs are saved
- Can restart from failed job

---

## Example Workflows

### Workflow 1: Full Production Training
```python
TRAINING_JOBS = [
    ("swinx2s_femur", 100, "Femur - production"),
    ("swinx2s_hip", 100, "Hip - production"),
    ("swinx2s_rib", 100, "Rib - production"),
    ("swinx2s_verse19", 200, "Verse19 - production"),
    ("transvert_verse20", 50, "Verse20 - validation"),
    ("swinx2s_ctpelvic", 100, "CTPelvic - production"),
]
```

### Workflow 2: Quick Validation
```python
TRAINING_JOBS = [
    ("transvert_femur", 10, "Femur - validation"),
    ("transvert_hip", 10, "Hip - validation"),
    ("transvert_verse19", 10, "Verse19 - validation"),
]
```

### Workflow 3: Model Comparison
```python
TRAINING_JOBS = [
    ("swinx2s_femur", 50, "SwinX2S - Femur"),
    ("transvert_femur", 50, "TransVert - Femur"),
    ("swinx2s_hip", 50, "SwinX2S - Hip"),
    ("transvert_hip", 50, "TransVert - Hip"),
]
```

---

## Summary

✅ **Easy configuration** via `training_jobs.py`  
✅ **Automatic execution** of multiple jobs  
✅ **Error handling** and recovery  
✅ **Progress tracking** and summaries  
✅ **Flexible** - customize per dataset  

**Start training:**
```bash
python train_batch.py
```
