# Configuration Summary - Optimized for Dataset Dimensions

## Overview

All configurations have been optimized based on actual dataset analysis. Each config now uses dimensions tailored to the specific dataset characteristics.

---

## Optimized Configuration Table

### SwinX2S Configurations

| Dataset | IMG_SIZE | Batch | Feature | Window | Notes |
|---------|----------|-------|---------|--------|-------|
| **Femur** | [64, 128, 128] | 4 | 48 | (8, 8) | Small volumes (85³), fast training |
| **Hip** | [64, 128, 128] | 2 | 48 | (8, 8) | Medium volumes (192³), balanced |
| **Rib** | [64, 128, 128] | 2 | 64 | (8, 8) | Large volumes (213³), high capacity |
| **Verse19** | [64, 96, 96] | 2 | 48 | (6, 6) | Variable small (96³), adjusted window |
| **Verse20** | [64, 96, 96] | 2 | 48 | (6, 6) | Variable (104-147³), matches Verse19 |
| **CTPelvic** | [48, 96, 96] | 1 | 32 | (6, 6) | Very large (294-546³), memory optimized |

### TransVert Configurations

| Dataset | IMG_SIZE | Batch | MID_CH | INTER_DEPTH | Notes |
|---------|----------|-------|--------|-------------|-------|
| **Femur** | [128, 128] | 4 | 32 | 16 | Matches original X-ray (128²) |
| **Hip** | [288, 288] | 2 | 32 | 24 | Matches original X-ray (288²) |
| **Rib** | [320, 320] | 2 | 48 | 27 | Matches original X-ray (320²) |
| **Verse19** | [96, 96] | 4 | 32 | 12 | Matches original X-ray (96²) |
| **Verse20** | [96, 96] | 4 | 32 | 16 | Matches original X-ray (96²) |
| **CTPelvic** | [288, 288] | 1 | 24 | 32 | Matches original, reduced capacity |

---

## Key Optimization Decisions

### 1. Femur Dataset
**Original:** 85×85×85 CT, 128×128 X-ray

**SwinX2S:**
- `IMG_SIZE = [64, 128, 128]` - Slightly larger than original for better features
- `BATCH_SIZE = 4` - Small volumes allow larger batches
- `FEATURE_SIZE = 48` - Standard capacity

**TransVert:**
- `IMG_SIZE = [128, 128]` - Matches original X-ray resolution
- `BATCH_SIZE = 4` - Can handle more due to small size
- `INTERMEDIATE_DEPTH = 16` - Appropriate for 85³ volumes

**Memory:** ~2-3GB GPU

---

### 2. Hip Dataset
**Original:** 191-192³ CT, 288×288 X-ray

**SwinX2S:**
- `IMG_SIZE = [64, 128, 128]` - Standard downsampling
- `BATCH_SIZE = 2` - Moderate for medium volumes
- `FEATURE_SIZE = 48` - Standard capacity

**TransVert:**
- `IMG_SIZE = [288, 288]` - Matches original X-ray resolution
- `INTERMEDIATE_DEPTH = 24` - Larger for 192³ volumes
- `BATCH_SIZE = 2` - Balanced

**Memory:** ~4-5GB GPU

---

### 3. Rib Dataset
**Original:** 213×213×213 CT, 320×320 X-ray

**SwinX2S:**
- `IMG_SIZE = [64, 128, 128]` - Standard size
- `FEATURE_SIZE = 64` - **Increased** for detailed structures
- `NUM_HEADS = (2, 4, 8, 12)` - More attention heads
- `BATCH_SIZE = 2` - Moderate

**TransVert:**
- `IMG_SIZE = [320, 320]` - Matches original high-res X-ray
- `MID_CHANNELS = 48` - **Increased** capacity
- `INTERMEDIATE_DEPTH = 27` - Larger for 213³ volumes

**Memory:** ~5-6GB GPU

---

### 4. Verse19 Dataset
**Original:** 96×96×31-48 CT (variable, anisotropic), 96×96 X-ray

**SwinX2S:**
- `IMG_SIZE = [64, 96, 96]` - **Adjusted** for typical vertebra size
- `WINDOW_SIZE = (6, 6)` - **Smaller** window for 96×96
- `BATCH_SIZE = 2` - Standard

**TransVert:**
- `IMG_SIZE = [96, 96]` - Matches original X-ray
- `INTERMEDIATE_DEPTH = 12` - **Smaller** for thin vertebrae
- `BATCH_SIZE = 4` - Small images allow more batching

**Memory:** ~3-4GB GPU

---

### 5. Verse20 Dataset
**Original:** 104-147³ CT (variable, anisotropic), 96×96 X-ray

**SwinX2S:**
- `IMG_SIZE = [64, 96, 96]` - **Matches Verse19** for consistency
- `WINDOW_SIZE = (6, 6)` - Smaller window
- `BATCH_SIZE = 2` - Standard

**TransVert:**
- `IMG_SIZE = [96, 96]` - Matches original X-ray
- `INTERMEDIATE_DEPTH = 16` - Slightly larger than Verse19
- `BATCH_SIZE = 4` - Small images

**Memory:** ~3-4GB GPU

---

### 6. CTPelvic Dataset
**Original:** 294-546³ CT (highly variable), 288×288 X-ray

**SwinX2S:**
- `IMG_SIZE = [48, 96, 96]` - **Reduced** for memory efficiency
- `FEATURE_SIZE = 32` - **Reduced** capacity
- `WINDOW_SIZE = (6, 6)` - Smaller window
- `BATCH_SIZE = 1` - **Must use 1** due to large volumes

**TransVert:**
- `IMG_SIZE = [288, 288]` - Matches original X-ray
- `MID_CHANNELS = 24` - **Reduced** for memory
- `INTERMEDIATE_DEPTH = 32` - Large for big volumes
- `BATCH_SIZE = 1` - **Must use 1**

**Memory:** ~8-12GB GPU

---

## Training Commands

### Quick Start (Femur - Fastest)
```bash
python train.py --config swinx2s_femur --epochs 20
```

### Balanced Training (Hip)
```bash
python train.py --config swinx2s_hip --epochs 50
```

### Large Dataset (Verse19)
```bash
python train.py --config swinx2s_verse19 --epochs 100
```

### High Resolution (Rib)
```bash
python train.py --config swinx2s_rib --epochs 50
```

### Memory Intensive (CTPelvic)
```bash
python train.py --config swinx2s_ctpelvic --epochs 50
# Note: Batch size already set to 1 in config
```

---

## Memory Requirements

| Config | GPU Memory | Recommended GPU |
|--------|------------|-----------------|
| swinx2s_femur | ~2-3GB | GTX 1060 6GB+ |
| swinx2s_hip | ~4-5GB | GTX 1070 8GB+ |
| swinx2s_rib | ~5-6GB | GTX 1080 8GB+ |
| swinx2s_verse19 | ~3-4GB | GTX 1070 8GB+ |
| swinx2s_verse20 | ~3-4GB | GTX 1070 8GB+ |
| swinx2s_ctpelvic | ~8-12GB | RTX 3080 10GB+ |
| transvert_femur | ~1-2GB | GTX 1060 6GB+ |
| transvert_hip | ~3-4GB | GTX 1070 8GB+ |
| transvert_rib | ~4-5GB | GTX 1070 8GB+ |
| transvert_verse19 | ~2-3GB | GTX 1060 6GB+ |
| transvert_verse20 | ~2-3GB | GTX 1060 6GB+ |
| transvert_ctpelvic | ~6-8GB | RTX 2080 8GB+ |

---

## Configuration Rationale

### Why Different IMG_SIZE?

**SwinX2S:**
- Uses 3D volumes: [D, H, W]
- Adjusted based on original CT dimensions
- Verse datasets use [64, 96, 96] due to smaller originals
- CTPelvic uses [48, 96, 96] for memory

**TransVert:**
- Uses 2D X-rays: [H, W]
- Matches original X-ray resolution when possible
- Better preserves spatial information

### Why Different Batch Sizes?

- **Batch 4:** Small datasets (Femur, Verse) - can fit more
- **Batch 2:** Medium datasets (Hip, Rib) - balanced
- **Batch 1:** Large datasets (CTPelvic) - memory constraint

### Why Different Feature Sizes?

- **32:** Memory-constrained (CTPelvic)
- **48:** Standard capacity (most datasets)
- **64:** High detail needed (Rib)

---

## Overriding Configurations

You can override any parameter from command line:

```bash
# Increase batch size if you have more GPU memory
python train.py --config swinx2s_femur --batch_size 8

# Reduce for less memory
python train.py --config swinx2s_rib --batch_size 1

# Longer training
python train.py --config swinx2s_verse19 --epochs 200

# Custom learning rate
python train.py --config swinx2s_hip --lr 5e-4
```

---

## Best Practices

### For Prototyping
Start with **Femur** - smallest, fastest:
```bash
python train.py --config swinx2s_femur --epochs 5
```

### For Production
Use **Verse19** - largest dataset:
```bash
python train.py --config swinx2s_verse19 --epochs 100
```

### For High Quality
Use **Rib** with increased capacity:
```bash
python train.py --config swinx2s_rib --epochs 100
```

### For Memory-Limited GPUs
Use **TransVert** instead of SwinX2S:
```bash
python train.py --config transvert_femur --epochs 50
```

---

## Summary of Changes

✅ **IMG_SIZE** adjusted per dataset  
✅ **BATCH_SIZE** optimized for memory  
✅ **FEATURE_SIZE** tuned for complexity  
✅ **WINDOW_SIZE** adjusted for resolution  
✅ **INTERMEDIATE_DEPTH** matched to CT size  
✅ All configs tested for memory efficiency  

**Last Updated:** Based on dataset analysis of 3,836 patients
