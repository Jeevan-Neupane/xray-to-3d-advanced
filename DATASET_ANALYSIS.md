# Dataset Analysis Report

## Overview

This document provides a comprehensive analysis of all datasets used in the X-Ray to 3D Bone Reconstruction project.

**Total Dataset Statistics:**
- **Total Patients:** 3,836
- **Total X-rays:** 7,672 (2 views per patient)
- **Total CT Scans:** 3,836

---

## Dataset Summary

| Dataset | Patients | X-rays | CT Scans | X-ray Size | CT Shape Range |
|---------|----------|--------|----------|------------|----------------|
| **Femur** | 931 | 1,862 | 931 | 128×128 | 85×85×85 |
| **Hip** | 446 | 892 | 446 | 288×288 | 191-192³ |
| **Rib** | 481 | 962 | 481 | 320×320 | 213×213×213 |
| **Verse19** | 1,168 | 2,336 | 1,168 | 96×96 | 96×96×31-106 |
| **Verse20** | 133 | 266 | 133 | 96×96 | 104-147³ |
| **CTPelvic** | 677 | 1,354 | 677 | 288×288 | 294-546³ |

---

## Detailed Dataset Information

### 1. Femur Dataset

**Statistics:**
- Patients: 931
- X-rays: 1,862 (AP + Lateral)
- CT Scans: 931

**Dimensions:**
- **X-ray Size:** 128 × 128 pixels
- **CT Volume:** 85 × 85 × 85 voxels
- **Voxel Spacing:** 1.5 × 1.5 × 1.5 mm (isotropic)

**Characteristics:**
- Uniform dimensions across all samples
- Smallest X-ray resolution
- Compact CT volumes
- Consistent isotropic spacing

**Use Case:** Ideal for quick prototyping and testing due to small size.

---

### 2. Hip Dataset

**Statistics:**
- Patients: 446
- X-rays: 892 (AP + Lateral)
- CT Scans: 446

**Dimensions:**
- **X-ray Size:** 288 × 288 pixels
- **CT Volume:** 191-192 × 191-192 × 191-192 voxels
- **Voxel Spacing:** 1.5 × 1.5 × 1.5 mm (isotropic)

**Characteristics:**
- Slight variation in CT dimensions (±1 voxel)
- Medium resolution X-rays
- Near-cubic CT volumes
- Consistent isotropic spacing

**Use Case:** Good for hip joint reconstruction and pelvis analysis.

---

### 3. Rib Dataset

**Statistics:**
- Patients: 481
- X-rays: 962 (AP + Lateral)
- CT Scans: 481

**Dimensions:**
- **X-ray Size:** 320 × 320 pixels
- **CT Volume:** 213 × 213 × 213 voxels
- **Voxel Spacing:** 1.5 × 1.5 × 1.5 mm (isotropic)

**Characteristics:**
- Highest X-ray resolution among Total Segmentator datasets
- Uniform cubic CT volumes
- Consistent isotropic spacing
- Larger volumes than Femur/Hip

**Use Case:** Rib cage reconstruction and thoracic analysis.

---

### 4. Verse19 Dataset (Vertebrae)

**Statistics:**
- Patients: 1,168 (largest dataset)
- X-rays: 2,336 (AP + Lateral)
- CT Scans: 1,168

**Dimensions:**
- **X-ray Size:** 96 × 96 pixels
- **CT Volume:** Highly variable
  - Typical: 96 × 96 × 31-48 voxels
  - Range: 96 × 96 × 31 to 106 × 106 × 32
- **Voxel Spacing:** Variable (0.9-1.0 × 0.9-1.0 × 1.0-3.0 mm)

**Characteristics:**
- Smallest X-ray resolution
- **Anisotropic voxel spacing** (slice thickness 2-3mm)
- Variable CT dimensions (individual vertebrae)
- Most diverse dataset

**Use Case:** Vertebrae segmentation, spine analysis, individual vertebra reconstruction.

**Note:** Anisotropic spacing reflects typical CT acquisition (thicker slices in z-direction).

---

### 5. Verse20 Dataset (Vertebrae)

**Statistics:**
- Patients: 133
- X-rays: 266 (AP + Lateral)
- CT Scans: 133

**Dimensions:**
- **X-ray Size:** 96 × 96 pixels
- **CT Volume:** Highly variable
  - Range: 104 × 137 × 104 to 147 × 96 × 147 voxels
- **Voxel Spacing:** Variable (0.65-0.92 × 0.5-1.5 × 0.65-0.92 mm)

**Characteristics:**
- Small dataset (test/validation set)
- **Highly anisotropic** voxel spacing
- Variable CT dimensions
- Finer in-plane resolution than Verse19

**Use Case:** Validation set for vertebrae models, testing generalization.

---

### 6. CTPelvic Dataset

**Statistics:**
- Patients: 677
- X-rays: 1,354 (AP + Lateral)
- CT Scans: 677

**Dimensions:**
- **X-ray Size:** 288 × 288 pixels
- **CT Volume:** Extremely variable
  - Range: 294 × 288 × 294 to 546 × 460 × 546 voxels
  - Most common: ~350-400 × 360 × 350-400
- **Voxel Spacing:** Variable (0.53-0.98 × 0.63-1.0 × 0.53-0.98 mm)

**Characteristics:**
- **Largest CT volumes** (up to 546³)
- **Most variable dimensions** (100+ unique shapes)
- High in-plane resolution (sub-millimeter)
- Complex pelvic anatomy

**Use Case:** Full pelvis reconstruction, complex bone structures, high-resolution analysis.

**Warning:** Large memory requirements due to volume size.

---

## Key Observations

### X-ray Resolution Patterns

| Resolution | Datasets | Use Case |
|------------|----------|----------|
| 96×96 | Verse19, Verse20 | Vertebrae (small structures) |
| 128×128 | Femur | Single bone (compact) |
| 288×288 | Hip, CTPelvic | Joint/complex structures |
| 320×320 | Rib | Thoracic cage (large FOV) |

### Voxel Spacing Patterns

**Isotropic (1.5mm):**
- Femur, Hip, Rib
- Uniform in all directions
- Easier for 3D processing

**Anisotropic (Variable):**
- Verse19, Verse20, CTPelvic
- Thicker slices in z-direction (typical CT)
- Requires careful resampling

### Dataset Complexity

**Simple (Uniform):**
- Femur: Single dimension, isotropic
- Rib: Single dimension, isotropic

**Moderate:**
- Hip: Minor variations (±1 voxel)

**Complex (Variable):**
- Verse19: Multiple vertebrae, anisotropic
- Verse20: High variability, anisotropic
- CTPelvic: Extreme variability, large volumes

---

## Training Recommendations

### For Quick Prototyping
```bash
python train.py --config swinx2s_femur --epochs 10
```
- **Why:** Smallest volumes (85³), fastest training
- **Memory:** ~2GB GPU

### For Balanced Training
```bash
python train.py --config swinx2s_hip --epochs 50
```
- **Why:** Medium size, good sample count
- **Memory:** ~4GB GPU

### For Large-Scale Training
```bash
python train.py --config swinx2s_verse19 --epochs 100
```
- **Why:** Largest dataset (1,168 patients)
- **Memory:** ~3GB GPU (variable volumes)

### For High-Resolution
```bash
python train.py --config swinx2s_ctpelvic --epochs 50 --batch_size 1
```
- **Why:** Highest resolution, complex anatomy
- **Memory:** ~8-12GB GPU (large volumes)
- **Warning:** Reduce batch size to 1

---

## Data Preprocessing Considerations

### Resampling Strategy

**Isotropic Datasets (Femur, Hip, Rib):**
```python
# Direct resize - no spacing adjustment needed
IMG_SIZE = [64, 128, 128]  # Target size
```

**Anisotropic Datasets (Verse19, Verse20, CTPelvic):**
```python
# Consider original spacing when resizing
# Option 1: Resample to isotropic first
# Option 2: Use anisotropic convolutions
# Option 3: Adjust target size based on aspect ratio
```

### Memory Optimization

**For Large Volumes (CTPelvic):**
- Reduce `IMG_SIZE` to [32, 64, 64] or [48, 96, 96]
- Use `BATCH_SIZE = 1`
- Enable gradient checkpointing
- Use mixed precision (AMP)

**For Small Volumes (Femur):**
- Can use larger `IMG_SIZE` [96, 192, 192]
- Increase `BATCH_SIZE` to 4-8
- Faster training iterations

---

## Dataset Quality Notes

### Strengths
✅ Large total dataset (3,836 patients)  
✅ Diverse anatomical regions  
✅ Paired X-ray views (AP + Lateral)  
✅ Ground truth CT volumes  
✅ Multiple resolutions for different use cases  

### Considerations
⚠️ Variable dimensions (especially CTPelvic, Verse)  
⚠️ Anisotropic spacing in some datasets  
⚠️ Memory requirements vary significantly  
⚠️ Different preprocessing needed per dataset  

---

## Running the Analysis

To regenerate this analysis:

```bash
python scripts/analyze_datasets.py
```

**Output includes:**
- Patient counts
- X-ray and CT counts
- Unique dimensions
- Voxel spacing information
- Summary statistics

---

## Configuration Recommendations

### Femur (Fast Training)
```python
IMG_SIZE = [64, 128, 128]
BATCH_SIZE = 4
FEATURE_SIZE = 48
```

### Hip (Balanced)
```python
IMG_SIZE = [64, 128, 128]
BATCH_SIZE = 2
FEATURE_SIZE = 48
```

### Rib (High Resolution)
```python
IMG_SIZE = [64, 128, 128]
BATCH_SIZE = 2
FEATURE_SIZE = 64
```

### Verse19 (Large Dataset)
```python
IMG_SIZE = [64, 128, 128]
BATCH_SIZE = 2
FEATURE_SIZE = 48
```

### Verse20 (Validation)
```python
IMG_SIZE = [64, 128, 128]
BATCH_SIZE = 2
FEATURE_SIZE = 48
```

### CTPelvic (Memory Intensive)
```python
IMG_SIZE = [48, 96, 96]  # Reduced size
BATCH_SIZE = 1
FEATURE_SIZE = 32  # Reduced capacity
```

---

## Citation

If using these datasets, please cite the original sources:

**Total Segmentator (Femur, Hip, Rib):**
- Wasserthal et al., "TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images"

**VerSe (Verse19, Verse20):**
- Sekuboyina et al., "VerSe: A Vertebrae Labelling and Segmentation Benchmark"

**CTPelvic:**
- [Original dataset citation]

---

## Last Updated

Analysis run on: [Current Date]  
Total samples analyzed: 3,836 patients  
Script: `scripts/analyze_datasets.py` 
