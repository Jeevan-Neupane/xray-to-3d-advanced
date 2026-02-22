# SwinX2S: Swin Transformer X-ray to 3D Segmentation

## Overview

SwinX2S is a dual-view X-ray to 3D volumetric segmentation model that reconstructs 3D bone structures from two orthogonal 2D X-ray images (typically AP and Lateral views). It combines Swin Transformers for 2D feature extraction with 3D U-Net architecture and cross-attention fusion.

## Architecture Pipeline

```
Input: Two X-ray Views (xa, xb)
    ↓
[2D Swin Transformer] → Extract multi-scale 2D features
    ↓
[2D→3D Inflation] → Convert 2D features to 3D volumes
    ↓
[3D Encoder] → Process 3D features at multiple scales
    ↓
[Cross-Attention Fusion] → Fuse information from both views
    ↓
[3D Decoder] → Reconstruct 3D segmentation
    ↓
[Fusion Head] → Combine outputs from both views
    ↓
Output: 3D Segmentation Volume
```

---

## Core Concepts

### 1. **Dual-View Processing**
- **Why?** Single X-ray lacks depth information; two orthogonal views provide complementary 3D spatial information
- **How?** Process two X-ray images (xa, xb) independently through parallel encoders, then fuse at bottleneck
- **Views:** Typically Anterior-Posterior (AP) and Lateral views

### 2. **Swin Transformer (2D Feature Extraction)**
- **Purpose:** Extract hierarchical features from 2D X-ray images
- **Advantages:**
  - Shifted window attention for efficient computation
  - Multi-scale feature representation
  - Better long-range dependency modeling than CNNs
- **Output:** 5 feature maps at different scales (from patch embedding to deep layers)

### 3. **2D→3D Inflation**
- **Problem:** Swin Transformer outputs 2D features, but we need 3D volumes
- **Solution:** Expand 2D features along depth dimension using learnable Conv3D(1, D, 1)
- **Mechanism:**
  ```
  2D Feature: [B, H, W, C] 
      ↓ unsqueeze
  [B, 1, H, W, C]
      ↓ Conv3D(1, D, 1)
  3D Volume: [B, D, H, W, C]
  ```
- **Scale-aware:** Different depth dimensions for different feature scales (D/2, D/4, D/8, D/16, D/32)

### 4. **3D U-Net Architecture**
- **Encoder Path:** 6 levels (encoder1-5, encoder10) with increasing channels
  - Level 0: feature_size (96)
  - Level 1: feature_size (96)
  - Level 2: 2×feature_size (192)
  - Level 3: 4×feature_size (384)
  - Level 4: 8×feature_size (768)
  - Level 5: 16×feature_size (1536) - bottleneck
  
- **Decoder Path:** 5 levels (decoder5-1) with skip connections
  - Upsamples and halves channels at each level
  - Skip connections from encoder preserve spatial details

### 5. **TransFusion (Cross-Attention)**
- **Location:** Bottleneck (deepest layer with 16×feature_size)
- **Purpose:** Exchange information between two views
- **Mechanism:**
  ```python
  xa_bottleneck, xb_bottleneck = cross_attention(xa_bottleneck, xb_bottleneck)
  ```
- **Why at bottleneck?** 
  - Most abstract/semantic features
  - Smallest spatial dimensions → computationally efficient
  - Maximum receptive field

### 6. **Fusion Head**
- **Input:** Concatenated outputs from both view decoders [ya, yb]
- **Operation:** 1×1×1 Conv3D to merge dual-view predictions
- **Output:** Final 3D segmentation volume

---

## Model Parameters Explained

### Constructor Arguments

```python
SwinX2S(
    img_size=(D, H, W),          # 3D volume size, D must be divisible by 32
    in_channels=1,                # Input channels (1 for grayscale X-ray)
    out_channels=1,               # Output channels (1 for binary segmentation)
    feature_size=96,              # Base feature dimension
    depths=(2,2,18,2),           # Swin Transformer depths per stage
    num_heads=(3,6,12,24),       # Attention heads per stage
    norm_name="instance",         # Normalization type
    drop_rate=0.0,                # Dropout rate
    attn_drop_rate=0.0,          # Attention dropout rate
    spatial_dims=3,               # 3D processing
    fusion_depths=(2,2,2,2,2,2), # TransFusion layer depths
    window_size=(8,8)            # Swin window size for 2D
)
```

### Key Parameters

- **img_size**: Must be [D, H, W] where D % 32 == 0 (due to 5 downsampling stages: 2^5=32)
- **feature_size**: Controls model capacity (96 is standard, larger = more parameters)
- **depths**: Number of Swin Transformer blocks per stage (2,2,18,2 is Swin-B configuration)
- **num_heads**: Multi-head attention heads (must match feature dimensions)
- **fusion_depths**: Depth of cross-attention at each fusion point (currently only using index 5)

---

## Forward Pass Flow

### Input
```python
xa: torch.Tensor  # Shape: [B, C, H, W] - First view X-ray
xb: torch.Tensor  # Shape: [B, C, H, W] - Second view X-ray
```

### Step-by-Step Execution

#### 1. **View Encoding** (Both Views Independently)
```python
xa_e = forward_view_encoder(xa, pos=True)
xb_e = forward_view_encoder(xb, pos=False)
```

**Inside forward_view_encoder:**
- a. **Swin Transformer**: Extract 5 multi-scale 2D features
- b. **2D→3D Inflation**: Convert each 2D feature to 3D volume
- c. **3D Encoding**: Process through 6 encoder blocks
- **Output**: Dictionary with keys ["enc0", "enc1", "enc2", "enc3", "enc4", "dec4"]

#### 2. **Cross-Attention Fusion** (Bottleneck Only)
```python
xa_e["dec4"], xb_e["dec4"] = cross_atte6(xa_e["dec4"], xb_e["dec4"])
```
- Fuses deepest features from both views
- Bidirectional attention: each view attends to the other

#### 3. **View Decoding** (Both Views Independently)
```python
ya = forward_view_decoder(xa_e)
yb = forward_view_decoder(xb_e)
```

**Inside forward_view_decoder:**
- Progressive upsampling through 5 decoder blocks
- Skip connections from encoder at each level
- **Output**: 3D segmentation volume [B, out_channels, D, H, W]

#### 4. **Final Fusion**
```python
y = torch.cat([ya, yb], dim=1)  # [B, 2*out_channels, D, H, W]
return fuse(y)                   # [B, out_channels, D, H, W]
```

---

## Feature Dictionary Structure

Each view encoder returns a dictionary:

```python
{
    "enc0": [B, 96, D, H, W],      # Highest resolution
    "enc1": [B, 96, D/2, H/2, W/2],
    "enc2": [B, 192, D/4, H/4, W/4],
    "enc3": [B, 384, D/8, H/8, W/8],
    "enc4": [B, 768, D/16, H/16, W/16],
    "dec4": [B, 1536, D/32, H/32, W/32]  # Bottleneck (lowest resolution)
}
```

---

## Key Design Decisions

### Why Swin Transformer?
- **Hierarchical features**: Natural multi-scale representation
- **Efficiency**: Shifted windows reduce complexity from O(HW)² to O(HW)
- **Performance**: State-of-the-art on medical imaging tasks

### Why Inflate 2D to 3D?
- **Leverage 2D pretrained weights**: Can initialize Swin from ImageNet
- **Computational efficiency**: 2D convolutions cheaper than 3D
- **Depth ambiguity**: X-rays are 2D projections; inflation learns depth distribution

### Why Fuse at Bottleneck Only?
- **Semantic fusion**: High-level features easier to align across views
- **Computational cost**: Cross-attention is expensive; bottleneck has smallest spatial size
- **Empirical performance**: Single fusion point often sufficient

### Why Dual Decoder?
- **View-specific details**: Each view may capture unique information
- **Ensemble effect**: Combining two predictions improves robustness
- **Gradient flow**: Both views receive direct supervision

---

## Usage Example

```python
import torch
from models.swinx2s import SwinX2S

# Initialize model
model = SwinX2S(
    img_size=(128, 256, 256),  # D=128, H=W=256
    in_channels=1,
    out_channels=1,
    feature_size=96,
    depths=(2, 2, 18, 2),
    num_heads=(3, 6, 12, 24)
)

# Prepare inputs (two orthogonal X-ray views)
xa = torch.randn(2, 1, 256, 256)  # Batch=2, AP view
xb = torch.randn(2, 1, 256, 256)  # Batch=2, Lateral view

# Forward pass
output = model(xa, xb)  # Shape: [2, 1, 128, 256, 256]
```

---

## Training Considerations

### Input Requirements
- **Two views**: Must be spatially aligned (same patient, same coordinate system)
- **Preprocessing**: Normalize intensity, resize to consistent dimensions
- **Augmentation**: Apply same transforms to both views for consistency

### Loss Function
- Use **DiceBCELoss** (combination of Dice + Binary Cross-Entropy)
- Handles class imbalance common in medical segmentation

### Memory Optimization
- **Gradient checkpointing**: Enable for Swin Transformer blocks
- **Mixed precision**: Use torch.cuda.amp for FP16 training
- **Batch size**: Start small (1-2) due to 3D volume memory requirements

### Hyperparameters
- **Learning rate**: 1e-4 to 5e-4 (AdamW optimizer)
- **Weight decay**: 1e-5
- **Warmup**: 500-1000 iterations
- **Epochs**: 300-500 (medical imaging needs more epochs)

---

## Architecture Variants

### Swin-Tiny (Lightweight)
```python
depths=(2, 2, 6, 2)
num_heads=(3, 6, 12, 24)
feature_size=48
```

### Swin-Base (Default)
```python
depths=(2, 2, 18, 2)
num_heads=(3, 6, 12, 24)
feature_size=96
```

### Swin-Large (High Capacity)
```python
depths=(2, 2, 18, 2)
num_heads=(6, 12, 24, 48)
feature_size=192
```

---

## Common Issues & Solutions

### Issue 1: CUDA Out of Memory
**Solutions:**
- Reduce img_size (e.g., 96×192×192 instead of 128×256×256)
- Decrease feature_size (48 instead of 96)
- Use gradient checkpointing
- Reduce batch size to 1

### Issue 2: Depth Dimension Error
**Error:** `AssertionError: Depth D should be divisible by 32`
**Solution:** Ensure D ∈ {32, 64, 96, 128, 160, 192, ...}

### Issue 3: Shape Mismatch in Skip Connections
**Cause:** Input dimensions not divisible by 2^5
**Solution:** Pad input to nearest valid size or adjust img_size

### Issue 4: Poor Convergence
**Solutions:**
- Check view alignment (misaligned views hurt fusion)
- Increase fusion_depths for stronger cross-attention
- Use pretrained Swin weights (if available)
- Verify data quality and labels

---

## Module Dependencies

```
swinx2s.py
├── unetr_blocks.py
│   ├── UnetrBasicBlock (3D residual block)
│   ├── UnetrUpBlock (3D upsampling + skip connection)
│   └── UnetOutBlock (final 1×1×1 conv)
├── swin_transformer.py
│   └── SwinTransformer (2D hierarchical vision transformer)
└── transfusion.py
    └── TransFusion (cross-attention fusion module)
```

---

## Performance Metrics

Evaluate using:
- **Dice Score**: Overlap between prediction and ground truth
- **IoU (Jaccard)**: Intersection over union
- **Hausdorff Distance**: Surface distance metric
- **Volumetric Error**: Absolute volume difference

---

## Citation & References

This architecture is inspired by:
- **Swin Transformer**: Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021
- **UNETR**: Hatamizadeh et al., "UNETR: Transformers for 3D Medical Image Segmentation", WACV 2022
- **X2CT**: Ying et al., "X2CT-GAN: Reconstructing CT from Biplanar X-Rays with Generative Adversarial Networks", CVPR 2019

---

## License & Contact

For questions about implementation or usage, refer to the main project documentation or open an issue in the repository.
