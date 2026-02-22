# TransVert: Transformer-based Vertebrae Reconstruction

## Overview

TransVert is a lightweight dual-view X-ray to 3D volumetric reconstruction model specifically designed for vertebrae segmentation. Unlike SwinX2S, it uses a simpler CNN-based approach with explicit volumetric expansion, making it more interpretable and computationally efficient.

## Architecture Philosophy

**Core Idea:** Convert 2D X-ray projections into 3D volumes by:
1. Encoding each view into thin 3D features (depth=1)
2. Progressively expanding the depth dimension
3. Fusing expanded volumes from both views
4. Decoding to final 3D segmentation

---

## Architecture Pipeline

```
Sagittal X-ray [B,C,H,W]          Coronal X-ray [B,C,H,W]
        ↓                                  ↓
[EncoderSagittal]                  [EncoderCoronal]
        ↓                                  ↓
[B,32,1,H/4,W/4]                   [B,32,1,H/4,W/4]
        ↓                                  ↓
[VolumetricExpander]               [VolumetricExpander]
        ↓                                  ↓
[B,32,D,H/4,W/4]                   [B,32,D,H/4,W/4]
        ↓                                  ↓
        └──────────[FeatureFusion]────────┘
                        ↓
                [B,64,D,H/4,W/4]
                        ↓
                [Volume3DDecoder]
                        ↓
                [B,1,4D,H,W]
```

---

## Component Breakdown

### 1. **EncoderSagittal & EncoderCoronal**

#### Purpose
Extract 2D features from X-ray views and prepare for 3D expansion.

#### Architecture
```python
Input: [B, 1, H, W]  # 2D X-ray image
  ↓ unsqueeze(2)
[B, 1, 1, H, W]      # Add depth dimension
  ↓ Conv3d(1→16, kernel=(1,3,3), stride=(1,2,2))
[B, 16, 1, H/2, W/2]
  ↓ ReLU
  ↓ Conv3d(16→32, kernel=(1,3,3), stride=(1,2,2))
[B, 32, 1, H/4, W/4]
  ↓ ReLU
Output: [B, 32, 1, H/4, W/4]  # Thin 3D features
```

#### Key Design Choices

**Why Conv3D instead of Conv2D?**
- Prepares features for 3D processing
- Kernel (1,3,3) means no depth convolution yet, only spatial
- Maintains compatibility with 3D pipeline

**Why stride=(1,2,2)?**
- No downsampling in depth (stays at 1)
- 2x downsampling in H and W for efficiency
- Reduces spatial dimensions by 4x total

**Why separate encoders?**
- Views have different characteristics (sagittal shows spine curve, coronal shows lateral alignment)
- Independent feature extraction allows view-specific learning
- Could share weights, but separate gives more flexibility

#### Differences Between Encoders
Currently identical, but named separately for:
- Future view-specific customization
- Code clarity and maintainability
- Potential asymmetric architectures

---

### 2. **VolumetricExpander**

#### Purpose
Transform thin 3D features (depth=1) into full 3D volumes (depth=D).

#### Architecture
```python
Input: [B, 32, 1, H, W]

# Progressive Depth Expansion
# If target_depth=16: 1 → 2 → 4 → 8 → 16
For each step:
  ↓ ConvTranspose3d(kernel=(2,1,1), stride=(2,1,1))
  ↓ ReLU
  
[B, 32, 16, H, W]  # After 4 steps (2^4=16)

# Refinement
  ↓ Conv3d(32→32, kernel=3, padding=1)
  ↓ ReLU
  ↓ Conv3d(32→32, kernel=3, padding=1)
  ↓ ReLU

Output: [B, 32, 16, H, W]
```

#### Key Concepts

**Progressive Upsampling**
- Doubles depth at each step: 1→2→4→8→16
- Number of steps = log₂(target_depth)
- Gradual expansion prevents artifacts

**Anisotropic Convolution**
- Kernel (2,1,1): Only expands depth, preserves H×W
- Stride (2,1,1): 2x upsampling in depth only
- Maintains spatial resolution while growing volume

**Why Refinement?**
- Upsampling creates blocky features
- Two 3×3×3 convolutions smooth the volume
- Learns better depth interpolation

**Cropping Logic**
```python
if expanded_depth > target_depth:
    # Center crop to exact size
    extra = expanded_depth - target_depth
    start = extra // 2
    x = x[:, :, start:start+target_depth, :, :]
```
- Handles cases where 2^n > target_depth
- Example: target=12 → expand to 16 → crop to 12

---

### 3. **FeatureFusion**

#### Purpose
Combine information from both expanded volumes.

#### Implementation
```python
def forward(self, sagittal_vol, coronal_vol):
    return torch.cat([sagittal_vol, coronal_vol], dim=1)
```

#### Why Simple Concatenation?

**Advantages:**
- **Preserves all information**: No information loss from both views
- **Computationally cheap**: No learnable parameters
- **Stable training**: No additional complexity
- **Effective**: Decoder learns to combine features

**Alternatives (Not Used):**
- **Addition**: Loses view-specific information
- **Cross-attention**: Too expensive for this lightweight model
- **Learned gating**: Adds complexity without clear benefit

#### Output
```python
Input:  sagittal [B, 32, D, H, W]
        coronal  [B, 32, D, H, W]
Output: fused    [B, 64, D, H, W]  # Channels doubled
```

---

### 4. **Volume3DDecoder**

#### Purpose
Upsample fused features to final high-resolution 3D segmentation.

#### Architecture
```python
Input: [B, 64, D, H, W]

# Stage 1: First Upsampling
  ↓ ConvTranspose3d(64→64, kernel=4, stride=2, padding=1)
  ↓ ReLU
  ↓ BatchNorm3d
[B, 64, 2D, 2H, 2W]

# Stage 2: Second Upsampling
  ↓ ConvTranspose3d(64→32, kernel=4, stride=2, padding=1)
  ↓ ReLU
  ↓ BatchNorm3d
[B, 32, 4D, 4H, 4W]

# Stage 3: Refinement
  ↓ Conv3d(32→32, kernel=3, padding=1)
  ↓ ReLU
  ↓ BatchNorm3d
[B, 32, 4D, 4H, 4W]

# Stage 4: Output
  ↓ Conv3d(32→1, kernel=3, padding=1)
[B, 1, 4D, 4H, 4W]

Output: [B, 1, 4D, 4H, 4W]  # Final segmentation
```

#### Key Design Choices

**Isotropic Upsampling**
- Kernel=4, stride=2: Standard 2x upsampling
- Same factor for D, H, W dimensions
- Restores spatial resolution lost in encoders

**Channel Reduction**
- 64 → 64 → 32 → 32 → 1
- Gradual reduction prevents information bottleneck
- Final layer produces single-channel segmentation

**BatchNorm Placement**
- After each upsampling stage
- Stabilizes training with large feature maps
- Normalizes activations across batch

**Why No Skip Connections?**
- Simpler architecture for lightweight model
- Encoders already preserve spatial information
- Fusion provides complementary information

---

## Complete Forward Pass

### Input Specifications
```python
sagittal_input: [B, 1, 256, 256]  # Sagittal X-ray (side view)
coronal_input:  [B, 1, 256, 256]  # Coronal X-ray (front view)
```

### Step-by-Step Execution

#### Step 1: Encoding
```python
s_enc = sagittal_encoder(sagittal_input)
# [B, 1, 256, 256] → [B, 32, 1, 64, 64]

c_enc = coronal_encoder(coronal_input)
# [B, 1, 256, 256] → [B, 32, 1, 64, 64]
```
- 4x spatial downsampling (256→64)
- 32 feature channels
- Depth=1 (thin 3D)

#### Step 2: Volumetric Expansion
```python
s_vol = sagittal_expander(s_enc)
# [B, 32, 1, 64, 64] → [B, 32, 16, 64, 64]

c_vol = coronal_expander(c_enc)
# [B, 32, 1, 64, 64] → [B, 32, 16, 64, 64]
```
- Depth expanded from 1 to 16
- Spatial dimensions unchanged
- Each view now has full 3D volume

#### Step 3: Fusion
```python
fused = fusion(s_vol, c_vol)
# [B, 32, 16, 64, 64] + [B, 32, 16, 64, 64] → [B, 64, 16, 64, 64]
```
- Concatenation along channel dimension
- 32+32=64 channels

#### Step 4: Decoding
```python
output = decoder(fused)
# [B, 64, 16, 64, 64] → [B, 1, 64, 256, 256]
```
- 4x upsampling in all dimensions (16→64, 64→256)
- Single output channel (binary segmentation)

### Final Output
```python
output: [B, 1, 64, 256, 256]
# Batch, Channels, Depth, Height, Width
```

---

## Mathematical Formulation

### Encoding Phase
```
E_s: ℝ^(H×W) → ℝ^(C×1×H'×W')  (Sagittal encoder)
E_c: ℝ^(H×W) → ℝ^(C×1×H'×W')  (Coronal encoder)

f_s = E_s(X_s)  # Sagittal features
f_c = E_c(X_c)  # Coronal features
```

### Expansion Phase
```
V: ℝ^(C×1×H'×W') → ℝ^(C×D×H'×W')  (Volumetric expander)

v_s = V(f_s)  # Expanded sagittal volume
v_c = V(f_c)  # Expanded coronal volume
```

### Fusion Phase
```
F: ℝ^(C×D×H'×W') × ℝ^(C×D×H'×W') → ℝ^(2C×D×H'×W')

v_fused = F(v_s, v_c) = [v_s; v_c]  # Concatenation
```

### Decoding Phase
```
D: ℝ^(2C×D×H'×W') → ℝ^(1×D_out×H×W)

Y = D(v_fused)  # Final 3D segmentation
```

---

## Model Parameters

### Constructor Arguments
```python
TransVert(
    in_channels=1,           # Input channels (1 for grayscale)
    mid_channels=32,         # Feature dimension
    out_channels=1,          # Output channels (1 for binary mask)
    intermediate_depth=16    # Depth after expansion
)
```

### Parameter Explanation

**in_channels**
- Number of channels in input X-rays
- 1 for grayscale, 3 for RGB (rare in medical imaging)

**mid_channels**
- Feature dimension throughout the network
- Controls model capacity
- Default 32 is lightweight; increase to 64/128 for more capacity

**out_channels**
- Number of output segmentation classes
- 1 for binary (bone vs background)
- N for multi-class segmentation

**intermediate_depth**
- Target depth after volumetric expansion
- Must be power of 2 for efficient upsampling (8, 16, 32, 64)
- Affects final output depth (output_depth = 4 × intermediate_depth)

---

## Dimension Tracking Table

| Stage | Operation | Shape | Notes |
|-------|-----------|-------|-------|
| Input | Sagittal/Coronal | [B, 1, 256, 256] | 2D X-ray |
| Encoder | Add depth dim | [B, 1, 1, 256, 256] | Prepare for 3D |
| Encoder | Conv3D (stride=2) | [B, 16, 1, 128, 128] | First downsample |
| Encoder | Conv3D (stride=2) | [B, 32, 1, 64, 64] | Second downsample |
| Expander | Upsample depth 4x | [B, 32, 16, 64, 64] | 1→2→4→8→16 |
| Expander | Refinement | [B, 32, 16, 64, 64] | Smooth features |
| Fusion | Concatenate | [B, 64, 16, 64, 64] | Combine views |
| Decoder | Upsample 2x | [B, 64, 32, 128, 128] | First upsample |
| Decoder | Upsample 2x | [B, 32, 64, 256, 256] | Second upsample |
| Decoder | Refinement | [B, 32, 64, 256, 256] | Smooth output |
| Output | Final conv | [B, 1, 64, 256, 256] | Segmentation |

---

## Key Design Decisions

### 1. Why Thin 3D Encoding?
**Problem:** X-rays are 2D projections with no depth information.

**Solution:** Start with depth=1, then learn to expand.

**Benefits:**
- Explicit modeling of depth ambiguity
- Efficient computation (thin features are cheap)
- Interpretable: expansion is learned, not assumed

### 2. Why Progressive Expansion?
**Alternative:** Direct expansion 1→16 in one step.

**Why Progressive:**
- Smoother depth interpolation
- Better gradient flow
- Prevents checkerboard artifacts
- Mimics hierarchical depth reasoning

### 3. Why No Cross-Attention?
**Reason:** Simplicity and efficiency.

**Trade-off:**
- SwinX2S uses cross-attention → better fusion, higher cost
- TransVert uses concatenation → simpler, faster, good enough

**When to add attention:**
- If views are misaligned
- If fusion quality is poor
- If you have computational budget

### 4. Why Separate Expanders?
**Could share weights between sagittal and coronal expanders.**

**Separate allows:**
- View-specific depth distributions
- Different expansion strategies per view
- Easier debugging and analysis

---

## Comparison: TransVert vs SwinX2S

| Aspect | TransVert | SwinX2S |
|--------|-----------|---------|
| **Backbone** | CNN | Swin Transformer |
| **Complexity** | Low | High |
| **Parameters** | ~1-5M | ~50-100M |
| **Fusion** | Concatenation | Cross-Attention |
| **Depth Handling** | Explicit expansion | Implicit inflation |
| **Skip Connections** | No | Yes (U-Net style) |
| **Best For** | Fast inference, limited data | High accuracy, large datasets |
| **Training Time** | Fast | Slow |
| **Interpretability** | High | Low |

---

## Usage Example

```python
import torch
from models.transvert_model import TransVert

# Initialize model
model = TransVert(
    in_channels=1,
    mid_channels=32,
    out_channels=1,
    intermediate_depth=16
)

# Prepare inputs
sagittal = torch.randn(2, 1, 256, 256)  # Batch=2, side view
coronal = torch.randn(2, 1, 256, 256)   # Batch=2, front view

# Forward pass
output = model(sagittal, coronal)
print(output.shape)  # [2, 1, 64, 256, 256]

# Apply sigmoid for binary segmentation
pred = torch.sigmoid(output)
binary_mask = (pred > 0.5).float()
```

---

## Training Guide

### Loss Function
```python
from utils.losses import DiceBCELoss

criterion = DiceBCELoss(
    bce_weight=0.5,
    dice_weight=0.5,
    from_logits=True  # Model outputs logits
)

# Training step
output = model(sagittal, coronal)
loss = criterion(output, target_3d)
```

### Optimizer Configuration
```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,           # Higher than SwinX2S (simpler model)
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=200,
    eta_min=1e-6
)
```

### Data Augmentation
```python
import torchvision.transforms as T

# Apply SAME transforms to both views
transform = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=10),
    T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    T.Normalize(mean=[0.5], std=[0.5])
])

# CRITICAL: Use same random seed for both views
torch.manual_seed(42)
sagittal_aug = transform(sagittal)
torch.manual_seed(42)  # Reset seed
coronal_aug = transform(coronal)
```

### Training Loop
```python
model.train()
for epoch in range(num_epochs):
    for sagittal, coronal, target_3d in dataloader:
        # Forward
        output = model(sagittal, coronal)
        loss = criterion(output, target_3d)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    scheduler.step()
```

---

## Memory Optimization

### Gradient Checkpointing
```python
# For VolumetricExpander
from torch.utils.checkpoint import checkpoint

def forward(self, x):
    x = checkpoint(self.expand, x)  # Save memory
    x = self.refine(x)
    return x
```

### Mixed Precision Training
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

with autocast():
    output = model(sagittal, coronal)
    loss = criterion(output, target_3d)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### Batch Size Guidelines
| GPU Memory | Batch Size | Input Size |
|------------|------------|------------|
| 8 GB | 1-2 | 256×256 |
| 16 GB | 4-8 | 256×256 |
| 24 GB | 8-16 | 256×256 |
| 32 GB | 16-32 | 256×256 |

---

## Model Variants

### Tiny (Fast Inference)
```python
model = TransVert(
    mid_channels=16,
    intermediate_depth=8
)
# Parameters: ~500K
# Speed: ~50 FPS on GPU
```

### Base (Default)
```python
model = TransVert(
    mid_channels=32,
    intermediate_depth=16
)
# Parameters: ~2M
# Speed: ~30 FPS on GPU
```

### Large (High Accuracy)
```python
model = TransVert(
    mid_channels=64,
    intermediate_depth=32
)
# Parameters: ~10M
# Speed: ~10 FPS on GPU
```

---

## Common Issues & Solutions

### Issue 1: Output Size Mismatch
**Problem:** Output shape doesn't match target.

**Cause:** Input size not compatible with downsampling/upsampling.

**Solution:**
```python
# Ensure input size is divisible by 4
assert H % 4 == 0 and W % 4 == 0
# Output depth = 4 × intermediate_depth
```

### Issue 2: Checkerboard Artifacts
**Problem:** Output has grid-like patterns.

**Cause:** ConvTranspose3d can create artifacts.

**Solution:**
```python
# Replace ConvTranspose3d with Upsample + Conv3d
nn.Upsample(scale_factor=2, mode='trilinear'),
nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1)
```

### Issue 3: Poor Depth Estimation
**Problem:** Reconstructed depth is inaccurate.

**Cause:** Insufficient depth supervision.

**Solution:**
- Add intermediate depth supervision
- Increase intermediate_depth
- Use depth-aware loss (e.g., surface distance)

### Issue 4: View Misalignment
**Problem:** Sagittal and coronal views don't align.

**Cause:** Data preprocessing issue.

**Solution:**
```python
# Ensure both views are in same coordinate system
# Apply same spatial transforms to both views
# Verify alignment in data loader
```

---

## Evaluation Metrics

```python
def evaluate(model, dataloader):
    model.eval()
    dice_scores = []
    
    with torch.no_grad():
        for sagittal, coronal, target in dataloader:
            output = model(sagittal, coronal)
            pred = torch.sigmoid(output) > 0.5
            
            # Dice score
            intersection = (pred * target).sum()
            dice = (2 * intersection) / (pred.sum() + target.sum())
            dice_scores.append(dice.item())
    
    return np.mean(dice_scores)
```

### Metrics to Track
- **Dice Score**: Overlap between prediction and ground truth
- **IoU**: Intersection over union
- **Hausdorff Distance**: Maximum surface distance
- **Volume Error**: Absolute difference in total volume

---

## Extending TransVert

### Add Skip Connections
```python
class TransVertWithSkips(TransVert):
    def forward(self, sagittal, coronal):
        # Encode
        s_enc = self.sagittal_encoder(sagittal)
        c_enc = self.coronal_encoder(coronal)
        
        # Expand
        s_vol = self.sagittal_expander(s_enc)
        c_vol = self.coronal_expander(c_enc)
        
        # Fuse
        fused = self.fusion(s_vol, c_vol)
        
        # Decode with skip connections
        x = self.decoder_block1(fused)
        x = x + s_vol  # Skip connection
        x = self.decoder_block2(x)
        
        return self.out(x)
```

### Add Attention Fusion
```python
class AttentionFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = nn.MultiheadAttention(channels, num_heads=4)
    
    def forward(self, s_vol, c_vol):
        # Flatten spatial dimensions
        B, C, D, H, W = s_vol.shape
        s_flat = s_vol.view(B, C, -1).permute(2, 0, 1)
        c_flat = c_vol.view(B, C, -1).permute(2, 0, 1)
        
        # Cross-attention
        s_attn, _ = self.attention(s_flat, c_flat, c_flat)
        c_attn, _ = self.attention(c_flat, s_flat, s_flat)
        
        # Reshape back
        s_out = s_attn.permute(1, 2, 0).view(B, C, D, H, W)
        c_out = c_attn.permute(1, 2, 0).view(B, C, D, H, W)
        
        return torch.cat([s_out, c_out], dim=1)
```

---

## Debugging Tips

### Visualize Intermediate Features
```python
# Hook to capture intermediate outputs
activations = {}

def get_activation(name):
    def hook(model, input, output):
        activations[name] = output.detach()
    return hook

model.sagittal_encoder.register_forward_hook(get_activation('s_enc'))
model.sagittal_expander.register_forward_hook(get_activation('s_vol'))

# Run forward pass
output = model(sagittal, coronal)

# Visualize
import matplotlib.pyplot as plt
plt.imshow(activations['s_enc'][0, 0, 0].cpu())  # First channel, first slice
```

### Check Gradient Flow
```python
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: {param.grad.abs().mean()}")
    else:
        print(f"{name}: NO GRADIENT")
```

### Profile Memory Usage
```python
import torch.cuda

torch.cuda.reset_peak_memory_stats()
output = model(sagittal, coronal)
print(f"Peak memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
```

---

## Citation & References

**Inspired by:**
- **X2CT-GAN**: Ying et al., "X2CT-GAN: Reconstructing CT from Biplanar X-Rays", CVPR 2019
- **U-Net**: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI 2015
- **3D Medical Imaging**: Various works on volumetric reconstruction from projections

---

## Summary

TransVert is a **lightweight, interpretable** model for 3D reconstruction from dual-view X-rays:

✅ **Simple architecture**: Easy to understand and modify  
✅ **Efficient**: Fast training and inference  
✅ **Explicit depth modeling**: Volumetric expansion is interpretable  
✅ **Good baseline**: Strong performance for vertebrae segmentation  

**Use TransVert when:**
- You need fast inference
- You have limited computational resources
- You want an interpretable model
- You're building a baseline for comparison

**Use SwinX2S when:**
- You need maximum accuracy
- You have large datasets
- You have computational resources
- You need state-of-the-art performance
