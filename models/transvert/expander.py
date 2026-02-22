"""
Volumetric expander – converts thin 3D features to full 3D volumes via progressive upsampling.
"""
import torch
import torch.nn as nn


class VolumetricExpander(nn.Module):
    """Expands a depth-1 feature volume to a target depth via transposed convolutions.

    Input:  [B, C, 1, H, W]
    Output: [B, C, target_depth, H, W]
    """

    def __init__(self, target_depth: int = 16, channels: int = 32):
        super().__init__()
        self.target_depth = target_depth

        # Build progressive depth-upsampling layers (each doubles depth)
        num_steps = 0
        d = 1
        while d < target_depth:
            d *= 2
            num_steps += 1

        layers = []
        for _ in range(num_steps):
            layers.append(nn.ConvTranspose3d(channels, channels, kernel_size=(2, 1, 1), stride=(2, 1, 1)))
            layers.append(nn.ReLU(inplace=True))
        self.expand = nn.Sequential(*layers)

        self.refine = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.expand(x)
        # Crop to exact target depth if needed
        if x.shape[2] > self.target_depth:
            start = (x.shape[2] - self.target_depth) // 2
            x = x[:, :, start : start + self.target_depth, :, :]
        return self.refine(x)
