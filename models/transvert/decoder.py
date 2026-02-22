"""
3D decoder – upsamples fused features into the final output volume.
"""
import torch
import torch.nn as nn


class VolumeDecoder(nn.Module):
    """Decodes fused 3D features to the reconstruction volume.

    Two transposed-conv stages (each 2x) followed by refinement and a projection head.

    Input:  [B, in_channels, D, H, W]
    Output: [B, out_channels, 4D, 4H, 4W]
    """

    def __init__(self, in_channels: int = 64, out_channels: int = 1):
        super().__init__()
        mid = in_channels // 2
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(in_channels, in_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(in_channels),

            nn.ConvTranspose3d(in_channels, mid, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(mid),

            nn.Conv3d(mid, mid, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm3d(mid),

            nn.Conv3d(mid, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)
