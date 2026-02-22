"""
TransVert encoder modules – independent 2D-to-thin-3D encoders for each view.
"""
import torch
import torch.nn as nn


class ViewEncoder(nn.Module):
    """Encodes a single 2D X-ray view into a thin 3D feature volume.

    Input:  [B, C, H, W]
    Output: [B, out_channels, 1, H//4, W//4]
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, out_channels, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, H, W] -> [B, C, 1, H, W]
        x = x.unsqueeze(2)
        return self.encoder(x)
