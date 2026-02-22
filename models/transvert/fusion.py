"""
Feature fusion module – concatenates two expanded feature volumes.
"""
import torch
import torch.nn as nn


class FeatureFusion(nn.Module):
    """Concatenation-based fusion of two 3D feature volumes along the channel dim.

    Input:  two tensors of shape [B, C, D, H, W]
    Output: [B, 2*C, D, H, W]
    """

    def forward(self, vol_a: torch.Tensor, vol_b: torch.Tensor) -> torch.Tensor:
        return torch.cat([vol_a, vol_b], dim=1)
