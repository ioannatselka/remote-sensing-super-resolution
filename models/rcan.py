"""
RCAN model, adapted for remote sensing super-resolution.

Original architecture from:
- Paper: https://arxiv.org/abs/1807.02758 (Zhang et al., ECCV 2018)
- Reference implementation: https://github.com/yulunzhang/RCAN
  (no license file found in the original repository). The official
  repo notes its code is built on EDSR (PyTorch), which is MIT-licensed.

Modifications from the reference implementation:
- Input normalization is handled separately in this project's
  data pipeline (see utils.py).
- Adapted configuration for this project.
"""

import torch.nn as nn


class CALayer(nn.Module):
    """
    Channel Attention Layer.
    Learns to weight each channel differently based on its importance.
    """
    def __init__(self, n_feats=64, reduction=16):
        super(CALayer, self).__init__()

        # "Squeeze": global average pooling, one value per channel
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # "Excitation": learns which channels matter most
        self.conv_du = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // reduction, 1),  # downscale
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats // reduction, n_feats, 1),  # upscale
            nn.Sigmoid()  # [0,1] weight per channel
        )

    def forward(self, x):
        y = self.avg_pool(x)   # [B, C, H, W] -> [B, C, 1, 1]
        y = self.conv_du(y)    # [B, C, 1, 1] -> [B, C, 1, 1] (weights)
        return x * y           # scale each channel by its weight


class RCAB(nn.Module):
    """
    Residual Channel Attention Block.
    Conv -> ReLU -> Conv -> CALayer -> skip connection
    """
    def __init__(self, n_feats=64, kernel_size=3, reduction=16):
        super(RCAB, self).__init__()

        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2),
            CALayer(n_feats, reduction)
            # note: no BatchNorm (as in EDSR)
        )

    def forward(self, x):
        res = self.body(x)
        res += x  # skip connection
        return res


class ResidualGroup(nn.Module):
    """
    Residual Group: M RCAB blocks + one Conv + skip connection.
    """
    def __init__(self, n_feats=64, kernel_size=3, reduction=16, n_resblocks=20):
        super(ResidualGroup, self).__init__()

        self.body = nn.Sequential(
            *[RCAB(n_feats=n_feats, kernel_size=kernel_size, reduction=reduction)
              for _ in range(n_resblocks)],
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2)
        )

    def forward(self, x):
        res = self.body(x)
        res += x  # skip connection
        return res


class RCAN(nn.Module):
    """
    Residual Channel Attention Network.

    LR image (24x24)
          |
    Head conv
          |
    N x Residual Groups (body)
          |
    Conv + global skip connection
          |
    2x PixelShuffle blocks (tail) -> 4x upscaling
          |
    Final conv -> SR image (96x96)
    """
    def __init__(
        self,
        n_resgroups=10,   # number of Residual Groups
        n_resblocks=20,    # number of RCAB blocks per group
        n_feats=64,        # number of channels
        reduction=16,      # reduction ratio for Channel Attention
        scale=4,           # scaling factor
        n_colors=3          # RGB
    ):
        super(RCAN, self).__init__()

        kernel_size = 3

        self.head = nn.Conv2d(n_colors, n_feats, kernel_size, padding=kernel_size // 2)

        self.body = nn.Sequential(
            *[ResidualGroup(n_feats=n_feats, kernel_size=kernel_size,
                            reduction=reduction, n_resblocks=n_resblocks)
              for _ in range(n_resgroups)],
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2)
        )

        self.tail = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * 4, kernel_size, padding=kernel_size // 2),
            nn.PixelShuffle(2),   # 2x upscaling
            nn.Conv2d(n_feats, n_feats * 4, kernel_size, padding=kernel_size // 2),
            nn.PixelShuffle(2),   # 2x upscaling -> total 4x
            nn.Conv2d(n_feats, n_colors, kernel_size, padding=kernel_size // 2)
        )

    def forward(self, x):
        x = self.head(x)    # head

        res = self.body(x)  # body
        res += x            # global skip connection

        x = self.tail(res)  # tail (upscaling)
        return x