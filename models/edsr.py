"""
EDSR model, adapted for remote sensing super-resolution.

Original architecture from:
- Paper: https://arxiv.org/abs/1707.02921 (Lim et al., CVPRW 2017)
- Reference implementation: https://github.com/sanghyun-son/EDSR-PyTorch
  (MIT License)

Modifications from the reference implementation:
- Fixed configuration for this project.
- Head/body/tail structure re-implemented directly with nn.Sequential.
"""

import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, n_feats=64, kernel_size=3, res_scale=0.1):
        super(ResidualBlock, self).__init__()

        self.res_scale = res_scale  

        self.block = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2)
        )

    def forward(self, x):
        residual = x
        out = self.block(x)
        out = out * self.res_scale
        return out + residual


class EDSR(nn.Module):
    def __init__(
        self,
        n_resblocks=16,   # number of residual blocks (baseline: 16, large: 32)
        n_feats=64,        # number of channels (baseline: 64, large: 256)
        scale=4,           # upscaling factor
        n_colors=3          # RGB
    ):
        super(EDSR, self).__init__()

        self.head = nn.Conv2d(n_colors, n_feats, 3, padding=1)

        self.body = nn.Sequential(
            *[ResidualBlock(n_feats=n_feats) for _ in range(n_resblocks)],
            nn.Conv2d(n_feats, n_feats, 3, padding=1)  # final conv after blocks
        )

        self.tail = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * 4, 3, padding=1),  # x2 upscaling
            nn.PixelShuffle(2),
            nn.Conv2d(n_feats, n_feats * 4, 3, padding=1),  # x2 upscaling
            nn.PixelShuffle(2),
            nn.Conv2d(n_feats, n_colors, 3, padding=1)       # final conv -> RGB
        )

    def forward(self, x):
        x = self.head(x)      
        res = self.body(x)    
        res += x              
        x = self.tail(res)    
        return x