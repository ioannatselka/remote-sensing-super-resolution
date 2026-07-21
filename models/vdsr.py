"""
VDSR model adapted for remote sensing super-resolution.

Original architecture based on:
- Paper: https://arxiv.org/abs/1511.04587 (Kim et al., 2016)
- Reference implementation: https://github.com/Lornatang/VDSR-PyTorch/blob/master/model.py
  (Apache License 2.0)

This file has been modified from the original Apache-2.0-licensed source,
as required by the license. Changes made:
- Adapted for 3-channel RGB input/output (original: single-channel/grayscale).
- Conv2d layers use bias=True (default) instead of the original's bias=False.
- Kernel/padding specified via 'same' padding instead of explicit tuple values.
"""

import torch
from torch import nn
import math


class ConvReLU(nn.Module):
    def __init__(self, channels: int):
        super(ConvReLU, self).__init__()
        self.conv = nn.Conv2d(channels, channels, 3, 1, padding='same')
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = self.relu(out)
        return out


class VDSR(nn.Module):
    def __init__(self):
        super(VDSR, self).__init__()

        """
        Bicubic-upsampled LR image (96x96)
                |
        Conv1: 3 -> 64 channels, kernel 3x3   + ReLU
                |
        Conv2-19: 64 -> 64 channels, kernel 3x3   + ReLU  (18 layers, defined
                  outside the class as ConvReLU, looped here)
                |
        Conv20: 64 -> 3 channels, kernel 3x3   (no ReLU -- this is the "residual")
                |
                + (added back to the original input)
                |
        SR image (96x96)
        """
        # Input layer
        self.conv1 = nn.Sequential(
                nn.Conv2d(3, 64, 3, 1, padding='same'),
                nn.ReLU(inplace=True)
        )

        # Feature trunk blocks
        trunk = []
        for _ in range(18):
                trunk.append(ConvReLU(64))
        self.trunk = nn.Sequential(*trunk)

        # Output layer
        self.conv2 = nn.Conv2d(64, 3, 3, 1, padding='same')

        # Initialize model weights
        self._initialize_weights()

    def forward(self, x):
        identity = x  # keep the original input aside
        out = self.conv1(x)
        out = self.trunk(out)
        out = self.conv2(out)
        out = torch.add(out, identity)  # the residual: add the original input back
        return out

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                module.weight.data.normal_(0.0, math.sqrt(2 / (module.kernel_size[0] * module.kernel_size[1] * module.out_channels)))