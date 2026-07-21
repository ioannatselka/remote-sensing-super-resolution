"""
FSRCNN model, adapted for remote sensing super-resolution.

Original architecture based on:
- https://github.com/Lornatang/FSRCNN-PyTorch/blob/master/model.py
  (Apache License 2.0 — https://github.com/Lornatang/FSRCNN-PyTorch/blob/master/LICENSE)
- https://github.com/ioannatselka/SuperRes-MODIS-Sen2/blob/main/models/fsrcnn.py

This file has been modified from the original Apache-2.0-licensed source. Changes made:
- 3-channel RGB input/output (original: single-channel/grayscale).
- Replaced the final deconvolution (ConvTranspose2d) upsampling layer with
  a PixelShuffle-based upsampling layer.
- Kernel/padding specified via 'same' padding instead of explicit values.
"""

from torch import nn
import torch


class FSRCNN(nn.Module):
    def __init__(self, scale_factor=4):
        super(FSRCNN, self).__init__()

        # Feature extraction
        self.feature_extraction = nn.Sequential(
            nn.Conv2d(3, 56, kernel_size=5, padding='same'),
            nn.PReLU()
        )

        # Shrinking
        self.shrink = nn.Sequential(
            nn.Conv2d(56, 12, kernel_size=1, padding='same'),
            nn.PReLU()
        )

        # Mapping (4 conv layers)
        self.map = nn.Sequential(
            nn.Conv2d(12, 12, kernel_size=3, padding='same'),
            nn.PReLU(),
            nn.Conv2d(12, 12, kernel_size=3, padding='same'),
            nn.PReLU(),
            nn.Conv2d(12, 12, kernel_size=3, padding='same'),
            nn.PReLU(),
            nn.Conv2d(12, 12, kernel_size=3, padding='same'),
            nn.PReLU()
        )

        # Expanding
        self.expand = nn.Sequential(
            nn.Conv2d(12, 56, kernel_size=1, padding='same'),
            nn.PReLU()
        )

        
        self.conv_final = nn.Conv2d(56, 3 * (scale_factor ** 2), kernel_size=9, padding='same')
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)

        self._initialize_weights()

    def forward(self, x):
        x = self.feature_extraction(x)  # 24x24x56
        x = self.shrink(x)              # 24x24x12
        x = self.map(x)                 # 24x24x12
        x = self.expand(x)              # 24x24x56
        x = self.conv_final(x)          # 24x24x48 
        x = self.pixel_shuffle(x)       # 96x96x3
        return x

    def _initialize_weights(self):
        """Initialize weights similar to the original FSRCNN."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        nn.init.normal_(self.conv_final.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.conv_final.bias)