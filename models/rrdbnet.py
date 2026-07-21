"""
RRDBNet model — the generator backbone used in Real-ESRGAN.

Original architecture from:
- Paper: https://arxiv.org/abs/2107.10833 (Wang et al., 2021, Real-ESRGAN)
- Reference implementation:
  https://github.com/XPixelGroup/BasicSR
  (Apache License 2.0)

Modifications from the reference implementation:
- Removed the pixel_unshuffle preprocessing step used in the original for
  scale=2 and scale=1 cases; this project only uses scale=4.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    """
    Residual Dense Block.
    Each layer takes as input ALL previous features (dense connections).

    x -> conv1 -> x1
    cat(x, x1) -> conv2 -> x2
    cat(x, x1, x2) -> conv3 -> x3
    cat(x, x1, x2, x3) -> conv4 -> x4
    cat(x, x1, x2, x3, x4) -> conv5 -> out
    out * 0.2 + x  (residual scaling)
    """
    def __init__(self, num_feat=64, num_grow_ch=32):
        super(ResidualDenseBlock, self).__init__()

        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))
        return x5 * 0.2 + x  # residual scaling


class RRDB(nn.Module):
    """
    Residual in Residual Dense Block.
    3 ResidualDenseBlocks in sequence with a skip connection.
    """
    def __init__(self, num_feat=64, num_grow_ch=32):
        super(RRDB, self).__init__()

        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x  # residual scaling


class RRDBNet(nn.Module):
    """
    RRDBNet.

    LR image (24x24)
          |
    conv_first (head)
          |
    N x RRDB blocks (body)
          |
    conv_body + global skip connection
          |
    2x nearest interpolate + Conv (upsample x2)
    2x nearest interpolate + Conv (upsample x2)
    total: 4x upscaling
          |
    conv_hr + conv_last -> SR image (96x96)
    """
    def __init__(
        self,
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=4
    ):
        super(RRDBNet, self).__init__()

        # Head
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)

        # Body: N RRDB blocks
        self.body = nn.Sequential(
            *[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch)
              for _ in range(num_block)]
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)

        # Tail: upsampling with nearest interpolation
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        # Head
        feat = self.conv_first(x)

        # Body + global skip connection
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        # Tail: 2x + 2x upscaling with nearest interpolation
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))

        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out