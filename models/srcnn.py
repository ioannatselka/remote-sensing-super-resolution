from torch import nn

"""
SRCNN model, adapted for remote sensing super-resolution.

Original architecture: https://github.com/yjn870/SRCNN-pytorch/blob/master/models.py
(no license specified in the original repository)

Modifications from the original:
- Replaced bicubic pre-upsampling with PixelShuffle-based upsampling,
  so all convolutions operate at LR resolution (24x24) instead of upsampled
  resolution, reducing compute.
- Output channels of the final conv layer scaled to 3 * (scale_factor^2) to
  match PixelShuffle's channel requirement.
"""


class SRCNN(nn.Module):
    def __init__(self, scale_factor=4):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=2)
        self.conv3 = nn.Conv2d(32, 3 * (scale_factor ** 2), kernel_size=5, padding=2)

        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.conv1(x))   # 24x24x64
        x = self.relu(self.conv2(x))   # 24x24x32
        x = self.conv3(x)              # 24x24x48
        x = self.pixel_shuffle(x)      # 96x96x3
        return x