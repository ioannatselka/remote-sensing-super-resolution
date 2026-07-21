import json
import random

from PIL import Image
import torchvision.transforms.functional as FT
from torch.utils.data import Dataset

from utils import pil_to_normalized_tensor, pil_to_neg1_1_tensor


class SRDataset(Dataset):
    """
    Dataset for super-resolution training/evaluation.

    Loads a list of HR image paths from a JSON file, and on each __getitem__
    call takes a random 96x96 crop, downsamples it to produce the LR input,
    and returns the (LR, HR) tensor pair.
    """

    def __init__(self, image_paths_json, hr_normalization, upscale_lr=False):
        """
        :param image_paths_json: path to a JSON file containing a list of HR image file paths
        :param hr_normalization: normalization to apply to the HR image,
            either "imagenet" (ImageNet mean/std) or "neg1_1" (scaled to [-1, 1])
        :param upscale_lr: if True, bicubic-upsample the LR image back to 96x96
            (needed for models such as VDSR that don't perform their own upscaling)
        """
        self.hr_normalization = hr_normalization
        self.upscale_lr = upscale_lr

        with open(image_paths_json) as f:
            self.image_paths = json.load(f)

    def __len__(self):
        """
        This method is required to be defined for use in the PyTorch DataLoader.

        :return: size of this data (in number of images)
        """
        return len(self.image_paths)

    def __getitem__(self, i):
        img = Image.open(self.image_paths[i])


        top = random.randint(0, 256 - 96)
        left = random.randint(0, 256 - 96)
        hr_img = FT.crop(img, top, left, 96, 96)

        lr_img = FT.resize(hr_img, 24)
        if self.upscale_lr:
            lr_img = FT.resize(lr_img, 96)

        lr_img = pil_to_normalized_tensor(lr_img)

        if self.hr_normalization == "imagenet":
            hr_img = pil_to_normalized_tensor(hr_img)
        elif self.hr_normalization == "neg1_1":
            hr_img = pil_to_neg1_1_tensor(hr_img)

        return lr_img, hr_img