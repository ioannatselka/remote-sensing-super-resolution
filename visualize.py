"""
Generates a side-by-side comparison image: LR input, outputs from all 8
trained models, and the HR ground truth, for a chosen test-set image.

Usage:
    python visualize.py
"""

import json
import os

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms.functional as FT
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from models.srcnn import SRCNN
from models.fsrcnn import FSRCNN
from models.vdsr import VDSR
from models.srresnet import SRResNet
from models.edsr import EDSR
from models.rcan import RCAN
from models.rrdbnet import RRDBNet
from models.hat import HAT
from utils import normalized_tensor_to_pil, pil_to_normalized_tensor

models_classes = {
    "srcnn": SRCNN,
    "fsrcnn": FSRCNN,
    "vdsr": VDSR,
    "srresnet": SRResNet,
    "edsr": EDSR,
    "rcan": RCAN,
    "realesrgan": RRDBNet,
    "hat": HAT
}


def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)


def load_all_models(config, device):
    loaded_models = {}

    for model_name, model_class in models_classes.items():

        if model_name == "hat":
            model = HAT(
                img_size=24,
                upscale=4,
                upsampler='pixelshuffle',
                window_size=8,
                depths=(6, 6, 6, 6),
                num_heads=(6, 6, 6, 6),
                embed_dim=96
            ).to(device)
        else:
            model = model_class().to(device)

        checkpoint_path = os.path.join(
            config["paths"]["checkpoints"],
            model_name,
            f"best_{model_name}_model.pth"
        )
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()

        loaded_models[model_name] = model

    return loaded_models


def visualize(image_path, models, device, save_path):

    img = Image.open(image_path)

    hr_img = FT.center_crop(img, 96)
    lr_img = FT.resize(hr_img, 24)

    lr_tensor = pil_to_normalized_tensor(lr_img).unsqueeze(0).to(device)

    sr_images = {}
    with torch.no_grad():
        for model_name, model in models.items():
            if model_name in ["srcnn", "fsrcnn", "vdsr"]:
                lr_input = FT.resize(lr_img, 96)
                lr_input = pil_to_normalized_tensor(lr_input).unsqueeze(0).to(device)
            else:
                lr_input = lr_tensor

            sr = model(lr_input)
            sr_images[model_name] = sr

    n_models = len(sr_images)
    n_model_cols = (n_models + 1) // 2 
    n_cols = 1 + n_model_cols + 1   
    n_rows = 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3 * n_rows))

    title_color = 'white'  

    for r in range(n_rows):
        axes[r, 0].axis('off')
        axes[r, -1].axis('off')


    lr_inset = inset_axes(axes[0, 0], width="100%", height="100%",
                           bbox_to_anchor=(0, -0.5, 1, 1),
                           bbox_transform=axes[0, 0].transAxes, loc='center')
    lr_inset.imshow(lr_img)
    lr_inset.set_title("LR (24x24)", color=title_color)
    lr_inset.axis('off')

    hr_inset = inset_axes(axes[0, -1], width="100%", height="100%",
                           bbox_to_anchor=(0, -0.5, 1, 1),
                           bbox_transform=axes[0, -1].transAxes, loc='center')
    hr_inset.imshow(hr_img)
    hr_inset.set_title("HR (96x96)", color=title_color)
    hr_inset.axis('off')


    for idx, (model_name, sr) in enumerate(sr_images.items()):
        row = idx // n_model_cols
        col = 1 + (idx % n_model_cols)

        sr_pil = normalized_tensor_to_pil(sr.squeeze(0))
        axes[row, col].imshow(sr_pil)
        axes[row, col].set_title(model_name.upper(), color=title_color)
        axes[row, col].axis('off')

    plt.savefig(save_path, transparent=True, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config = load_config("configs.json")

    models = load_all_models(config, device)

    with open("test_images.json") as f:
        test_paths = json.load(f)

    image_index = 230  # pick any index into the test set, or use random.choice(test_paths)
    image_path = test_paths[image_index]

    image_name = os.path.splitext(os.path.basename(image_path))[0]
    comparisons_dir = os.path.join(config["paths"]["results"], "comparisons")
    os.makedirs(comparisons_dir, exist_ok=True)

    save_path = os.path.join(comparisons_dir, f"{image_name}_comparison.png")

    visualize(image_path, models, device, save_path)