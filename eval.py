
import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips

from datasets import SRDataset
from models.srcnn import SRCNN
from models.fsrcnn import FSRCNN
from models.vdsr import VDSR
from models.srresnet import SRResNet
from models.edsr import EDSR
from models.rcan import RCAN
from models.rrdbnet import RRDBNet
from models.hat import HAT


def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)


def load_model(config, checkpoint_dir, device):
    model_name = config["model"]

    if model_name == "srresnet":
        model = SRResNet().to(device)
    elif model_name == "srcnn":
        model = SRCNN().to(device)
    elif model_name == "fsrcnn":
        model = FSRCNN().to(device)
    elif model_name == "vdsr":
        model = VDSR().to(device)
    elif model_name == "edsr":
        model = EDSR().to(device)
    elif model_name == "rcan":
        model = RCAN().to(device)
    elif model_name == "realesrgan":
        model = RRDBNet().to(device)
    elif model_name == "hat":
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
        raise ValueError(f"Unknown model name in config: {model_name}")

    checkpoint_path = os.path.join(checkpoint_dir, f"best_{model_name}_model.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model


def tensor_to_numpy(tensor):
    """Convert a (1, C, H, W) tensor to a (H, W, C) numpy array for skimage."""
    return tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()


def calculate_psnr(sr, hr):
    sr_np = tensor_to_numpy(sr)
    hr_np = tensor_to_numpy(hr)
    return psnr(hr_np, sr_np, data_range=1.0)


def calculate_ssim(sr, hr):
    sr_np = tensor_to_numpy(sr)
    hr_np = tensor_to_numpy(hr)
    return ssim(hr_np, sr_np, channel_axis=2, data_range=1.0)


def evaluate_model(model, test_loader, config, loss_func, device, results_dir):
    model.eval()
    test_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_lpips = 0.0
    lpips_fn = lpips.LPIPS(net='vgg').to(device)

    with torch.no_grad():
        for lr, hr in tqdm(test_loader, desc="Evaluating"):
            lr = lr.to(device)
            hr = hr.to(device)

            sr = model(lr)

            loss = loss_func(sr, hr)
            total_psnr += calculate_psnr(sr, hr)
            total_ssim += calculate_ssim(sr, hr)
            total_lpips += lpips_fn(sr, hr).item()

            test_loss += loss.item()

    avg_psnr = total_psnr / len(test_loader)
    avg_ssim = total_ssim / len(test_loader)
    avg_lpips = total_lpips / len(test_loader)

    print("Overall Metrics:")
    print(f"Total Loss: {test_loss:.4f}")
    print(f"PSNR: {avg_psnr:.4f}")
    print(f"SSIM: {avg_ssim:.4f}")
    print(f"LPIPS: {avg_lpips:.4f}")

    results = {
        'model': config['model'],
        'total_loss': float(test_loss),
        'psnr': float(avg_psnr),
        'ssim': float(avg_ssim),
        'lpip': float(avg_lpips)
    }

    results_path = os.path.join(results_dir, f"{config['model']}_eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"Results saved to: {results_path}")

    return results


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config = load_config("configs.json")
    loss_func = nn.MSELoss()

    checkpoint_dir = os.path.join(config["paths"]["checkpoints"], config["model"])
    results_dir = os.path.join(config["paths"]["results"], config["model"])
    os.makedirs(results_dir, exist_ok=True)

    test_dataset = SRDataset(
        config["datasets"]["test_json"],
        hr_normalization=config["datasets"]["hr_normalization"],
        upscale_lr=config["datasets"]["upscale_lr"]
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,  
        shuffle=False   
    )

    model = load_model(config, checkpoint_dir, device)

    evaluate_model(model, test_loader, config, loss_func, device, results_dir)