import json
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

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


def build_model(config, device):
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

    return model


def train_model(model, train_loader, val_loader, loss_func, optimizer, config, device, checkpoint_dir):
    model_name = config["model"]

    print(f"Training {model_name} model on {device}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    for epoch in range(config["train"]["n_epochs"]):

        # --- Training phase ---
        model.train()
        train_loss = 0.0
        for lr_batch, hr_batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['train']['n_epochs']}"):
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)

            sr_batch = model(lr_batch)             # forward pass
            loss = loss_func(sr_batch, hr_batch)   # loss
            optimizer.zero_grad()                  # zero old gradients
            loss.backward()                        # backpropagation
            optimizer.step()                       # update weights
            train_loss += loss.item()

        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        print(f"Epoch [{epoch + 1}/{config['train']['n_epochs']}], Training Loss: {train_loss:.6f}")

        # --- Validation phase ---
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for lr_batch, hr_batch in val_loader:
                lr_batch = lr_batch.to(device)
                hr_batch = hr_batch.to(device)

                sr_batch = model(lr_batch)
                loss = loss_func(sr_batch, hr_batch)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        print(f"Epoch [{epoch + 1}/{config['train']['n_epochs']}], Val Loss: {val_loss:.6f}")
        print()

        # Save periodic checkpoint if configured
        if config["train"]["save_checkpoint_freq"] > 0 and (epoch + 1) % config["train"]["save_checkpoint_freq"] == 0:
            checkpoint_path = os.path.join(checkpoint_dir, f'model_epoch{epoch + 1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
            }, checkpoint_path)
            print(f"Checkpoint saved at epoch {epoch + 1}")

        # Save the best model so far
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_checkpoint_path = os.path.join(checkpoint_dir, f'best_{model_name}_model.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'best_val_loss': best_val_loss,
            }, best_checkpoint_path)
            print(f"Best model saved at epoch {epoch + 1} with validation loss {val_loss:.6f}")

        # Save the loss history for later plotting
        losses_path = os.path.join(checkpoint_dir, f'{model_name}losses.json')
        with open(losses_path, 'w') as f:
            json.dump({
                'model_name': model_name,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'best_val_loss': best_val_loss
            }, f)


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    config = load_config("configs.json")

    checkpoint_dir = os.path.join(config["paths"]["checkpoints"], config["model"])
    os.makedirs(checkpoint_dir, exist_ok=True)
    results_dir = os.path.join(config["paths"]["results"], config["model"])
    os.makedirs(results_dir, exist_ok=True)

    model = build_model(config, device)

    hr_norm = config["datasets"]["hr_normalization"]

    train_dataset = SRDataset(
        config["datasets"]["train_json"],
        hr_normalization=hr_norm,
        upscale_lr=config["datasets"]["upscale_lr"]
    )
    val_dataset = SRDataset(
        config["datasets"]["val_json"],
        hr_normalization=hr_norm,
        upscale_lr=config["datasets"]["upscale_lr"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["datasets"]["batch_size"],
        shuffle=True,
        num_workers=config["datasets"]["num_workers"],
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["datasets"]["batch_size"],
        shuffle=False,
        num_workers=config["datasets"]["num_workers"],
        pin_memory=True
    )

    if config["train"]["loss_function"] == "MSE":
        loss_func = nn.MSELoss()
    elif config["train"]["loss_function"] == "L1":
        loss_func = nn.L1Loss()
    else:
        raise ValueError(f"Unknown loss function: {config['train']['loss_function']}")

    optimizer = optim.Adam(model.parameters(), lr=config["train"]["learning_rate"])

    train_model(model, train_loader, val_loader, loss_func, optimizer, config, device, checkpoint_dir)
    print("Training completed!")