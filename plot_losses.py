import json
import matplotlib.pyplot as plt
import os
import numpy as np


models = ["srcnn", "fsrcnn", "vdsr", "srresnet", "edsr", "rcan", "realesrgan", "hat"]


all_data = {}
for model_name in models:
    losses_path = os.path.join("checkpoints", model_name, f"{model_name}losses.json")
    
    if os.path.exists(losses_path):
        with open(losses_path) as f:
            all_data[model_name] = json.load(f)
        print(f"Loaded {model_name}: {len(all_data[model_name]['train_losses'])} epochs")
    else:
        print(f"Skipping {model_name} — no losses file found")

print("\n" + "="*60)
print("FINAL LOSSES:")
print("="*60)
for model_name, data in all_data.items():
    print(f"{model_name.upper():12} Train: {data['train_losses'][-1]:.6f}  |  Val: {data['val_losses'][-1]:.6f}")
print("="*60 + "\n")

n_models = len(all_data)
n_cols = 4
n_rows = 2

fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 10))
axes = axes.flatten()

for idx, (model_name, data) in enumerate(all_data.items()):
    ax = axes[idx]
    epochs = range(1, len(data['train_losses']) + 1)
    
    ax.plot(epochs, data['train_losses'], label='Train', linewidth=2, color='blue')
    ax.plot(epochs, data['val_losses'], label='Val', linewidth=2, color='orange')
    
    ax.set_title(f"{model_name.upper()}", fontsize=14, fontweight='bold')
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Loss', fontsize=11)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

for idx in range(len(all_data), len(axes)):
    axes[idx].set_visible(False)

plt.tight_layout()

results_dir = "results"
os.makedirs(results_dir, exist_ok=True)
plt.savefig(os.path.join(results_dir, "training_curves_all_models.png"), dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(os.path.join(results_dir, "training_curves_all_models.pdf"), bbox_inches='tight', facecolor='white')

print(f"Plots saved to {results_dir}/training_curves_all_models.png and .pdf")
plt.show()