import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from usod_dataloader_amp_skeleton import USODDataset, DualStreamDepthNet


def tensor_to_rgb(img: torch.Tensor) -> np.ndarray:
    img = img.detach().cpu().clamp(0, 1)
    img = img.permute(1, 2, 0).numpy()
    return img


def tensor_to_gray(img: torch.Tensor) -> np.ndarray:
    img = img.detach().cpu().squeeze(0).numpy()
    max_val = float(np.max(img))
    min_val = float(np.min(img))
    if max_val > 1.0:
        if max_val > min_val:
            img = (img - min_val) / (max_val - min_val)
        else:
            img = np.zeros_like(img)
    else:
        img = np.clip(img, 0.0, 1.0)
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dual_stream", "rgb_only", "physics_only"], default="dual_stream")
    args = parser.parse_args()
    
    base_dir = Path(r"C:/Users/USER/vs projects/cse437/USOD10k/USOD10k")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = USODDataset(base_dir=str(base_dir), split="VAL")

    model = DualStreamDepthNet(backbone="resnet18").to(device)
    weights_path = Path(f"best_model_{args.mode}.pth")
    if not weights_path.exists():
        raise FileNotFoundError(f"Model not found: {weights_path}. Train with --mode {args.mode} first.")

    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    sample_indices = random.sample(range(len(dataset)), k=4)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for row, idx in enumerate(sample_indices):
        rgb, physics, depth = dataset[idx]

        rgb_b = rgb.unsqueeze(0).to(device)
        physics_b = physics.unsqueeze(0).to(device)

        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
                pred = model(rgb_b, physics_b)

        pred = pred.squeeze(0)

        axes[row, 0].imshow(tensor_to_rgb(rgb))
        axes[row, 0].set_title("RGB")
        physics_gray = physics.mean(dim=0, keepdim=True)
        axes[row, 1].imshow(tensor_to_gray(physics_gray), cmap="inferno")
        axes[row, 1].set_title("Physics Prior")
        axes[row, 2].imshow(tensor_to_gray(depth), cmap="gray")
        axes[row, 2].set_title("GT Depth")
        axes[row, 3].imshow(tensor_to_gray(pred), cmap="gray")
        axes[row, 3].set_title("Pred Depth")

        for col in range(4):
            axes[row, col].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
