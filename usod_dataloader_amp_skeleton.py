import argparse
import csv
import os
import random
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageEnhance
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
from torchvision import models, transforms as T


def _resolve_dir(base_dir: Path, split: str, name: str) -> Path:
    direct = base_dir / split / name
    nested = base_dir / split / name / name
    if nested.exists():
        return nested
    return direct


class USODDataset(Dataset):
    def __init__(self, base_dir: str, split: str = "TR", size: Tuple[int, int] = (320, 320)):
        self.base_dir = Path(base_dir)
        self.split = split
        self.size = size
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        self.rgb_dir = _resolve_dir(self.base_dir, split, "RGB")
        self.physics_dir = self.base_dir / split / "physics"
        self.depth_dir = _resolve_dir(self.base_dir, split, "depth")

        if not self.rgb_dir.exists():
            raise FileNotFoundError(f"RGB directory not found: {self.rgb_dir}")
        if not self.physics_dir.exists():
            raise FileNotFoundError(
                f"Physics directory not found: {self.physics_dir}. Run physics_prior_precompute.py first."
            )
        if not self.depth_dir.exists():
            raise FileNotFoundError(f"Depth directory not found: {self.depth_dir}")

        image_exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
        files = []
        for ext in image_exts:
            files.extend(self.rgb_dir.glob(ext))
        self.rgb_files = sorted(files)

        if len(self.rgb_files) == 0:
            raise RuntimeError(f"No RGB images found in: {self.rgb_dir}")

    def __len__(self) -> int:
        return len(self.rgb_files)

    def __getitem__(self, idx: int):
        rgb_path = self.rgb_files[idx]
        physics_path = self.physics_dir / rgb_path.name
        depth_path = self.depth_dir / rgb_path.name

        if not physics_path.exists():
            raise FileNotFoundError(f"Physics file not found: {physics_path}")
        if not depth_path.exists():
            raise FileNotFoundError(f"Depth file not found: {depth_path}")

        rgb = Image.open(rgb_path).convert("RGB")
        physics = Image.open(physics_path).convert("RGB")
        depth_np = cv2.imread(str(depth_path), cv2.IMREAD_ANYDEPTH)
        if depth_np is None:
            depth_np = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE)
        if depth_np is None:
            raise FileNotFoundError(f"Depth file not found or unreadable: {depth_path}")

        depth_np = depth_np.astype(np.float32)
        if depth_np.ndim == 3:
            depth_np = depth_np[:, :, 0]
        max_val = float(depth_np.max())
        if max_val > 0:
            depth_np = depth_np / max_val


        rgb = TF.resize(rgb, self.size, interpolation=InterpolationMode.BILINEAR)
        physics = TF.resize(physics, self.size, interpolation=InterpolationMode.NEAREST)
        depth_np = cv2.resize(depth_np, (self.size[1], self.size[0]), interpolation=cv2.INTER_NEAREST)

        
        if self.split.upper() == "TR":
            if torch.rand(1).item() < 0.5:
                rgb = TF.hflip(rgb)
                physics = TF.hflip(physics)
                depth_np = np.ascontiguousarray(depth_np[:, ::-1])

            if random.random() < 0.3:
                rgb = TF.vflip(rgb)
                physics = TF.vflip(physics)
                depth_np = np.ascontiguousarray(depth_np[::-1, :])

            if random.random() < 0.5:
                crop_size = 224
                max_y = self.size[0] - crop_size
                max_x = self.size[1] - crop_size
                top = random.randint(0, max_y)
                left = random.randint(0, max_x)
                rgb = rgb.crop((left, top, left + crop_size, top + crop_size))
                physics = physics.crop((left, top, left + crop_size, top + crop_size))
                depth_np = depth_np[top : top + crop_size, left : left + crop_size]
                rgb = TF.resize(rgb, self.size, interpolation=InterpolationMode.BILINEAR)
                physics = TF.resize(physics, self.size, interpolation=InterpolationMode.NEAREST)
                depth_np = cv2.resize(depth_np, (self.size[1], self.size[0]), interpolation=cv2.INTER_NEAREST)

            if random.random() < 0.5:
                brightness_factor = random.uniform(0.8, 1.2)
                contrast_factor = random.uniform(0.8, 1.2)
                rgb = ImageEnhance.Brightness(rgb).enhance(brightness_factor)
                rgb = ImageEnhance.Contrast(rgb).enhance(contrast_factor)

        rgb = TF.to_tensor(rgb)
        rgb = self.normalize(rgb)  
        physics = TF.to_tensor(physics)  
        depth = torch.from_numpy(depth_np).unsqueeze(0)

        return rgb, physics, depth


def create_dataloaders(base_dir: str, batch_size: int = 16, num_workers: int = 4):
    train_dataset = USODDataset(base_dir=base_dir, split="TR")
    val_dataset = USODDataset(base_dir=base_dir, split="VAL")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


class ConvBlock(torch.nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = torch.nn.Sequential(
            torch.nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            torch.nn.BatchNorm2d(out_ch),
            torch.nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class PhysicsAttentionFusion(torch.nn.Module):
    """Squeeze-and-Excitation style channel attention fusion."""
    def __init__(self, channels: int):
        super().__init__()
        reduction = 16
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        self.fc1 = torch.nn.Linear(channels, max(1, channels // reduction), bias=True)
        self.relu = torch.nn.ReLU(inplace=True)
        self.fc2 = torch.nn.Linear(max(1, channels // reduction), channels, bias=True)
        self.sigmoid = torch.nn.Sigmoid()
        self.fusion_conv = torch.nn.Sequential(
            torch.nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            torch.nn.BatchNorm2d(channels),
            torch.nn.ReLU(inplace=True),
        )

    def forward(self, rgb_feat: torch.Tensor, phy_feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = rgb_feat.shape
        gap = self.pool(rgb_feat).view(b, c)
        attention = self.fc1(gap)
        attention = self.relu(attention)
        attention = self.fc2(attention)
        attention = self.sigmoid(attention).view(b, c, 1, 1)
        
        phy_weighted = phy_feat * attention
        fused = torch.cat([rgb_feat, phy_weighted], dim=1)
        fused = self.fusion_conv(fused)
        return fused


class DualStreamDepthNet(torch.nn.Module):
    def __init__(self, backbone: str = "resnet18"):
        super().__init__()
        if backbone == "mobilenet_v2":
            rgb_backbone = models.mobilenet_v2(weights=None)
            self.rgb_encoder = rgb_backbone.features
            rgb_out_ch = 1280
        elif backbone == "resnet18":
            rgb_backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.rgb_encoder = torch.nn.Sequential(
                rgb_backbone.conv1,
                rgb_backbone.bn1,
                rgb_backbone.relu,
                rgb_backbone.maxpool,
                rgb_backbone.layer1,
                rgb_backbone.layer2,
                rgb_backbone.layer3,
                rgb_backbone.layer4,
            )
            rgb_out_ch = 512
        else:
            raise ValueError("Unsupported backbone. Use 'resnet18' or 'mobilenet_v2'.")

        self.physics_encoder = torch.nn.Sequential(
            ConvBlock(3, 32),
            torch.nn.MaxPool2d(2),
            ConvBlock(32, 64),
            torch.nn.MaxPool2d(2),
            ConvBlock(64, 128),
            torch.nn.MaxPool2d(2),
            ConvBlock(128, 256),
            torch.nn.MaxPool2d(2),
            ConvBlock(256, rgb_out_ch),
            torch.nn.MaxPool2d(2),
        )

        self.fusion = PhysicsAttentionFusion(rgb_out_ch)

        self.dec1 = ConvBlock(rgb_out_ch, 256)
        self.dec2 = ConvBlock(256, 128)
        self.dec3 = ConvBlock(128, 64)
        self.dec4 = ConvBlock(64, 32)
        self.out_conv = torch.nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, rgb, physics):
        rgb_feat = self.rgb_encoder(rgb)
        phy_feat = self.physics_encoder(physics)

        x = self.fusion(rgb_feat, phy_feat)

        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec1(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec2(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec3(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec4(x)
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.out_conv(x)
        x = torch.sigmoid(x)  # FIXED
        return x


def train_one_epoch(model, loader, optimizer, scaler, device, mode="dual"):
    model.train()
    running_loss = 0.0
    counted_batches = 0
    skipped_batches = 0
    for rgb, physics, depth in loader:
        rgb = rgb.to(device, non_blocking=True)
        physics = physics.to(device, non_blocking=True)
        depth = depth.to(device, non_blocking=True)

        if mode == "rgb_only":
            physics = torch.zeros_like(physics)
        elif mode == "physics_only":
            rgb = torch.zeros_like(rgb)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            pred = model(rgb, physics)
            loss = depth_loss_function(pred, depth)

        if loss.item() > 10.0:
            print("[WARN] Skipping batch due to high loss:", f"{loss.item():.6f}")
            skipped_batches += 1
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        counted_batches += 1

    return running_loss / max(1, counted_batches), counted_batches, skipped_batches  


def validate(model, loader, device, mode="dual"):
    model.eval()
    running_loss = 0.0
    counted_batches = 0
    metrics_sum = {"abs_rel": 0.0, "rmse": 0.0, "delta1": 0.0, "delta2": 0.0, "delta3": 0.0}
    with torch.no_grad():
        for rgb, physics, depth in loader:
            rgb = rgb.to(device, non_blocking=True)
            physics = physics.to(device, non_blocking=True)
            depth = depth.to(device, non_blocking=True)

            if mode == "rgb_only":
                physics = torch.zeros_like(physics)
            elif mode == "physics_only":
                rgb = torch.zeros_like(rgb)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(rgb, physics)
                loss = depth_loss_function(pred, depth)
                batch_metrics = compute_metrics(pred, depth)

            running_loss += loss.item()  
            counted_batches += 1 
            for key in metrics_sum:
                metrics_sum[key] += batch_metrics[key]

    metrics_avg = {key: metrics_sum[key] / max(1, counted_batches) for key in metrics_sum}
    return running_loss / max(1, counted_batches), metrics_avg 


def compute_metrics(pred, target, threshold=1.25):
    """
    Compute standard depth estimation metrics.
    pred and target are torch tensors, values in [0,1].
    Returns dict with: abs_rel, rmse, delta1, delta2, delta3
    """
    mask = target >= 0.01
    pred = pred[mask]
    target = target[mask]
    if pred.numel() == 0:
        return {"abs_rel": 0.0, "rmse": 0.0, "delta1": 0.0, "delta2": 0.0, "delta3": 0.0}

    abs_rel = torch.mean(torch.abs(pred - target) / target)
    rmse = torch.sqrt(torch.mean((pred - target) ** 2))

    pred_safe = torch.clamp(pred, min=1e-6)
    target_safe = torch.clamp(target, min=1e-6)
    ratio = torch.maximum(pred_safe / target_safe, target_safe / pred_safe)

    delta1 = torch.mean((ratio < threshold).float())
    delta2 = torch.mean((ratio < (threshold ** 2)).float())
    delta3 = torch.mean((ratio < (threshold ** 3)).float())

    return {
        "abs_rel": abs_rel.item(),
        "rmse": rmse.item(),
        "delta1": delta1.item(),
        "delta2": delta2.item(),
        "delta3": delta3.item(),
    }


def silog_loss(pred: torch.Tensor, target: torch.Tensor, lamda: float = 0.5, eps: float = 1e-6) -> torch.Tensor:
    """
    Scale-invariant log loss for depth estimation.
    Computed only on valid pixels (target >= 0.01).
    """
    mask = target >= 0.01
    pred_masked = pred[mask]
    target_masked = target[mask]
    
    if pred_masked.numel() == 0:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    
    d = torch.log(pred_masked + eps) - torch.log(target_masked + eps)
    silog = torch.sqrt(torch.mean(d ** 2) - lamda * (torch.mean(d) ** 2))
    return silog


def depth_loss_function(pred, target, smoothness_weight=0.05, boundary_weight=0.02):  
    l1_loss = silog_loss(pred, target)

    pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    tgt_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    tgt_dy = target[:, :, 1:, :] - target[:, :, :-1, :]

    grad_loss_x = F.l1_loss(pred_dx, tgt_dx)
    grad_loss_y = F.l1_loss(pred_dy, tgt_dy)
    smoothness = grad_loss_x + grad_loss_y

    laplacian_k = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=pred.device,
    ).view(1, 1, 3, 3)
    pred_lap = F.conv2d(pred, laplacian_k, padding=1)
    tgt_lap = F.conv2d(target, laplacian_k, padding=1)
    boundary_loss = F.l1_loss(pred_lap, tgt_lap)

    return l1_loss + smoothness_weight * smoothness + boundary_weight * boundary_loss


def evaluate_test_split(model, base_dir, device, mode="dual"):
    test_dataset = USODDataset(base_dir=base_dir, split="TE")
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4)

    results = []
    with torch.no_grad():
        for idx, (rgb, physics, depth) in enumerate(test_loader):
            rgb = rgb.to(device, non_blocking=True)
            physics = physics.to(device, non_blocking=True)
            depth = depth.to(device, non_blocking=True)

            if mode == "rgb_only":
                physics = torch.zeros_like(physics)
            elif mode == "physics_only":
                rgb = torch.zeros_like(rgb)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                pred = model(rgb, physics)

            for b in range(pred.size(0)):
                metrics = compute_metrics(pred[b : b + 1], depth[b : b + 1])
                results.append(metrics)

    if len(results) == 0:
        return

    means = {k: float(np.mean([r[k] for r in results])) for k in results[0]}
    stds = {k: float(np.std([r[k] for r in results])) for k in results[0]}

    with open("test_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "abs_rel", "rmse", "delta1", "delta2", "delta3"])
        for i, r in enumerate(results):
            writer.writerow([i, f"{r['abs_rel']:.6f}", f"{r['rmse']:.6f}", f"{r['delta1']:.6f}", f"{r['delta2']:.6f}", f"{r['delta3']:.6f}"])
        writer.writerow([])
        writer.writerow(["mean", f"{means['abs_rel']:.6f}", f"{means['rmse']:.6f}", f"{means['delta1']:.6f}", f"{means['delta2']:.6f}", f"{means['delta3']:.6f}"])
        writer.writerow(["std", f"{stds['abs_rel']:.6f}", f"{stds['rmse']:.6f}", f"{stds['delta1']:.6f}", f"{stds['delta2']:.6f}", f"{stds['delta3']:.6f}"])

    print("Test Split Metrics")
    print(
        f"AbsRel: {means['abs_rel']:.6f} ± {stds['abs_rel']:.6f} | "
        f"RMSE: {means['rmse']:.6f} ± {stds['rmse']:.6f} | "
        f"d1: {means['delta1']:.6f} ± {stds['delta1']:.6f} | "
        f"d2: {means['delta2']:.6f} ± {stds['delta2']:.6f} | "
        f"d3: {means['delta3']:.6f} ± {stds['delta3']:.6f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dual_stream", "rgb_only", "physics_only"], default="dual_stream")
    args = parser.parse_args()
    
    print(f"--- Starting Training Run | Mode: {args.mode.upper()} ---")
    
    base_dir = r"C:/Users/USER/vs projects/cse437/USOD10k/USOD10k"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DualStreamDepthNet(backbone="resnet18").to(device)
    
    for param in model.rgb_encoder.parameters():
        param.requires_grad = False
    print("[INFO] ResNet18 backbone FROZEN for epochs 1-10")
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=1e-4,
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    train_loader, val_loader = create_dataloaders(base_dir, batch_size=16, num_workers=4)

    log_path = Path(f"training_log_{args.mode}.csv")
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "val_loss", "lr", "abs_rel", "rmse", "delta1", "delta2", "delta3"]
            )

    best_val_loss = float("inf")
    epochs = 100
    for epoch in range(1, epochs + 1):
    
        if epoch == 11:
            for param in model.rgb_encoder.parameters():
                param.requires_grad = True
            print("[INFO] ResNet18 backbone UNFROZEN at epoch 11")
            optimizer = torch.optim.AdamW([
                {"params": model.rgb_encoder.parameters(), "lr": 1e-5},
                {"params": model.physics_encoder.parameters(), "lr": 1e-4},
                {"params": model.fusion.parameters(), "lr": 1e-4},
                {"params": model.dec1.parameters(), "lr": 1e-4},
                {"params": model.dec2.parameters(), "lr": 1e-4},
                {"params": model.dec3.parameters(), "lr": 1e-4},
                {"params": model.dec4.parameters(), "lr": 1e-4},
                {"params": model.out_conv.parameters(), "lr": 1e-4},
            ], weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=5, factor=0.5
            )
            print("[INFO] Optimizer and scheduler recreated with backbone lr=1e-5, decoder lr=1e-4")
        
        epoch_start = time.time() 
        train_loss, train_batches, skipped_batches = train_one_epoch(
            model, train_loader, optimizer, scaler, device, mode=args.mode
        )
        val_loss, val_metrics = validate(model, val_loader, device, mode=args.mode)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        
    
        frozen = sum(1 for p in model.rgb_encoder.parameters() if not p.requires_grad)
        total = sum(1 for p in model.rgb_encoder.parameters())
        print(f"[DEBUG] Backbone frozen params: {frozen}/{total}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = f"best_model_{args.mode}.pth"
            torch.save(model.state_dict(), best_model_path)

        elapsed = time.time() - epoch_start 
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Best Val: {best_val_loss:.6f} | "
            f"AbsRel: {val_metrics['abs_rel']:.6f} | "
            f"RMSE: {val_metrics['rmse']:.6f} | "
            f"d1: {val_metrics['delta1']:.6f} | "
            f"d2: {val_metrics['delta2']:.6f} | "
            f"d3: {val_metrics['delta3']:.6f} | "
            f"Train Batches: {train_batches} | "
            f"Skipped: {skipped_batches} | "
            f"LR: {current_lr:.2e} | "
            f"Time: {elapsed:.1f}s"
        )

        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{val_loss:.6f}",
                    f"{current_lr:.2e}",
                    f"{val_metrics['abs_rel']:.6f}",
                    f"{val_metrics['rmse']:.6f}",
                    f"{val_metrics['delta1']:.6f}",
                    f"{val_metrics['delta2']:.6f}",
                    f"{val_metrics['delta3']:.6f}",
                ]
            )

    best_model_path = f"best_model_{args.mode}.pth"
    if Path(best_model_path).exists():
        state = torch.load(best_model_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        evaluate_test_split(model, base_dir, device, mode=args.mode)


if __name__ == "__main__":
    main()
