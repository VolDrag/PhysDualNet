import os
from pathlib import Path
import cv2
import numpy as np


def compute_physics_prior(bgr: np.ndarray) -> np.ndarray:
    """
    Build a 3-channel physics prior tensor:
    Channel 1: red attenuation (R - max(G,B))
    Channel 2: dark channel prior (min over 15x15 of min(R,G,B))
    Channel 3: color attenuation prior (brightness - saturation)
    Returns a 3-channel uint8 image.
    """
    red = bgr[:, :, 2].astype(np.float32)
    green = bgr[:, :, 1].astype(np.float32)
    blue = bgr[:, :, 0].astype(np.float32)

    max_gb = np.maximum(green, blue)
    red_atten = red - max_gb

    min_rgb = np.minimum(np.minimum(red, green), blue)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_channel = cv2.erode(min_rgb, kernel)

    brightness = 0.299 * red + 0.587 * green + 0.114 * blue
    saturation = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
    attenuation = brightness - saturation

    red_norm = cv2.normalize(red_atten, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    dark_norm = cv2.normalize(dark_channel, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    attn_norm = cv2.normalize(attenuation, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    physics = np.stack([red_norm, dark_norm, attn_norm], axis=2)
    return physics.astype(np.uint8)


def _resolve_rgb_dir(base_dir: Path, split: str) -> Path:
    direct = base_dir / split / "RGB"
    nested = base_dir / split / "RGB" / "RGB"
    if nested.exists():
        return nested
    return direct


def process_split(base_dir: Path, split: str) -> None:
    rgb_dir = _resolve_rgb_dir(base_dir, split)
    physics_dir = base_dir / split / "physics"
    physics_dir.mkdir(parents=True, exist_ok=True)

    if not rgb_dir.exists():
        raise FileNotFoundError(f"RGB directory not found: {rgb_dir}")

    image_exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for ext in image_exts:
        files.extend(rgb_dir.glob(ext))

    for img_path in files:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"[WARN] Could not read: {img_path}")
            continue

        prior = compute_physics_prior(bgr)
        out_path = physics_dir / img_path.name
        cv2.imwrite(str(out_path), prior)

    print(f"Processed {len(files)} images for split: {split}")


def main():
    base_dir = Path(r"C:/Users/USER/vs projects/cse437/USOD10k/USOD10k")
    process_split(base_dir, "TR")
    process_split(base_dir, "VAL")
    process_split(base_dir, "TE")


if __name__ == "__main__":
    main()
