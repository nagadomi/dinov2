#!/usr/bin/env python3
"""Download official DINOv2 pretrained backbone checkpoints into ./checkpoints."""

import argparse
from pathlib import Path

import torch


BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"
MODELS = {
    "vits14": ("dinov2_vits14", "dinov2_vits14_pretrain.pth"),
    "vits14_reg4": ("dinov2_vits14", "dinov2_vits14_reg4_pretrain.pth"),
    "vitb14": ("dinov2_vitb14", "dinov2_vitb14_pretrain.pth"),
    "vitb14_reg4": ("dinov2_vitb14", "dinov2_vitb14_reg4_pretrain.pth"),
    "vitl14": ("dinov2_vitl14", "dinov2_vitl14_pretrain.pth"),
    "vitl14_reg4": ("dinov2_vitl14", "dinov2_vitl14_reg4_pretrain.pth"),
    "vitg14": ("dinov2_vitg14", "dinov2_vitg14_pretrain.pth"),
    "vitg14_reg4": ("dinov2_vitg14", "dinov2_vitg14_reg4_pretrain.pth"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official DINOv2 pretrained backbone checkpoint")
    parser.add_argument(
        "--model",
        choices=tuple(MODELS.keys()),
        default="vits14_reg4",
        help="Pretrained model to download (default: vits14_reg4)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Destination directory (default: checkpoints)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists",
    )
    args = parser.parse_args()

    subdir, filename = MODELS[args.model]
    url = f"{BASE_URL}/{subdir}/{filename}"
    dst = args.output_dir / filename

    if dst.is_file() and not args.force:
        print(f"Already exists: {dst}")
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dst}")
    torch.hub.download_url_to_file(url, str(dst), progress=True)
    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"Saved {dst} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
