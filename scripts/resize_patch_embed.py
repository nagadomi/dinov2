#!/usr/bin/env python3
"""Resize patch_embed.proj.weight in a DINOv2 pretrained checkpoint using timm's FlexiViT PI-resize."""

import argparse
from pathlib import Path
from typing import Dict

import torch
from timm.layers.patch_embed import resample_patch_embed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resize patch_embed.proj.weight in a DINOv2 pretrained checkpoint (FlexiViT PI-resize)"
    )
    parser.add_argument("input", type=Path, help="Input pretrained backbone .pth file")
    parser.add_argument("output", type=Path, help="Output .pth file with resized patch_embed")
    parser.add_argument(
        "--patch-size",
        type=int,
        default=7,
        help="Target patch size (default: 7)",
    )
    args = parser.parse_args()

    if args.patch_size <= 0:
        raise ValueError(f"--patch-size must be positive, got {args.patch_size}")

    state_dict: Dict[str, torch.Tensor] = torch.load(args.input, map_location="cpu", weights_only=True)
    if not isinstance(state_dict, dict):
        raise TypeError(f'Expected state_dict dict in "{args.input}", got {type(state_dict)}')
    if "patch_embed.proj.weight" not in state_dict or not torch.is_tensor(state_dict["patch_embed.proj.weight"]):
        raise KeyError(
            f'"patch_embed.proj.weight" tensor not found in "{args.input}" '
            "(if this is a training checkpoint, run scripts/export_pretrained.py first)"
        )

    src_weight = state_dict["patch_embed.proj.weight"]
    src_shape = tuple(src_weight.shape)
    dst_weight = resample_patch_embed(
        src_weight,
        [args.patch_size, args.patch_size],
        interpolation="bicubic",
        antialias=True,
    )

    state_dict["patch_embed.proj.weight"] = dst_weight
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, args.output)
    print(f"Resized patch_embed.proj.weight: {src_shape} -> {tuple(dst_weight.shape)}")
    print(f"Saved {len(state_dict)} keys to {args.output}")


if __name__ == "__main__":
    main()
