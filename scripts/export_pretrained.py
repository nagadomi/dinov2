#!/usr/bin/env python3
"""Convert a DINOv2 training or teacher checkpoint into the official backbone-only pretrained .pth format."""

import argparse
from pathlib import Path
from typing import Dict, Optional

from omegaconf import OmegaConf
import torch


_ARCH_SHORT_NAMES = {
    "vit_small": "vits",
    "vit_base": "vitb",
    "vit_large": "vitl",
    "vit_giant2": "vitg",
}


def resolve_input_checkpoint(input_path: Path) -> Path:
    if input_path.is_dir():
        last_ckpt_file = input_path / "last_checkpoint"
        if not last_ckpt_file.is_file():
            raise FileNotFoundError(f'No "last_checkpoint" file found in "{input_path}"')
        ckpt_name = last_ckpt_file.read_text().strip()
        if not ckpt_name:
            raise ValueError(f'"{last_ckpt_file}" is empty')
        ckpt_path = input_path / ckpt_name
        if not ckpt_path.is_file():
            raise FileNotFoundError(f'Checkpoint listed in last_checkpoint does not exist: "{ckpt_path}"')
        return ckpt_path
    if not input_path.is_file():
        raise FileNotFoundError(f'Input checkpoint does not exist: "{input_path}"')
    return input_path


def resolve_output_path(input_arg: Path, ckpt_path: Path, output_arg: Optional[Path]) -> Path:
    if output_arg is not None:
        return output_arg

    out_dir = input_arg if input_arg.is_dir() else ckpt_path.parent
    config_path = out_dir / "config.yaml"
    if config_path.is_file():
        cfg = OmegaConf.load(config_path)
        student = cfg.get("student", {})
        arch = student.get("arch", "")
        patch_size = student.get("patch_size", "")
        num_reg = int(student.get("num_register_tokens", 0) or 0)
        short_arch = _ARCH_SHORT_NAMES.get(arch, arch)
        if short_arch and patch_size:
            reg_suffix = f"_reg{num_reg}" if num_reg > 0 else ""
            return out_dir / f"dinov2_{short_arch}{patch_size}{reg_suffix}_pretrain.pth"

    return out_dir / f"{ckpt_path.stem}_pretrain.pth"


def extract_teacher_backbone_state_dict(checkpoint: Dict) -> Dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Unsupported checkpoint type: {type(checkpoint)}")

    if "teacher" in checkpoint and isinstance(checkpoint["teacher"], dict):
        raw = checkpoint["teacher"]
        prefix = "backbone."
    elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
        raw = checkpoint["model"]
        prefix = "teacher.backbone."
    else:
        raw = checkpoint
        prefix = ""

    raw = {k.removeprefix("module.").replace("_orig_mod.", ""): v for k, v in raw.items()}

    if prefix and any(k.startswith(prefix) for k in raw):
        state_dict = {k.removeprefix(prefix): v for k, v in raw.items() if k.startswith(prefix)}
    elif any(k.startswith("backbone.") for k in raw):
        state_dict = {k.removeprefix("backbone."): v for k, v in raw.items() if k.startswith("backbone.")}
    elif not prefix:
        state_dict = dict(raw)
    else:
        state_dict = {}

    if not state_dict:
        raise RuntimeError("No teacher backbone weights found in checkpoint")

    return state_dict


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export DINOv2 checkpoint (or output dir with last_checkpoint) to official pretrained backbone format"
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Output directory containing last_checkpoint, or a checkpoint .pth file",
    )
    parser.add_argument(
        "output",
        type=Path,
        nargs="?",
        default=None,
        help="Optional output .pth path (defaults to <dir>/dinov2_<arch><patch>[_regN]_pretrain.pth)",
    )
    args = parser.parse_args()

    ckpt_path = resolve_input_checkpoint(args.input)
    output_path = resolve_output_path(args.input, ckpt_path, args.output)

    print(f"Loading checkpoint: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = extract_teacher_backbone_state_dict(checkpoint)
    exported = {
        k: v.detach().cpu().float() if (torch.is_tensor(v) and v.is_floating_point()) else v
        for k, v in state_dict.items()
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exported, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved {len(exported)} keys to {output_path} ({size_mb:.1f} MB)")
    if "pos_embed" in exported:
        print(f"  pos_embed: {tuple(exported['pos_embed'].shape)}")


if __name__ == "__main__":
    main()
