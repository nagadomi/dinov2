# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC-by-NC licence,
# found in the LICENSE_CELL_DINO_CODE file in the root directory of this source tree.

import logging
import os
from typing import Any, Dict, List, Optional

import torch
from torch import nn
from torch.nn.parallel import DataParallel, DistributedDataParallel

import dinov2.distributed as dist


logger = logging.getLogger("dinov2")


def _unwrap_model(model: nn.Module) -> nn.Module:
    if isinstance(model, (DistributedDataParallel, DataParallel)):
        return model.module
    return model


class Checkpointer:
    """Lightweight PyTorch checkpointer compatible with fvcore's checkpoint format."""

    def __init__(
        self,
        model: nn.Module,
        save_dir: str = "",
        *,
        save_to_disk: bool = True,
        **checkpointables: Any,
    ) -> None:
        self.model = model
        self.save_dir = save_dir
        self.save_to_disk = save_to_disk
        self.checkpointables: Dict[str, Any] = {
            k: v for k, v in checkpointables.items() if v is not None
        }
        self.logger = logger

    def save(self, name: str, **kwargs: Any) -> None:
        if not self.save_dir or not self.save_to_disk:
            return

        os.makedirs(self.save_dir, exist_ok=True)
        data: Dict[str, Any] = {"model": _unwrap_model(self.model).state_dict()}
        for key, obj in self.checkpointables.items():
            data[key] = obj.state_dict()
        data.update(kwargs)

        basename = f"{name}.pth"
        save_file = os.path.join(self.save_dir, basename)
        self.logger.info(f"Saving checkpoint to {save_file}")
        torch.save(data, save_file)
        self.tag_last_checkpoint(basename)

    def load(
        self,
        path: str,
        checkpointables: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not path:
            self.logger.info("No checkpoint found. Initializing model from scratch")
            return {}

        self.logger.info(f"Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise RuntimeError(f"Unsupported checkpoint format in {path}")

        if "model" not in checkpoint:
            checkpoint = {"model": checkpoint}
        model_state = checkpoint.pop("model")
        incompatible = _unwrap_model(self.model).load_state_dict(model_state, strict=False)
        if incompatible.missing_keys:
            self.logger.warning(f"Missing keys when loading checkpoint: {incompatible.missing_keys}")
        if incompatible.unexpected_keys:
            self.logger.warning(f"Unexpected keys when loading checkpoint: {incompatible.unexpected_keys}")

        keys_to_load = (
            list(self.checkpointables.keys()) if checkpointables is None else list(checkpointables)
        )
        for key in keys_to_load:
            if key in self.checkpointables and key in checkpoint:
                self.logger.info(f"Loading {key} from {path} ...")
                self.checkpointables[key].load_state_dict(checkpoint.pop(key))

        return checkpoint

    def has_checkpoint(self) -> bool:
        if not self.save_dir:
            return False
        return os.path.exists(os.path.join(self.save_dir, "last_checkpoint"))

    def get_checkpoint_file(self) -> str:
        save_file = os.path.join(self.save_dir, "last_checkpoint")
        try:
            with open(save_file, "r") as f:
                last_saved = f.read().strip()
        except OSError:
            return ""
        if not last_saved:
            return ""
        return os.path.join(self.save_dir, last_saved)

    def tag_last_checkpoint(self, last_filename_basename: str) -> None:
        save_file = os.path.join(self.save_dir, "last_checkpoint")
        with open(save_file, "w") as f:
            f.write(last_filename_basename)

    def resume_or_load(self, path: str, *, resume: bool = True) -> Dict[str, Any]:
        if resume and self.has_checkpoint():
            path = self.get_checkpoint_file()
            return self.load(path)
        return self.load(path, checkpointables=[])


class PeriodicCheckpointer:
    """Save checkpoints periodically and optionally prune older ones."""

    def __init__(
        self,
        checkpointer: Checkpointer,
        period: int,
        max_iter: Optional[int] = None,
        max_to_keep: Optional[int] = None,
        file_prefix: str = "model",
    ) -> None:
        self.checkpointer = checkpointer
        self.period = int(period)
        self.max_iter = max_iter
        if max_to_keep is not None and max_to_keep <= 0:
            raise ValueError("max_to_keep must be positive")
        self.max_to_keep = max_to_keep
        self.file_prefix = file_prefix
        self.recent_checkpoints: List[str] = []

    def step(self, iteration: int, **kwargs: Any) -> None:
        iteration = int(iteration)
        additional_state = {"iteration": iteration}
        additional_state.update(kwargs)

        if self.period > 0 and (iteration + 1) % self.period == 0:
            self.checkpointer.save(f"{self.file_prefix}_{iteration:07d}", **additional_state)
            if self.max_to_keep is not None and self.checkpointer.save_dir and self.checkpointer.save_to_disk:
                saved_file = self.checkpointer.get_checkpoint_file()
                if saved_file:
                    self.recent_checkpoints.append(saved_file)
                if len(self.recent_checkpoints) > self.max_to_keep:
                    file_to_delete = self.recent_checkpoints.pop(0)
                    if os.path.exists(file_to_delete) and not file_to_delete.endswith(f"{self.file_prefix}_final.pth"):
                        os.remove(file_to_delete)

        if self.max_iter is not None and iteration >= self.max_iter - 1:
            self.checkpointer.save(f"{self.file_prefix}_final", **additional_state)

    def save(self, name: str, **kwargs: Any) -> None:
        self.checkpointer.save(name, **kwargs)


class PeriodicCheckpointerWithCleanup(PeriodicCheckpointer):
    @property
    def does_write(self) -> bool:
        return bool(self.checkpointer.save_dir and self.checkpointer.save_to_disk)

    def save_best(self, **kwargs: Any) -> None:
        """Same argument as `Checkpointer.save`, to save a model named like `model_best.pth`"""
        self.checkpointer.save(f"{self.file_prefix}_best", **kwargs)

    def has_checkpoint(self) -> bool:
        return self.checkpointer.has_checkpoint()

    def get_checkpoint_file(self) -> str:
        return self.checkpointer.get_checkpoint_file()

    def load(self, path: str, checkpointables=None) -> Dict[str, Any]:
        return self.checkpointer.load(path=path, checkpointables=checkpointables)

    def step(self, iteration: int, **kwargs: Any) -> None:
        if not self.does_write:
            return
        super().step(iteration=iteration, **kwargs)


def resume_or_load(checkpointer: Checkpointer, path: str, *, resume: bool = True) -> Dict[str, Any]:
    """
    If `resume` is True, this method attempts to resume from the last
    checkpoint, if exists. Otherwise, load checkpoint from the given path,
    always reloading checkpointables.
    """
    if resume and checkpointer.has_checkpoint():
        path = checkpointer.get_checkpoint_file()
    return checkpointer.load(path)


def build_periodic_checkpointer(
    model: nn.Module,
    save_dir: str = "",
    *,
    period: int,
    max_iter=None,
    max_to_keep=None,
    **checkpointables: Any,
) -> PeriodicCheckpointerWithCleanup:
    """Util to build a `PeriodicCheckpointerWithCleanup`."""
    checkpointer = Checkpointer(model, save_dir, **checkpointables, save_to_disk=dist.is_main_process())
    return PeriodicCheckpointerWithCleanup(checkpointer, period, max_iter=max_iter, max_to_keep=max_to_keep)
