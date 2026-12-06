# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import os
from typing import Callable, List, Optional

from .extended import ExtendedVisionDataset


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")


class ImageDir(ExtendedVisionDataset):
    """Unlabeled image directory dataset supporting flat or nested folders."""

    def __init__(
        self,
        *,
        root: str,
        split: Optional[str] = None,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(root, transforms, transform, target_transform)
        self._split = split
        target_dir = os.path.join(self.root, split.lower()) if split else self.root
        if not os.path.isdir(target_dir):
            raise ValueError(f'Image directory does not exist: "{target_dir}"')

        image_paths: List[str] = []
        for dirpath, _, filenames in os.walk(target_dir):
            for filename in filenames:
                if filename.lower().endswith(IMAGE_EXTENSIONS):
                    image_paths.append(os.path.join(dirpath, filename))
        image_paths.sort()

        if not image_paths:
            raise ValueError(f'No supported image files found in "{target_dir}"')

        self._image_paths = image_paths

    def get_image_data(self, index: int) -> bytes:
        with open(self._image_paths[index], mode="rb") as f:
            return f.read()

    def get_target(self, index: int) -> int:
        return 0

    def __len__(self) -> int:
        return len(self._image_paths)
