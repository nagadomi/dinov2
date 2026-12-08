# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import os
from typing import Any, Callable, List, Optional, Tuple

from .decoders import TargetDecoder
from .extended import ExtendedVisionDataset


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
NEAREST_MARKERS = ("__NEAREST_", "__SCREENTONE_")


class ImageDir(ExtendedVisionDataset):
    """Unlabeled flat image directory dataset using os.listdir (no per-file stat)."""

    def __init__(
        self,
        *,
        root: str,
        transforms: Optional[Callable] = None,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ) -> None:
        super().__init__(root, transforms, transform, target_transform)
        if not os.path.isdir(self.root):
            raise ValueError(f'Image directory does not exist: "{self.root}"')

        filenames: List[str] = [f for f in os.listdir(self.root) if f.lower().endswith(IMAGE_EXTENSIONS)]
        filenames.sort()
        if not filenames:
            raise ValueError(f'No supported image files found in "{self.root}"')

        self._base_dir = self.root
        self._filenames = filenames

    def get_image_data(self, index: int) -> bytes:
        path = os.path.join(self._base_dir, self._filenames[index])
        with open(path, mode="rb") as f:
            return f.read()

    def get_target(self, index: int) -> int:
        return 0

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        try:
            image_data = self.get_image_data(index)
            image = self._image_decoder_class(image_data, **self._decoder_params).decode()
        except Exception as e:
            raise RuntimeError(f"can not read image for sample {index}") from e

        filename = self._filenames[index]
        if any(marker in filename for marker in NEAREST_MARKERS) and hasattr(image, "info"):
            image.info["nearest"] = True

        target = TargetDecoder(self.get_target(index)).decode()

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target

    def __len__(self) -> int:
        return len(self._filenames)
