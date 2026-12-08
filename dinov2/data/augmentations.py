# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import logging

from torchvision import transforms
from torchvision.transforms import functional as TF

from .transforms import (
    GaussianBlur,
    make_normalize_transform,
)


logger = logging.getLogger("dinov2")


class RandomResizedHardExampleCrop:
    """RandomResizedCrop that draws multiple candidates and picks the one with highest color std."""

    def __init__(
        self,
        size,
        scale=(0.08, 1.0),
        ratio=(3.0 / 4.0, 4.0 / 3.0),
        interpolation=transforms.InterpolationMode.BICUBIC,
        samples=1,
    ):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.scale = scale
        self.ratio = ratio
        self.interpolation = interpolation
        self.samples = max(int(samples), 1)

    def __call__(self, img, img_tensor=None):
        if self.samples <= 1:
            i, j, h, w = transforms.RandomResizedCrop.get_params(img, self.scale, self.ratio)
            return TF.resized_crop(img, i, j, h, w, self.size, self.interpolation)

        xt = img_tensor if img_tensor is not None else TF.pil_to_tensor(img)
        best_params = None
        best_std = -1.0
        for _ in range(self.samples):
            i, j, h, w = transforms.RandomResizedCrop.get_params(img, self.scale, self.ratio)
            # Subsample large crops to keep std computation fast regardless of source resolution.
            step = max(min(h, w) // 64, 1)
            rect = xt[:, i : i + h : step, j : j + w : step].float()
            color_std = rect.std(dim=(1, 2), correction=0).sum().item()
            if best_params is None or color_std > best_std:
                best_std = color_std
                best_params = (i, j, h, w)

        i, j, h, w = best_params
        return TF.resized_crop(img, i, j, h, w, self.size, self.interpolation)


class RandomHardExampleCrop:
    """Fixed-size RandomCrop (no scaling) that picks the candidate with highest RGB std."""

    def __init__(self, size, samples=1):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.samples = max(int(samples), 1)

    def __call__(self, img, img_tensor=None):
        th, tw = self.size
        iw, ih = img.size
        if iw < tw or ih < th:
            scale = max(tw / iw, th / ih)
            new_h, new_w = max(th, int(round(ih * scale))), max(tw, int(round(iw * scale)))
            img = TF.resize(img, [new_h, new_w], interpolation=transforms.InterpolationMode.NEAREST)
            img_tensor = None

        if self.samples <= 1:
            i, j, h, w = transforms.RandomCrop.get_params(img, self.size)
            return TF.crop(img, i, j, h, w)

        xt = img_tensor if img_tensor is not None else TF.pil_to_tensor(img)
        best_params = None
        best_std = -1.0
        for _ in range(self.samples):
            i, j, h, w = transforms.RandomCrop.get_params(img, self.size)
            step = max(min(h, w) // 64, 1)
            rect = xt[:, i : i + h : step, j : j + w : step].float()
            color_std = rect.std(dim=(1, 2), correction=0).sum().item()
            if best_params is None or color_std > best_std:
                best_std = color_std
                best_params = (i, j, h, w)

        i, j, h, w = best_params
        return TF.crop(img, i, j, h, w)


class DataAugmentationDINO(object):
    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        global_crops_hard_samples=1,
        local_crops_hard_samples=1,
        disable_blur=False,
        blur_radius_max=2.0,
        disable_solarize=False,
        color_jitter=(0.4, 0.4, 0.2, 0.1),
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size
        self.global_crops_hard_samples = global_crops_hard_samples
        self.local_crops_hard_samples = local_crops_hard_samples
        self.disable_blur = disable_blur
        self.blur_radius_max = blur_radius_max
        self.disable_solarize = disable_solarize
        self.color_jitter = tuple(color_jitter)
        assert len(self.color_jitter) == 4, (
            f"color_jitter must have 4 elements (brightness, contrast, saturation, hue), got {self.color_jitter}"
        )

        logger.info("###################################")
        logger.info("Using data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"global_crops_hard_samples: {global_crops_hard_samples}")
        logger.info(f"local_crops_hard_samples: {local_crops_hard_samples}")
        logger.info(f"disable_blur: {disable_blur}")
        logger.info(f"blur_radius_max: {blur_radius_max}")
        logger.info(f"disable_solarize: {disable_solarize}")
        logger.info(f"color_jitter: {self.color_jitter}")
        logger.info("###################################")

        # random resized crop and flip
        self.global_crop = RandomResizedHardExampleCrop(
            global_crops_size,
            scale=global_crops_scale,
            interpolation=transforms.InterpolationMode.BICUBIC,
            samples=global_crops_hard_samples,
        )
        self.local_crop = RandomResizedHardExampleCrop(
            local_crops_size,
            scale=local_crops_scale,
            interpolation=transforms.InterpolationMode.BICUBIC,
            samples=local_crops_hard_samples,
        )
        self.global_crop_nearest = RandomHardExampleCrop(
            global_crops_size,
            samples=global_crops_hard_samples,
        )
        self.local_crop_nearest = RandomHardExampleCrop(
            local_crops_size,
            samples=local_crops_hard_samples,
        )
        self.random_flip = transforms.RandomHorizontalFlip(p=0.5)

        # color distorsions / blurring
        brightness, contrast, saturation, hue = self.color_jitter
        color_transforms = []
        if any(v > 0 for v in self.color_jitter):
            color_transforms.append(
                transforms.RandomApply(
                    [transforms.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation, hue=hue)],
                    p=0.8,
                )
            )
        color_transforms.append(transforms.RandomGrayscale(p=0.2))
        color_jittering = transforms.Compose(color_transforms)

        # normalization
        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                make_normalize_transform(),
            ]
        )

        global1_transforms = [color_jittering]
        global2_transforms = [color_jittering]
        local_transforms = [color_jittering]

        if not disable_blur:
            radius_min = 0.1
            assert radius_min < blur_radius_max, f"blur_radius_max must be > {radius_min}, got {blur_radius_max}"
            global1_transforms.append(GaussianBlur(p=1.0, radius_min=radius_min, radius_max=blur_radius_max))
            global2_transforms.append(GaussianBlur(p=0.1, radius_min=radius_min, radius_max=blur_radius_max))
            local_transforms.append(GaussianBlur(p=0.5, radius_min=radius_min, radius_max=blur_radius_max))

        if not disable_solarize:
            global2_transforms.append(transforms.RandomSolarize(threshold=128, p=0.2))

        global1_transforms.append(self.normalize)
        global2_transforms.append(self.normalize)
        local_transforms.append(self.normalize)

        self.global_transfo1 = transforms.Compose(global1_transforms)
        self.global_transfo2 = transforms.Compose(global2_transforms)
        self.local_transfo = transforms.Compose(local_transforms)

        # Nearest / pixel-art transforms: always skip GaussianBlur to preserve sharp block edges.
        self.nearest_transfo1 = transforms.Compose([color_jittering, self.normalize])
        nearest2_transforms = [color_jittering]
        if not disable_solarize:
            nearest2_transforms.append(transforms.RandomSolarize(threshold=128, p=0.2))
        nearest2_transforms.append(self.normalize)
        self.nearest_transfo2 = transforms.Compose(nearest2_transforms)
        self.nearest_local_transfo = transforms.Compose([color_jittering, self.normalize])

    def __call__(self, image):
        output = {}
        is_nearest = bool(getattr(image, "info", {}).get("nearest", False))

        # Convert to uint8 tensor once per image when hard-example crop selection is enabled.
        img_tensor = (
            TF.pil_to_tensor(image)
            if (self.global_crops_hard_samples > 1 or self.local_crops_hard_samples > 1)
            else None
        )

        if is_nearest:
            global_crop = self.global_crop_nearest
            local_crop = self.local_crop_nearest
            global_transfo1 = self.nearest_transfo1
            global_transfo2 = self.nearest_transfo2
            local_transfo = self.nearest_local_transfo
        else:
            global_crop = self.global_crop
            local_crop = self.local_crop
            global_transfo1 = self.global_transfo1
            global_transfo2 = self.global_transfo2
            local_transfo = self.local_transfo

        # global crops:
        im1_base = self.random_flip(global_crop(image, img_tensor=img_tensor))
        global_crop_1 = global_transfo1(im1_base)

        im2_base = self.random_flip(global_crop(image, img_tensor=img_tensor))
        global_crop_2 = global_transfo2(im2_base)

        output["global_crops"] = [global_crop_1, global_crop_2]

        # global crops for teacher:
        output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        # local crops:
        local_crops = [
            local_transfo(self.random_flip(local_crop(image, img_tensor=img_tensor)))
            for _ in range(self.local_crops_number)
        ]
        output["local_crops"] = local_crops
        output["offsets"] = ()

        return output
