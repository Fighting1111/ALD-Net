"""CLAHE — Contrast Limited Adaptive Histogram Equalization。

在 LAB 颜色空间的 L 通道上应用 CLAHE，保持颜色信息。

参考: Zuiderveld, "Contrast Limited Adaptive Histogram Equalization", Graphics Gems IV, 1994
"""

import numpy as np
import cv2
from typing import Tuple


class CLAHE:
    def __init__(
        self,
        clip_limit: float = 2.0,
        tile_grid_size: Tuple[int, int] = (8, 8),
    ):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self._clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_grid_size,
        )

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Args:
            image: (H, W, 3) float32 [0,1] or uint8
        Returns:
            enhanced: (H, W, 3) same dtype
        """
        input_dtype = image.dtype
        if input_dtype == np.float32 or input_dtype == np.float64:
            image_u8 = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        else:
            image_u8 = image

        # RGB → LAB
        lab = cv2.cvtColor(image_u8, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        # CLAHE on L channel
        l_eq = self._clahe.apply(l)

        # LAB → RGB
        lab_eq = cv2.merge([l_eq, a, b])
        rgb_eq = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB)

        if input_dtype in (np.float32, np.float64):
            return rgb_eq.astype(np.float32) / 255.0
        return rgb_eq
