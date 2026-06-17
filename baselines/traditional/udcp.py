"""UDCP — Underwater Dark Channel Prior。

水下暗通道先验增强。基于暗通道先验 (DCP) 去雾方法，
针对水下特性调整: 只对蓝绿通道计算暗通道 (红光衰减快)。

步骤:
    1. 水下暗通道估计 (GB 通道)
    2. 传输图估计
    3. 引导滤波细化传输图
    4. 物理模型恢复

引用:
    - He et al., "Single Image Haze Removal Using Dark Channel Prior", CVPR 2009
    - Drews et al., "Transmission Estimation in Underwater Single Images", ICCV 2013
"""

import numpy as np
import cv2
from typing import Tuple, Optional


class UDCP:
    def __init__(
        self,
        patch_size: int = 15,
        omega: float = 0.95,
        t0: float = 0.1,
        guided_filter_radius: int = 40,
        guided_filter_eps: float = 1e-3,
    ):
        self.patch_size = patch_size
        self.omega = omega  # 去雾强度 (0-1, 越大越强)
        self.t0 = t0
        self.gf_radius = guided_filter_radius
        self.gf_eps = guided_filter_eps

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Args:
            image: (H, W, 3) float32 [0,1] or uint8
        Returns:
            enhanced: same dtype
        """
        input_dtype = image.dtype
        if input_dtype in (np.float32, np.float64):
            img_f = image.astype(np.float64)
        else:
            img_f = image.astype(np.float64) / 255.0

        # 1. 水下暗通道 (GB 通道，忽略 R)
        dark = self._underwater_dark_channel(img_f)

        # 2. 估计大气光 (veiling light)
        A = self._estimate_atmospheric_light(img_f, dark)

        # 3. 传输图估计
        transmission = 1.0 - self.omega * dark

        # 4. 引导滤波细化 (优先 opencv-contrib, 回退到均值滤波)
        gray = cv2.cvtColor((img_f * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
        try:
            transmission = cv2.ximgproc.guidedFilter(
                guide=gray, src=transmission.astype(np.float32),
                radius=self.gf_radius, eps=self.gf_eps,
            ).astype(np.float64)
        except AttributeError:
            # 回退: 均值滤波 + 引导约束
            ksize = (2 * self.gf_radius + 1, 2 * self.gf_radius + 1)
            mean_t = cv2.blur(transmission.astype(np.float32), ksize)
            mean_g = cv2.blur(gray.astype(np.float32), ksize)
            corr_g = cv2.blur(gray.astype(np.float32) * gray.astype(np.float32), ksize)
            corr_gt = cv2.blur(gray.astype(np.float32) * transmission.astype(np.float32), ksize)
            var_g = corr_g - mean_g * mean_g
            cov_gt = corr_gt - mean_g * mean_t
            a = cov_gt / (var_g + self.gf_eps)
            b = mean_t - a * mean_g
            transmission = (cv2.blur(a, ksize) * gray.astype(np.float32) + cv2.blur(b, ksize)).astype(np.float64)

        # 5. 恢复
        transmission = np.maximum(transmission, self.t0)
        result = np.zeros_like(img_f)
        for i in range(3):
            result[..., i] = (
                (img_f[..., i] - A[i]) / transmission + A[i]
            )

        result = np.clip(result, 0.0, 1.0)

        if input_dtype == np.uint8:
            result = (result * 255).astype(np.uint8)
        else:
            result = result.astype(np.float32)
        return result

    def _underwater_dark_channel(self, img: np.ndarray) -> np.ndarray:
        """水下暗通道: 只用 G 和 B 通道 (水下红光衰减最快)。"""
        gb = img[..., 1:3]  # G, B
        gb_min = gb.min(axis=2)
        kernel = np.ones((self.patch_size, self.patch_size))
        dark = cv2.erode(gb_min.astype(np.float32), kernel)
        return dark.astype(np.float64)

    def _estimate_atmospheric_light(self, img: np.ndarray, dark: np.ndarray) -> np.ndarray:
        """从暗通道最亮区域估计大气光。"""
        num_pixels = int(dark.size * 0.001)
        indices = np.argsort(dark.ravel())[-num_pixels:]
        ys, xs = np.unravel_index(indices, dark.shape)
        A = img[ys, xs].mean(axis=0)
        return A
