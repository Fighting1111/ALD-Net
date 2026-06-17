"""Fusion-based 水下增强。

使用多尺度融合策略，融合白平衡和对比度增强两个输入的权重图。

引用:
    - Ancuti et al., "Enhancing Underwater Images and Videos by Fusion", CVPR 2012
    - Ancuti et al., "Color Balance and Fusion for Underwater Image Enhancement", TIP 2018
"""

import numpy as np
import cv2
from typing import Tuple, List


class FusionBased:
    def __init__(
        self,
        gamma_white: float = 0.8,
        gamma_sharp: float = 1.2,
        levels: int = 4,
    ):
        self.gamma_white = gamma_white
        self.gamma_sharp = gamma_sharp
        self.levels = levels

    def __call__(self, image: np.ndarray) -> np.ndarray:
        input_dtype = image.dtype
        if input_dtype in (np.float32, np.float64):
            img_f = image.astype(np.float64)
        else:
            img_f = image.astype(np.float64) / 255.0

        # 输入 1: 白平衡
        input1 = self._white_balance(img_f)
        # 输入 2: 对比度增强 (gamma 校正 + USM 锐化)
        input2 = self._contrast_enhance(img_f)

        # 归一化权重
        w_saturation = self._saturation_weight(input1)
        w_contrast = self._contrast_weight(input2)
        w_saliency = self._saliency_weight(input2)

        w1 = (w_saturation + w_contrast + w_saliency) / 3.0
        w2 = (w_saturation + w_contrast + w_saliency) / 3.0
        w_sum = w1 + w2 + 1e-12
        w1 = w1 / w_sum
        w2 = w2 / w_sum

        # 拉普拉斯金字塔融合
        result = self._laplacian_fusion(input1, input2, w1, w2)

        result = np.clip(result, 0.0, 1.0)
        if input_dtype == np.uint8:
            return (result * 255).astype(np.uint8)
        return result.astype(np.float32)

    def _white_balance(self, img: np.ndarray) -> np.ndarray:
        """Gray World 白平衡。"""
        avg = img.mean(axis=(0, 1))
        scale = avg.mean() / (avg + 1e-8)
        return np.clip(img * scale * self.gamma_white, 0, 1)

    def _contrast_enhance(self, img: np.ndarray) -> np.ndarray:
        """对比度增强 (CLAHE + 锐化)。"""
        lab = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l)
        lab_eq = cv2.merge([l_eq, a, b])
        enhanced = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2RGB).astype(np.float64) / 255.0

        # gamma 校正
        enhanced = enhanced ** self.gamma_sharp

        # Unsharp mask
        blurred = cv2.GaussianBlur(enhanced, (0, 0), 3)
        enhanced = cv2.addWeighted(enhanced, 1.5, blurred, -0.5, 0)
        return np.clip(enhanced, 0, 1)

    def _saturation_weight(self, img: np.ndarray) -> np.ndarray:
        """饱和度权重 (高饱和度区域更适合白平衡)。"""
        if img.ndim == 3:
            return np.std(img, axis=2).astype(np.float64)
        return np.ones_like(img[..., 0])

    def _contrast_weight(self, img: np.ndarray) -> np.ndarray:
        """对比度权重 (拉普拉斯梯度)。"""
        if img.ndim == 3:
            gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
        else:
            gray = img
        laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
        return laplacian

    def _saliency_weight(self, img: np.ndarray) -> np.ndarray:
        """显著性权重。"""
        if img.ndim == 3:
            gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
        else:
            gray = img
        mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=30)
        return np.abs(gray - mean)

    def _laplacian_fusion(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        w1: np.ndarray,
        w2: np.ndarray,
    ) -> np.ndarray:
        """拉普拉斯金字塔多尺度融合。"""
        gp_img1 = self._gaussian_pyramid(img1, self.levels)
        gp_img2 = self._gaussian_pyramid(img2, self.levels)

        # 拉普拉斯金字塔
        lp_img1 = [gp_img1[i] - cv2.resize(gp_img1[i+1], (gp_img1[i].shape[1], gp_img1[i].shape[0]))
                   if i < self.levels - 1 else gp_img1[i] for i in range(self.levels)]
        lp_img2 = [gp_img2[i] - cv2.resize(gp_img2[i+1], (gp_img2[i].shape[1], gp_img2[i].shape[0]))
                   if i < self.levels - 1 else gp_img2[i] for i in range(self.levels)]

        gp_w1 = [cv2.resize(w1, (lp_img1[i].shape[1], lp_img1[i].shape[0]))
                 for i in range(self.levels)]
        gp_w2 = [cv2.resize(w2, (lp_img2[i].shape[1], lp_img2[i].shape[0]))
                 for i in range(self.levels)]

        # 融合
        fused_pyramid = []
        for i in range(self.levels):
            fused = gp_w1[i][..., None] * lp_img1[i] + gp_w2[i][..., None] * lp_img2[i]
            fused_pyramid.append(fused)

        # 重构
        result = fused_pyramid[-1]
        for i in range(self.levels - 2, -1, -1):
            result = cv2.resize(result, (fused_pyramid[i].shape[1], fused_pyramid[i].shape[0]))
            result += fused_pyramid[i]

        return np.clip(result, 0, 1)

    def _gaussian_pyramid(self, img: np.ndarray, levels: int) -> List[np.ndarray]:
        pyramid = [img]
        for _ in range(levels - 1):
            img = cv2.pyrDown(img)
            pyramid.append(img)
        return pyramid
